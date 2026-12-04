var e={slug:`api/gpu-spatial-analysis/recipes`,title:`GPU Spatial Analysis: Recipes`,html:`<h1 id="recipes">Recipes</h1>
<p>Choose a task; the execution form tells you what the entry constructs. All recipe builders
append GPU command-graph work and leave submission to the caller.</p>
<table>
<thead>
<tr>
<th>Task</th>
<th>Entries</th>
<th>Execution form</th>
</tr>
</thead>
<tbody>
<tr>
<td>Map observations and rates</td>
<td><code>addHotSpotAnalysisRecipe</code>, <code>addRateClusterMapRecipe</code>, <code>addPointsInPolygonsChoroplethRecipe</code>, <a href="/luma-contributors/docs/api/gpu-spatial-analysis/rate-mapping">excess risk and spatial rates</a></td>
<td>GPU graph recipes; choropleth also has staged GPU/CPU aggregate operations</td>
</tr>
<tr>
<td>Compare periods and model spatial variation</td>
<td><code>addPeriodComparisonRecipe</code>, <code>addSpaceTimeHotSpotsRecipe</code>, <code>addSpatialRegressionRecipe</code>, <a href="/luma-contributors/docs/api/gpu-spatial-analysis/expansion-recipes#local-variability-comparison">local variability</a></td>
<td>GPU graph recipes</td>
</tr>
<tr>
<td>Summarize zones and transfer population</td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/expansion-recipes#zonal-distributions">Zonal distributions</a>, <code>addChangeOfSupportRecipe</code>, <a href="/luma-contributors/docs/api/gpu-spatial-analysis/dasymetric-redistribution">dasymetric redistribution</a></td>
<td>GPU graph recipes</td>
</tr>
<tr>
<td>Allocate access and compare network scenarios</td>
<td><code>addStraightLineCatchmentsRecipe</code>, <code>addDriveTimeCatchmentRecipe</code>, <a href="/luma-contributors/docs/api/gpu-spatial-analysis/expansion-recipes#network-disruption">network disruption</a>, <a href="/luma-contributors/docs/api/gpu-spatial-analysis/expansion-recipes#facility-scenario-evaluation">facility evaluation</a></td>
<td>GPU graph recipes; drive-time and scenarios imported from <code>gpu-network</code></td>
</tr>
<tr>
<td>Analyze movement and cluster footprints</td>
<td>Both fleet dwell recipes, <code>addStopValueCubeRecipe</code>, <code>addClusterAndOutlineRecipe</code>, <a href="/luma-contributors/docs/api/gpu-spatial-analysis/expansion-recipes#track-quality-and-route-conformity">track quality</a>, <a href="/luma-contributors/docs/api/gpu-spatial-analysis/home-ranges-and-recursions">home ranges and recursions</a></td>
<td>GPU graph recipes; home-range/recursion contributors also have GPU/CPU operations</td>
</tr>
<tr>
<td>Compare surfaces and trace drainage</td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/expansion-recipes#interpolation-diagnostics">Interpolation</a>, <a href="/luma-contributors/docs/api/gpu-spatial-analysis/expansion-recipes#exposure-by-administrative-area">exposure</a>, <a href="/luma-contributors/docs/api/gpu-spatial-analysis/expansion-recipes#regional-raster-change">regional change</a>, <a href="/luma-contributors/docs/api/gpu-spatial-analysis/expansion-recipes#drainage-network-analysis">drainage</a>, <a href="/luma-contributors/docs/api/gpu-spatial-analysis/expansion-recipes#surface-preparation-with-provenance">surface repair</a></td>
<td>GPU graph recipes</td>
</tr>
<tr>
<td>Measure landscapes, buildings and visibility</td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/landscape-ecology">Landscape ecology</a>, <a href="/luma-contributors/docs/api/gpu-spatial-analysis/urban-morphology">urban morphology</a></td>
<td>GPU graph recipes</td>
</tr>
</tbody>
</table>
<p>See <a href="/luma-contributors/docs/api/gpu-spatial-analysis/expansion-recipes">Geospatial workflow recipes</a> for zonal distributions, network and facility scenarios, interpolation diagnostics, exposure, raster change, drainage, track quality, local variability, cell flows and surface preparation.</p>
<ul>
<li>Interpolation diagnostics exposes <code>GPUInterpolationDiagnosticsRecipeIntermediates</code> with <code>grid</code>
and the declared <code>spatialContext</code>. The context is <code>undefined</code> when omitted. Its <code>kriging</code>
stage reports raster <code>invalidCount</code> and <code>unresolvedCount</code>. The <code>validation-summary</code> stage
reports its own <code>invalidCount</code> for validation rows.</li>
<li>Surface preparation exposes <code>GPUSurfacePreparationRecipeIntermediates</code> with <code>grid</code>, <code>fillValues</code>
and <code>fillValidity</code>. With filtering, the fill views are the filter inputs. In fill-only mode, they
are the same views as <code>outputs.values</code> and <code>outputs.validity</code>.</li>
</ul>
<p>The local-variability recipe retains every declared bounded-status view on its intermediate
weights port and named weights stage, including approximation, uncertainty and iteration diagnostics.</p>
<p>Recipes are plain functions, not classes: <code>addXRecipe(graph, props)</code> constructs the contributors, calls
<code>graph.add</code> in chain order, wires outputs to inputs and returns a <code>GPURecipeResult</code>: <code>{contributors, outputs, intermediates, status}</code>. <code>outputs</code> holds the named terminal views, <code>intermediates</code> the named ports between stages and
<code>status</code> the GPU-resident completeness and convergence views, grouped by stage. <code>contributors</code>
lists every stage the recipe added, in order: composed contributors, and each raw glue kernel as one named
stage. Published calibration stages and drive-time road/time/band adapters are included in that
same declaration-order list. Status counts over rows or cells (invalid
rows, unresolved cells) run as a row-parallel kernel plus a published <code>GPUReduction</code> sum, never as one
invocation looping over the rows. Views you
pass in (<code>zScores</code>, <code>bins</code>, <code>colors</code>, ...) are caller-owned and readable; omitted destinations use
graph transient storage. For hot spots, rate clusters, spatial regression, period comparison,
cluster outlines, change of support, straight-line catchments, both fleet variants, interpolation
diagnostics, surface preparation, local variability and cell-flow topology, <code>output</code> supplies the
destination map.
Published ESM and CommonJS graph data/vector views retain their exact identities. Destination
tuples are copied, consumed getters are captured once, and omitted optional status fields stay absent.
Read returned views from <code>result.outputs</code>.
The destination map is not reproduced verbatim there: hot-spot/rate/cluster result-level diagnostics
are in <code>result.status</code>; regression codes stay in the nested model results; change-of-support raster
status tuples retain source/target order at indices 0/1. Fleet stop <code>startRows</code>/<code>endRows</code>, optional
rate-cluster <code>localI</code> and cluster <code>coreFlags</code> are written when supplied but omitted from their
returned output maps, so retain the supplied views themselves. Period aggregation tables remain
in <code>result.intermediates.before</code>/<code>after</code>. Use each builder's declared output shape for other leaves.
To retain a terminal, create/import a caller-owned view in the same graph and supply its corresponding
<code>output</code> leaf, including nested status leaves. Otherwise add an explicit graph copy into a
caller-owned readback buffer before compiling; transient views cannot be read back directly. Inference recipes (hot spot, rate cluster, space-time hot spots, spatial regression) take
one <code>settings</code> object and <code>GPUParameterBuffer</code>s they fill themselves, derive <code>result.inference</code> from the same
object and repack it with <code>result.setSettings(settings)</code>; the other recipes pass per-frame parameter views
(<code>getGPU...ParameterValues</code>) through. Neither rebuilds the graph. Geometry inputs are the shared ports:
<code>GPUPointGeometryPort</code>, <code>GPUPolygonGeometryPort</code> (four-level layout, one row per feature) and
<code>GPUPackedGeometryPort&#x3C;GPUTrajectoryGeometryPort></code>.</p>
<p>The current recipes barrels export 25 spatial <code>add…Recipe</code> functions and four network recipes,
including <code>addStopValueCubeRecipe</code>. Their builders prepare graph declarations before changing the
caller's graph. Contributor constructors and cross-stage checks
finish before the builders expand and schedule contributors. Preparation uses a separate,
uncompiled graph with the same device limits, preserving buffer aliases, view offsets, texture
subresources and vector chunks. Nested recipes share their enclosing preparation. If validation
or contributor expansion fails, the caller's nodes, resources and parameter-buffer contents stay
unchanged: correct the configuration and retry with the same recipe ID. Temporary contributors
that own resources are destroyed even when a later stage fails. Parameter writes are validated
without upload and applied only after successful scheduling; frozen <code>GPUParameterBuffer</code> wrappers
are supported. Later <code>setSettings</code> calls still write immediately. Contributors and interleaved
adapter kernels retain their declaration order when scheduling is deferred.</p>
<p>Auxiliary luma resources and devices carried alongside a recipe's ports keep their identities and
ownership. Preparation treats them as opaque references and does not inspect their native state;
graph views are mirrored separately. Each consumed configuration field, including inherited getters
and JavaScript Proxy reads, is captured once and shared by both declarations. Unrelated fields are
not evaluated. Configuration records returned in metadata are captured facades; caller graph views,
parameter buffers and declared prepared-join handles retain their original identities.
Retained committed metadata is detached from the temporary preparation graph after preflight.
Raster recipes return a frozen snapshot of declared grid provenance, including affine/origin arrays
and nested CRS metadata. Retaining only this snapshot retains neither graph nor the caller's props;
later caller metadata edits cannot change the returned provenance.</p>
<p>Prepared status capture shares each supported field read between preparation and commit for
recipes such as fleet dwell, period comparison, clock encounters, drive-time catchment and road
extraction. It checks live property descriptors and rejects changes that would drop a binding,
including installing a GPU destination in an existing metadata field. The error names the field
and occurs before the caller's graph changes. For own data properties, drive-time catchment uses
declared values for status validation, while clock encounters and road extraction use effective
Proxy reads. Unsupported status accessor bodies stay unread. Preparation uses mirrored views and
commit binds the original caller views. Space-time hot spots binds only the first word of a
larger <code>uint32</code> view supplied for <code>groupOverflow</code> or <code>groupRequiredCount</code>.</p>
<p>The original 28-builder rollback matrix covers its explicit fixture set; that tested set is
separate from the current 29-export total. <code>addStopValueCubeRecipe</code> is an additional public builder,
not evidence that a historical 28-case run covered it. The public family inventory also lists
13 domain recipes outside that matrix, with their own family contracts.</p>
<p>Preparation repeats host declaration work once and never compiles, encodes, submits or reads data.
Use unused recipe/resource IDs on a mutable graph. The published graph has no mutable node-ID
inspection or transaction API, so this configuration guarantee cannot cover collisions with
pre-existing caller node IDs, externally overridden scheduling methods, a graph already frozen by
compilation, or allocation/device failure during final declaration. Successful recipes retain the
same concrete command nodes, outputs and status meanings.</p>
<p>Population support alignment returns an empty <code>intermediates</code> map. Under <code>status.stages</code>,
the <code>alignment</code> stage exposes the whole-support <code>status.complete</code> certificate. The
<code>missing-targets</code>, <code>ambiguous-targets</code> and <code>excluded-sources</code> stages each expose a scalar
<code>status.invalidCount</code>. The contributor and operation forms accept packed <code>output.status</code>.</p>
<p>The hot-spot, rate-cluster, space-time, fleet (both variants), period-comparison, change-of-support,
cluster-and-outline, spatial-regression, points-in-polygons and straight-line-catchment results type
their <code>outputs</code> and <code>intermediates</code> maps. The exported
<code>GPU&#x3C;Name>RecipeOutputs</code> and, where present, <code>GPU&#x3C;Name>RecipeIntermediates</code> types describe those
maps; the top-level convenience fields remain available. For example, <code>spaceTime.outputs.cube</code>
feeds <code>GPUEmergingHotSpotsProps.values</code>, and <code>fleet.outputs.stops.centroids</code> is a typed
<code>float32x2</code> view. Optional stages remain optional in both paths, so check for
<code>hotSpots.outputs.permutation</code> or <code>spaceTime.outputs.colors</code> before using them.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUCommandGraph, GraphDataView} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma.gl/graph/gpu-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {GPUParameterBuffer} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/analysis-core'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {addHotSpotAnalysisRecipe} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// All views and parameter buffers belong to this mutable graph. Polygon offsets use</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// the four-level feature/polygon/ring layout; output rows match cellCapacity.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> graph</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUCommandGraph</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> positions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32x2'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> studyPositions</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32x2'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> featureOffsets</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> polygonOffsets</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> ringOffsets</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> autocorrelationParameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> permutationParameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GPUParameterBuffer</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> zScores</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> bins</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'sint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> classBreaksParameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> colorScaleParameters</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'float32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> palette</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> GraphDataView</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">&#x3C;</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'uint32'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">>;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> hotSpots</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> addHotSpotAnalysisRecipe</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(graph, {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  source: {kind: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'points'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, positions, family: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'quadbin'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, resolution: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">8</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, cellCapacity: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">4096</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">    studyArea: {kind: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'polygons'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, positions: studyPositions, featureOffsets, polygonOffsets, ringOffsets,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">      candidateCapacity: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">16384</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  settings: {significanceLevel: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">0.05</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, seed: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">7</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, permutationCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">199</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  parameters: autocorrelationParameters, </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// GPUParameterBuffers the recipe fills from settings</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  output: {zScores, bins},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  permutation: {parameters: permutationParameters, maximumPermutations: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">199</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">},</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  color: {classBreaksParameters, maximumClassCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, colorScaleParameters, palette, maximumPaletteCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span></code></pre>
<table>
<thead>
<tr>
<th>Recipe</th>
<th>Chain</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>addHotSpotAnalysisRecipe</code></td>
<td>GPUCellCover study area -> GPUCellAggregation (sorted unique study cells) + (GPUPointToCell) -> GPUCellAggregation (points) -> join (zeros kept) -> area density (GPUCellMeasures for H3) -> GPUCellTopology disk -> CSR weights (or GPULatticeWeights for raster source) -> GPUHotSpotAnalysis -> GPULocalPermutationTest -> GPUClassBreaks -> GPUColorScale</td>
</tr>
<tr>
<td><code>addRateClusterMapRecipe</code></td>
<td>GPUEmpiricalBayesRates -> GPUContiguityWeights -> GPUSpatialWeightsTransform(row) -> GPULocalMoran (<code>quadrantGating: 'none'</code> with permutation) -> GPULocalPermutationTest -> quadrant colors</td>
</tr>
<tr>
<td><code>addPointsInPolygonsChoroplethRecipe</code></td>
<td>backend 'zonal' (GPUZonalStatistics) or 'group' (GPUPointInPolygonJoin -> dense GPUGroupStatistics) -> GPUClassBreaks -> GPUColorScale</td>
</tr>
<tr>
<td><code>addSpaceTimeHotSpotsRecipe</code></td>
<td>GPUCalendarBuckets -> GPUPeriodIndex (absolute time-step slices) -> atomic count into the dense cube (sorted GPUGroupStatistics path when its scratch views or either group status word are supplied) -> GPUEmergingHotSpots -> ordinal GPUColorScale</td>
</tr>
<tr>
<td><code>addClusterAndOutlineRecipe</code></td>
<td>GPUDBSCAN -> GPUGroupGeometry + GPUGroupConvexHull -> GPUGeometryMeasures</td>
</tr>
<tr>
<td><code>addSpatialRegressionRecipe</code></td>
<td>GPUOrdinaryLeastSquares -> GPUSpatialRegressionDiagnostics -> GPU specification decision (Anselin's rule: 0 OLS, 1 lag, 2 error, 3 both robust, 4 undetermined) + residual GPULocalMoran (+ optional GPUGeographicallyWeightedRegression); <code>mask</code> and <code>restandardizeRows</code> flow through OLS and diagnostics</td>
</tr>
<tr>
<td><code>addDriveTimeCatchmentRecipe</code> (from <code>gpu-network</code>)</td>
<td>GPUNetworkSnapping -> GPUNetworkServiceAreas -> (GPUNetworkIsochrones raster and/or cell outline with rings -> GPUPointInPolygonJoin demand join) -> snap demand -> band adapters -> GPUGroupStatistics</td>
</tr>
<tr>
<td><code>addStraightLineCatchmentsRecipe</code></td>
<td>GPUDistanceField allocation -> GPURasterZonalStatistics</td>
</tr>
<tr>
<td><code>addChangeOfSupportRecipe</code></td>
<td>2x GPUPolygonRasterization -> GPUArealInterpolation (with source conservation diagnostics) -> GPUSpatialLag</td>
</tr>
<tr>
<td><code>addFleetDwellRecipe</code></td>
<td>GPUTrajectoryMetrics stops -> active-stop mask and join positions -> GPUPointInPolygonJoin -> GPUGroupStatistics (dense, one row per zone)</td>
</tr>
<tr>
<td><code>addFleetDwellZoneEventsRecipe</code></td>
<td>GPUZoneEvents -> GPUGroupStatistics (dense, one row per zone; zone-event variant of the fleet dwell recipe)</td>
</tr>
<tr>
<td><code>addPeriodComparisonRecipe</code></td>
<td>2x GPUCellAggregation -> GPUCellTableCompare (with mask) -> GPUClassBreaks -> GPUColorScale</td>
</tr>
<tr>
<td><code>addShorelineChangeRecipe</code></td>
<td>GPULinearReferencing -> cast oriented transects -> GPUSegmentIntersection -> select seaward-most crossings -> endpoint and ordinary regression rates</td>
</tr>
</tbody>
</table>
<p>Notes:</p>
<ul>
<li>
<p>Fleet zone-event <code>zone-statistics.status.candidateOverflow</code> reports candidate scratch loss;
nonzero means dense dwell statistics may be incomplete. Per-track and final event-list loss
remain separate and do not by themselves invalidate dwell totals. Optional <code>visit-table</code>
publishes its own candidate-loss word when provided, otherwise the shared scratch-loss word,
even when final visit capacity fits. Direct zone-event callers may retain either optional
<code>output.status.candidateOverflow</code> or <code>candidateCount &#x3C;= candidateCapacity</code> as scratch evidence.</p>
</li>
<li>
<p>The OLS and spatial diagnostics stages expose the one-word solver <code>code</code> and the one-word
excluded-row <code>status.invalidCount</code>. The diagnostics count also includes unusable OLS residuals.
Optional <code>geographically-weighted-regression.rowCodes</code> has one code per observation (0
successful, 1 singular, 2 excluded). Use the model's status decoder for code meanings.</p>
</li>
<li>
<p>Weighted point hot spots expose <code>sumOverflow</code> on both <code>point-aggregation</code> and the joined table.
Saturated occupied sums become NaN. Joined <code>candidateOverflow</code> carries source study/point-table
loss; joined <code>overflow</code> is destination table truncation. Neither is arithmetic <code>sumOverflow</code>.
A whole-inference gate suppresses every z-score and p-value and sets bins to zero on
any source loss, destination overflow or saturation, including with caller-fixed moments.
Public study occupancy and empty-cell zero values remain available. A later frame whose inputs
fit existing storage and arithmetic range can recover on resubmission. To increase capacity or
change construction-time scaling, rebuild the producer and rebind affected consumers in a new
graph; the same compiled graph retains its allocations and cannot grow by resubmission.</p>
</li>
<li>
<p>Space-time hot spots default to <code>occupiedCellsOnly: true</code> for event lattices without a
<code>cellMask</code>. Caller-supplied cell IDs or a <code>cellMask</code> preserve the declared domain by default.
Set <code>occupiedCellsOnly: false</code> to keep the full domain of an unmasked lattice. When occupancy
filtering is enabled, the recipe rebuilds <code>intermediates.cellMask</code> on every submission from
cells with at least one eligible event in any requested slice, intersected with any
caller mask. Zero-count slices in an included cell remain eligible. Sorted group loss
suppresses inference until a complete submission and preserves the event-derived occupancy
mask. Explicit <code>null</code> is rejected for <code>occupiedCellsOnly</code>.</p>
</li>
<li>
<p>Supplying either <code>output.status.groupOverflow</code> or <code>output.status.groupRequiredCount</code> selects the
sorted counting path. The caller's view appears in the <code>cube-counts</code> stage as <code>overflow</code> or
<code>requiredCount</code>, respectively. The required count reports distinct cell-time keys before
truncation.</p>
</li>
<li>
<p>Fleet tables are dense: <code>table.status.count</code> counts zone rows, including empty zones;
<code>table.rowCount</code> counts stops or visiting tracks within each zone. The dwell columns are
<code>table.sum</code>, <code>table.mean</code> and <code>table.maximum</code>. Dense-table overflow is zero.
Final stop/event overflow instead compares the required compact list with its output capacity.</p>
</li>
<li>
<p>Hot-spot <code>neighborCounts</code> reports available active neighbors even for rows excluded by the
minimum-neighbor inference guard. A 3 by 3 queen lattice has counts
<code>[3,5,3,5,8,5,3,5,3]</code>. Space-time <code>hotSliceCount</code> has one word for every cell, including
zero words for cells without significant hot slices.</p>
</li>
<li>
<p>Interpolation <code>standardizedCount</code> counts finite residuals with strictly positive prediction
variance. An exact noiseless duplicate can give a valid prediction with zero variance and
contributes zero to this count. Four distinct unit-square corners with spherical range 0.5
and unit sill instead have leave-one-out variance 4/3; all four finite observations contribute.</p>
</li>
<li>
<p>Rate-cluster weights publish <code>weightsCandidateOverflow</code> for <code>pairCapacity</code> loss and
<code>weightsOverflow</code> for final <code>neighborCapacity</code> loss. Inspect both flags. Grow <code>pairCapacity</code> first
when the candidate flag is set; <code>weightsRequiredCount</code> is then only a lower bound for neighbor slots.
The Kepler rate-cluster binding refuses either loss flag and uses its CPU fallback. Explorer and
showcase readouts distinguish pair loss from final neighbor loss and mark dependent results unavailable.</p>
</li>
<li>
<p>Spatial regression diagnostics suppress statistics and p-values with status code 3 on either
weights-loss flag; specification selection returns 4 (undetermined). Clean reuse restores inference.
Caller-provided regression writes cannot alias either weights-loss input; rejection precedes all
resource registration so correcting the output permits a same-ID retry.</p>
</li>
<li>
<p>All caller-provided fleet stop outputs, including durations, row indices and status words, must
have logical byte ranges disjoint from <code>scratch.stopMask</code>. Adjacent views
that share an aligned storage binding remain supported through separate adapter dispatches.</p>
</li>
<li>
<p>Fleet zone-event lenses and website readouts distinguish final event overflow, combined event
candidate loss (scratch or per-track), and scratch-only loss. Either event-loss flag makes crossing
counts incomplete; only scratch loss makes dense dwell totals incomplete. Pending readbacks are
labelled pending. Truncated per-track event lists can retain complete dwell totals.
Crossing counts require the count and zone-column readbacks; positions are needed only for drawing
dots. Missing numeric readbacks are pending or unavailable, including missing dwell totals, never zero.
A failed refresh replaces the previous readback with missing data; a prior successful count or
dwell total is not presented as current after that read fails. A later successful refresh restores it.</p>
</li>
<li>
<p>The space-time recipe counts events into a dense <code>cell * sliceCount + slice</code> cube with integer atomics.
The composite cube index cannot be represented as a cell key for <code>GPUCellAggregation</code>. Passing the
sorted-path scratch views or <code>output.status.groupOverflow</code> selects the <code>GPUGroupStatistics</code> path instead.
Group status views need at least one packed uint32 word; spare words are untouched.
On the supplied-cell-ID route, the <code>weights</code> status stage preserves both <code>overflow</code> and
<code>candidateOverflow</code>; a nonzero flag means neighborhood inference is incomplete. These input
words cannot alias recipe writes. The slice interval, including seven days per week, must fit
the period index's signed divisor limit of 2^31 - 1 before recipe resources are registered.
The origin's whole calendar-step index must fit [-2^31, 2^31 - 1] too; hourly indices count hours
from the Unix epoch. This check also precedes allocation. Every declared writable port and every
published weights status word (including invalidCount) participates in alias validation. Declared
fields, including inherited/getter-backed status fields, are captured once for validation and scheduling.
<code>slices.count</code> is at most 256; trend autocorrelation correction has the lower limit documented by
<code>GPUEmergingHotSpots</code>. Every contributor, settings object and glue binding is validated before any
recipe command nodes are scheduled. <code>contributors</code> includes <code>GPUPeriodIndex</code> and every glue stage
in execution order on both counting paths.
Event positions must be packed <code>float32x2</code>, and event cell IDs packed <code>uint32</code>, with exactly one
row per timestamp. Strided positions are rejected; pack them before construction. Caller-view
ownership, shape and binding conflicts, parameter length, settings and palette preconditions are
checked before registering recipe resources, so correcting those props permits retry on the same
graph and recipe ID. Settings are packed on the host first and written to the caller's parameter
buffer only after scheduling succeeds; a rejected second recipe cannot change an existing
recipe's settings through a shared parameter buffer.
Initial packing preserves all classification settings, including <code>persistentFraction</code>,
<code>minimumTrendSliceCount</code> and <code>sporadicRequiresFinalSlice</code>; an identical <code>setSettings</code> call writes
identical parameter words. A six-slice series can carry a trend when its requested minimum is three.</p>
</li>
<li>
<p>The drive-time catchment recipe classifies demand in network space (the minimum over the snapped edge
ends) and also returns the isochrone triangles for drawing. It assumes both directions are in the CSR.
Supplied <code>demandTimes</code> and <code>demandBands</code> must each have exactly one logical row per demand point,
regardless of backing-buffer capacity or byte offset. Caller output/scratch buffers must be distinct
from original routing inputs and independently retained results, including separate imports of the
same physical buffer. Rejection leaves the graph unchanged for a corrected same-ID retry.
Active nested isochrone raster, geometry, table and status outputs participate in this check:
for example, a cost raster cannot share a buffer with retained demand times.
Disjoint nested outputs may share a physical buffer when the isochrone contributor's aligned-range
and dispatch checks permit it. The outer recipe requires whole-buffer separation only across stages.
Caller destinations use <code>output</code>. Returned views are the destinations written by the recipe.
Declared raster fields, including
inherited getters and get-only Proxy values, are captured once before adding recipe work.
Raster mode accepts only <code>'min'</code> (the omitted-mode default). Returned isochrone statuses
describe those same captured stages and views.
<code>isochrones</code> takes <code>raster</code> and/or <code>cellOutline</code> (at least one). <code>cellOutline.rings</code> returns closed
isochrone rings in <code>result.isochroneRings</code>. <code>isochrones.joinDemand</code> takes <code>candidateCapacity</code>.
Caller join destinations live under <code>output.isochroneDemand</code>:
<code>pointFeatureIds</code> has one uint32 row per demand point; writable status leaves are one-row uint32
<code>overflow</code> (join capacity loss), <code>uncertainCount</code> (number of unresolved, unassigned candidate pairs) and
<code>candidateOverflow</code> (inherited geometry loss). Join <code>unresolvedCount</code> and <code>complete</code> destinations
reject because they have no writer; the ring stage's positive <code>complete</code> certificate remains
separate. A positive <code>uncertainCount</code> reports incomplete classification, not successful recovery.
Each status destination is optional.
Join destinations require <code>isochrones.joinDemand</code>; band sum/mean destinations require
<code>demandValues</code>; snapping diagnostics require <code>candidateCapacity</code>. Disabled-stage destinations
reject before graph allocation. The join suppresses matches while inherited geometry is incomplete and recovers on
the next complete submission. It joins demand points to the ring polygon (it needs
<code>cellOutline.rings.output.polygons</code>) with <code>GPUPointInPolygonJoin</code>, and <code>result.isochroneDemand.pointFeatureIds</code>
is 0 inside and <code>GPU_SPATIAL_JOIN_NO_FEATURE</code> outside. That answers "inside the isochrone at
<code>cellCostLimit</code>" at cell resolution (the union of cells that hold reached nodes), where the band
classification stays exact at the snapped edge. Isoband triangles cannot feed the join, because their
topology is GPU-written and has no ring structure; the cell rings can. Sparse networks drop cells, so the
polygon join is coarser than the network-space bands. With <code>candidateCapacity</code>, each snapping reports
BVH candidate overflow in <code>result.snapping</code> and the <code>snap-facilities</code> and <code>snap-demand</code> status stages,
so a facility or demand point snapped past a dropped candidate is never silent. The other stages are
<code>service-areas</code>, the caller-owned isochrone outputs (<code>isochrone-bands</code>, <code>isochrone-band-edges</code>,
<code>isochrone-band-rings</code> on the raster path; <code>isochrone-cells</code>, <code>isochrone-outline</code>, <code>isochrone-rings</code> on
the cell path) and <code>band-statistics</code> (count, overflow, required count). The service-area <code>assignments</code>
are passed to <code>GPUNetworkIsochrones</code>, so <code>raster.output.pixelFacilities</code>, <code>triangleFacilities</code> and
<code>cellOutline.byFacility</code> work through the recipe; facility rows are seed rows (<code>2 * facility + endpoint</code>).
The <code>isochrone-band-rings</code> stage exposes intermediate boundary-edge loss as <code>candidateOverflow</code>
(the caller's <code>raster.rings.output.status.edgeOverflow</code> view). Its <code>overflow</code> reports only final
ring/vertex capacity loss: a truncated open chain can have count 0 and overflow 0 while
candidateOverflow is 1. The stage also retains the supplied
<code>raster.rings.output.status.complete</code> view as <code>complete</code>; this positive certificate is 1 only
when the promised geometry is whole. Check both loss flags and any supplied complete certificate
before treating an empty ring result as complete.</p>
</li>
<li>
<p>Every recipe reports each inner contributor's status as a <code>status.stages</code> entry (rule 10): the
cluster recipe ends with <code>hull-measures</code> (<code>invalidCount</code>), the straight-line recipe has
<code>zonal-statistics</code> (<code>overflow</code>), and the table, join and rasterization stages also carry <code>requiredCount</code>
or <code>uncertainCount</code> where the inner contributor computes them. Result-level status words sit in
<code>result.status</code> next to <code>stages</code> (for example <code>status.weightsOverflow</code>, <code>status.invalidCount</code>,
<code>status.rasterOverflow</code>), sub-results own a <code>status</code> (<code>result.permutation.status.overflow</code>,
<code>result.table.status.count</code>), and the <code>output</code> overrides mirror those paths (<code>output.status.weightsOverflow</code>).
For the hot spot and rate-cluster recipes, the permutation stage reports its neighbor limit in
<code>overflow</code>, inherited weights loss in <code>weightsOverflow</code> and <code>candidateOverflow</code>, and invalid draw
settings in <code>invalidInput</code>. The hot spot stage also reports negative Getis–Ord rows in <code>invalidCount</code>.</p>
</li>
<li>
<p>The drive-time, straight-line catchment and fleet dwell recipes take an optional <code>spatialContext</code> and
return the resolved one as <code>result.spatialContext</code>. The straight-line recipe and both fleet dwell recipes
are planar only (longitude/latitude throws; the join and zone edges are straight lines in the plane, and the
distance field is Euclidean). The drive-time recipe also accepts longitude/latitude (metric <code>'none'</code> or
<code>'great-circle'</code>; the cell-outline isochrones need degrees). Both of its snappings then run great-circle:
edges are ranked by great-circle distance and <code>maximumSnapDistance</code> uses <code>spatialContext.units</code>
(metres by default, or kilometres), with no east-west bias at any latitude. With the default
sphere radius, a one-degree arc is about <code>111195</code> metres or <code>111.195</code> kilometres; use the matching
cutoff and read snapped distances in that same unit. Drive times stay in the units of <code>network.weights</code> (the snapped fraction splits the edge
cost). For the other recipes, project with <code>createGPULocalFrame</code> and pass its <code>spatialContext</code> (planar,
meters), so the distance-field <code>parameters</code> and the straight-line <code>distances</code> output are in meters.
The fleet dwell recipes used to hand the trajectory stage a native planar context whatever the data;
they now resolve one context and pass it to the metrics, join and zone stages.</p>
</li>
<li>
<p>The rate cluster map recipe runs <code>GPULocalMoran</code> with <code>quadrantGating: 'none'</code> when <code>permutation</code> is
given and keeps the quadrant where the permutation <code>significant</code> mask is set; without <code>permutation</code> the
quadrant is gated by the analytic p-value. <code>analyticQuadrants</code> returns the local Moran quadrants (gated
analytically without <code>permutation</code>, ungated with it).</p>
</li>
<li>
<p>The points-in-polygons choropleth recipe's <code>'group'</code> back-end uses dense <code>GPUGroupStatistics</code>
(<code>keyCount: featureCount</code>, so empty polygons keep a row), writing <code>featureValues</code> directly. For
<code>statistic: 'count'</code>, <code>featureValues</code> is the <code>uint32</code> counts view, which <code>GPUClassBreaks</code> and
<code>GPUColorScale</code> read as numbers (<code>integerValues: 'numeric'</code>); the <code>featureValues</code> prop is rejected for
<code>'count'</code>, and the result type is <code>float32</code> or <code>uint32</code>.</p>
</li>
<li>
<p>The spatial regression recipe requires a finite residual on every row; the weights pattern may be asymmetric.
Optional local fits pass their <code>spatialContext</code> to <code>GPUGeographicallyWeightedRegression</code>; omitted means
native planar, and fixed bandwidths use the context's length unit.
Its <code>settings.significanceLevel</code> (default 0.05) is packed once into the autocorrelation <code>parameters</code>
buffer and read per frame by both the specification search and the residual <code>GPULocalMoran</code> (it used to
be a compile-time constant of the search kernel); <code>result.inference</code> and <code>result.setSettings</code> follow it.</p>
</li>
<li>
<p>The fleet dwell recipes take <code>trajectories</code> (<code>GPUPackedGeometryPort&#x3C;GPUTrajectoryGeometryPort></code>) and polygon <code>zones</code>
(<code>GPUPolygonGeometryPort</code>, <code>sourceIds</code> as stable zone IDs); the zone events variant passes the zones to
<code>GPUZoneEvents</code> directly (no edge lists) with <code>trackEventCapacity</code> events kept per track. The
straight-line catchments recipe takes <code>grid</code>, <code>parameters</code> and <code>facilities</code> (<code>GPUPointGeometryPort</code>,
<code>sourceIds</code> as zone IDs); the cluster recipe takes <code>points</code> (<code>GPUPointGeometryPort</code>).</p>
</li>
<li>
<p>For <code>addFleetDwellZoneEventsRecipe</code>, inspect both <code>events.status.overflow</code> (final capacity) and
<code>events.status.candidateOverflow</code> (scratch or per-track loss) before treating the crossing list as
complete. The separate recipe <code>status.candidateOverflow</code> identifies scratch loss affecting zone
dwell totals and visits; per-track event-list truncation alone leaves those totals intact.</p>
</li>
<li>
<p>The cluster recipe's optional <code>spatialContext</code> defaults to native planar and is returned as
<code>result.spatialContext</code>. It is planar only because group summaries and convex hulls are planar:
longitude/latitude throws, so project first. Clustering measures distance and rejects
<code>local-lambert-equal-area</code> frames; <code>epsilon</code> uses the context's length unit.</p>
</li>
<li>
<p>The cluster recipe drops clusters at or above <code>maximumClusterCount</code>, and the caller supplies the
geometry parameters. The change-of-support recipe's <code>status.overflow</code> covers the overlap list only; the raster
flags are returned as <code>status.rasterOverflow</code> and <code>status.rasterRequiredCount</code> (stages <code>source-rasterization</code> and
<code>target-rasterization</code>).</p>
</li>
</ul>
<h3 id="stop-values-and-contiguity-order-diagnostics">Stop values and contiguity-order diagnostics</h3>
<p><code>addStopValueCubeRecipe</code> bins the live compact stop prefix into cell-major counts
<code>cellRow * periods.count + periodRow</code>. Choose stop <code>time: 'start'</code> or <code>'finish'</code>, preserve the
original signed Int64 timestamps and temporal context, and supply the fixed cell dictionary in
the same row order as the weights. Empty observed bins are zero; loss-suppressed bins are also
zero, so retain the <code>stops</code>, optional <code>slice-i</code> and <code>cube</code> stage evidence before interpreting counts.</p>
<p><code>addContiguityOrderCorrelogramRecipe</code> publishes input-weights evidence in the <code>weights</code> status
stage, preserving the supplied input status views before building orders. Check that stage's
<code>overflow</code> and <code>candidateOverflow</code> as well as <code>order-1</code> through <code>order-maximumOrder</code> stage losses.
<code>outputs.incompleteOrders</code> marks affected order rows; a derived order's local capacity flag alone
cannot certify input weights that were already incomplete. The order-major <code>outputs.correlogram</code>
columns are named by <code>GPU_CONTIGUITY_ORDER_CORRELOGRAM_COLUMNS</code>.</p>
<h3 id="recipe-settings-and-stage-props">Recipe settings and stage props</h3>
<p>These are the direct recipe-to-stage mappings from the spatial workflow inventory, including the
network-owned drive-time recipe. <code>parameters</code> denotes a live packed buffer; its packer defines each
word's units. A capacity is an allocation bound, not a live output count. Only a stage publishing a compact result
and its live <code>status.count</code> uses that word to bound a readable prefix; tails are unspecified unless
cleared explicitly. A model stage such as OLS publishes its solver outcome in <code>code</code> and its excluded-row count in
<code>status.invalidCount</code>. Fixed-row outputs use their declared row domain.</p>
<table>
<thead>
<tr>
<th>Recipe path</th>
<th>Stage identity and prop</th>
<th>Unit and count/capacity meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>addHotSpotAnalysisRecipe.preparationParameters</code></td>
<td><code>study-area-preparation</code>: <code>GPULonLatPolygonPreparation.parameters</code></td>
<td>Live float32 <code>maximumSegmentDegrees</code> in degrees, followed by reserved words; does not size output</td>
</tr>
<tr>
<td><code>addPointsInPolygonsChoroplethRecipe.preparationParameters</code></td>
<td><code>polygon-preparation</code>: <code>GPULonLatPolygonPreparation.parameters</code></td>
<td>Same live subdivision limit in degrees; feature rows remain stable</td>
</tr>
<tr>
<td><code>addSpatialRegressionRecipe.olsParameters</code></td>
<td><code>ordinary-least-squares</code>: <code>GPUOrdinaryLeastSquares.parameters</code></td>
<td>Live float32 ridge lambda in squared predictor units; observations and predictors are separate fixed dimensions</td>
</tr>
<tr>
<td><code>addSpaceTimeHotSpotsRecipe.calendarParameters</code></td>
<td><code>GPUCalendarBuckets.parameters</code></td>
<td>Live sint32 <code>[utcOffsetMinutes, firstDayOfWeek]</code>: minutes east of UTC and weekday code 0 (Monday) to 6; not a capacity</td>
</tr>
<tr>
<td><code>addPeriodComparisonRecipe.classBreaksParameters</code></td>
<td><code>GPUClassBreaks.parameters</code></td>
<td>Live class-break layout; edges use the compared value's unit, class count is bounded by <code>maximumClassCount</code></td>
</tr>
<tr>
<td><code>addPeriodComparisonRecipe.colorScaleParameters</code></td>
<td><code>GPUColorScale.parameters</code></td>
<td>Live color mapping layout; domain uses the compared value's unit, palette count is bounded separately</td>
</tr>
<tr>
<td><code>addClusterAndOutlineRecipe.maximumVerticesPerHull</code></td>
<td><code>convex-hull</code>: <code>GPUGroupConvexHull.maximumVerticesPerGroup</code></td>
<td>Maximum vertex rows per group, an allocation/route bound</td>
</tr>
<tr>
<td><code>addClusterAndOutlineRecipe.hullCapacity</code></td>
<td><code>convex-hull</code>: <code>GPUGroupConvexHull.vertexCapacity</code></td>
<td>Total allocated vertex rows across groups, not written vertex count</td>
</tr>
<tr>
<td><code>addClusterAndOutlineRecipe.geometryParameters</code></td>
<td><code>GPUGroupGeometry.parameters</code></td>
<td>Live geographic-distribution layout: origin and median tolerance use planar length units; standard-deviation/ellipse multipliers and orientation flag are dimensionless</td>
</tr>
<tr>
<td><code>addClusterAndOutlineRecipe.clusteringParameters</code></td>
<td><code>clustering</code>: <code>GPUDBSCAN.parameters</code></td>
<td>Live clustering layout; epsilon is in the resolved spatial length unit; neighbor thresholds count rows</td>
</tr>
<tr>
<td><code>addChangeOfSupportRecipe.preparationParameters</code></td>
<td><code>source-preparation</code> and <code>target-preparation</code>: <code>GPULonLatPolygonPreparation.parameters</code></td>
<td>Live <code>maximumSegmentDegrees</code> subdivision limit in degrees, followed by reserved words</td>
</tr>
<tr>
<td><code>addChangeOfSupportRecipe.sourceValues</code></td>
<td>transfer <code>GPUSpatialLag.values</code></td>
<td>One value per source feature; extensive totals or intensive values retain the caller's measurement unit</td>
</tr>
<tr>
<td><code>addStraightLineCatchmentsRecipe.facilityCount</code></td>
<td>allocation <code>GPUDistanceField.seedCount</code></td>
<td>Live one-row uint32 active facility count, bounded by facility position rows; not output capacity</td>
</tr>
<tr>
<td><code>addStraightLineCatchmentsRecipe.facilities.sourceIds</code></td>
<td>allocation <code>GPUDistanceField.seedIds</code></td>
<td>Caller-supplied dense zone IDs below facility capacity, one per seed; omitted IDs default to facility rows</td>
</tr>
<tr>
<td><code>addStraightLineCatchmentsRecipe.facilities.positions</code></td>
<td>allocation <code>GPUDistanceField.seedPositions</code></td>
<td>Planar coordinate pairs in the resolved length unit, one per facility</td>
</tr>
<tr>
<td><code>addFleetDwellRecipe.zones</code></td>
<td><code>zone-join</code>: <code>GPUPointInPolygonJoin.polygons</code></td>
<td>Polygon geometry with zone feature-row identity; coordinates in the shared planar unit</td>
</tr>
<tr>
<td><code>addZonalDistributionRecipe.probabilities</code></td>
<td><code>zone-distributions</code>: <code>GPUGroupStatistics.probabilities</code></td>
<td>Live dimensionless fractions in [0,1]</td>
</tr>
<tr>
<td><code>addRasterZonalDistributionRecipe.probabilities</code></td>
<td>nested <code>zone-distributions</code>: <code>GPUGroupStatistics.probabilities</code></td>
<td>Same live fractions; <code>output.quantiles</code> receives group-major <code>columns[0].output.quantiles</code>, in input-value units</td>
</tr>
<tr>
<td><code>addExposureByZoneRecipe.zoneCount</code></td>
<td>zonal sums: <code>GPURasterZonalStatistics.zoneCapacity</code></td>
<td>Fixed dense allocation for zone IDs 0..zoneCount-1, including empty zones; not the number of observed zones</td>
</tr>
<tr>
<td><code>addRegionalRasterChangeRecipe.zoneCount</code></td>
<td>zonal area/count/mean stages: <code>GPURasterZonalStatistics.zoneCapacity</code></td>
<td>Same dense zone allocation; <code>validCounts</code> counts finite cell comparisons per zone</td>
</tr>
<tr>
<td><code>addDasymetricRedistributionRecipe.sourceTotals</code></td>
<td>transfer <code>GPUSpatialLag.values</code></td>
<td>Extensive source mass, one value per original source feature</td>
</tr>
<tr>
<td><code>addLandscapeMetricsRecipe.countBoundary</code></td>
<td>raster patch measurement: <code>GPURasterPatchMetrics.countRasterBorder</code></td>
<td>Construction-time boolean controlling outer raster-border perimeter; no count or capacity</td>
</tr>
<tr>
<td><code>addDriveTimeCatchmentRecipe.facilities</code></td>
<td><code>snap-facilities</code>: <code>GPUNetworkSnapping.positions</code></td>
<td>Facility coordinate pairs; planar length units or longitude/latitude degrees; snap-distance output uses <code>spatialContext.units</code> (metres by default, or kilometres) for great-circle mode</td>
</tr>
<tr>
<td><code>addDriveTimeCatchmentRecipe.demand</code></td>
<td><code>snap-demand</code>: <code>GPUNetworkSnapping.positions</code></td>
<td>Demand coordinate pairs with the same spatial context; one input row per demand point</td>
</tr>
</tbody>
</table>
<p>Grouped quantile outputs are values, not percentages. For probabilities <code>[0.25, 0.5, 0.75]</code>, read
three quantile values per zone. Recipe destination <code>output.quantiles</code>
receives the grouped <code>quantiles</code> output.</p>
<h3 id="drive-time-contributor-inventory">Drive-time contributor inventory</h3>
<p>The basic drive-time recipe returns 12 contributors. With raster isochrones and no polygon-demand
join (the drive-time GPU fixture), it returns the following 15 in execution order: five analysis
contributors and ten adapters. Preparation instances are never included. A single declaration with
preparation bypassed returns the same list. Previously the result omitted the ten adapters and
reported only five; the larger list completes the documented stage inventory.</p>
<p>Prefix each suffix below with <code>\${id}-</code>; the default <code>id</code> is <code>drive-time-catchment</code>. Native classes
have an own <code>id</code>. Adapter producers have class <code>Object</code> and no own <code>id</code>; their stable emitted-stage
ID is shown instead. The oriented-fraction adapter also contains the facility-road sort nodes.</p>
<table>
<thead>
<tr>
<th>Order</th>
<th>Contributor ID / emitted-stage suffix</th>
<th>Class</th>
</tr>
</thead>
<tbody>
<tr>
<td>1</td>
<td><code>edge-sources-kernel-clear</code></td>
<td><code>Object</code> adapter</td>
</tr>
<tr>
<td>2</td>
<td><code>edge-sources-kernel</code></td>
<td><code>Object</code> adapter</td>
</tr>
<tr>
<td>3</td>
<td><code>snap-facilities</code></td>
<td><code>GPUNetworkSnapping</code></td>
</tr>
<tr>
<td>4</td>
<td><code>facility-roads-kernel</code></td>
<td><code>Object</code> adapter</td>
</tr>
<tr>
<td>5</td>
<td><code>facility-starts-kernel</code></td>
<td><code>Object</code> adapter</td>
</tr>
<tr>
<td>6</td>
<td><code>facility-oriented-fractions-kernel</code></td>
<td><code>Object</code> adapter</td>
</tr>
<tr>
<td>7</td>
<td><code>service-areas</code></td>
<td><code>GPUNetworkServiceAreas</code></td>
</tr>
<tr>
<td>8</td>
<td><code>source-path-geometry</code></td>
<td><code>Object</code> adapter</td>
</tr>
<tr>
<td>9</td>
<td><code>source-path-topology</code></td>
<td><code>Object</code> adapter</td>
</tr>
<tr>
<td>10</td>
<td><code>isochrones</code></td>
<td><code>GPUNetworkIsochrones</code></td>
</tr>
<tr>
<td>11</td>
<td><code>snap-demand</code></td>
<td><code>GPUNetworkSnapping</code></td>
</tr>
<tr>
<td>12</td>
<td><code>demand-roads-kernel</code></td>
<td><code>Object</code> adapter</td>
</tr>
<tr>
<td>13</td>
<td><code>demand-times-kernel</code></td>
<td><code>Object</code> adapter</td>
</tr>
<tr>
<td>14</td>
<td><code>demand-bands-kernel</code></td>
<td><code>Object</code> adapter</td>
</tr>
<tr>
<td>15</td>
<td><code>band-statistics</code></td>
<td><code>GPUGroupStatistics</code></td>
</tr>
</tbody>
</table>
<p>The basic form omits rows 8–10. The result audit checks all public recipe names, including both
visibility entry points: contributor instances/IDs are unique, returned ports belong to the caller
graph, and contributor counts, node IDs and port layouts match a single-declaration baseline.
Intentional aliases between named output/intermediate ports remain valid. Legacy family results
without a <code>contributors</code> property are identified separately rather than counted as empty analyses.</p>
<h3 id="addhotspotanalysisrecipe"><code>addHotSpotAnalysisRecipe</code></h3>
<p>Bins observations onto Quadbin cells inside a study area and returns Getis-Ord Gi* z-scores and confidence bins per cell.</p>
<p><a href="/luma-contributors/fn/hot-spot-analysis-recipe">View Hot spot analysis (result)</a></p>
<p>Points on a study area, or a raster, to Getis-Ord Gi* hot and cold spots.</p>
<p>Points source (breaking change from the occupied-cells design):</p>
<ul>
<li>Recipe <code>spatialContext</code> describes study-area polygons (default longitude/latitude, metric <code>'none'</code>,
linear edges). For antimeridian crossings or great-circle edges, set <code>prepare: true</code> or prepare with
<code>GPULonLatPolygonPreparation</code>. Preparation requires <code>preparedPositionCapacity</code> and a per-frame
<code>preparationParameters</code> view from <code>getGPULonLatPolygonPreparationParameterValues(edgeModel, settings)</code>.
It runs before cell cover and preserves feature rows; <code>status.stages</code> adds <code>study-area-preparation</code>
with <code>overflow</code>, <code>requiredCount</code>, <code>invalidCount</code> and <code>approximation</code>. Preparation requires a points
source and a longitude/latitude context. The cover's <code>invalidCount</code> counts features with unsplit
non-pole antimeridian-crossing edges, not wide bounding boxes.</li>
<li><code>studyArea</code> (a <code>GPUPolygonGeometryPort</code> plus <code>candidateCapacity</code>, optional <code>coverCapacity</code>) and
<code>cellCapacity</code> are required. The recipe covers the polygons with <code>GPUCellCover</code> (<code>'center'</code> containment),
deduplicates and sorts the cells with <code>GPUCellAggregation</code>, aggregates the points the same way and joins them
by binary search of each 64-bit key. Every study cell is a row, with value 0 when it holds no point, so the
null mean is not inflated and clusters of empty cells can be cold spots. Points outside the study area are
excluded; <code>result.status.pointsOutsideStudyArea</code> counts them. <code>result.table.cells</code> are the sorted study cells and
<code>table.rowCount</code> / <code>table.sum</code> the joined values.</li>
<li>Neighbors are topological: the cells within <code>neighborRings</code> grid steps (<code>GPUCellTopology</code> disk) that are also
study cells, self excluded, binary weights, rows ascending. The defaults are 1 ring for Quadbin (8 neighbors)
and 2 for H3 (18 neighbors), the smallest disks that reach <code>minimumNeighbors: 8</code>. This replaces the degree
radius and the <code>neighborSearchParameters</code>, <code>gridSize</code> and <code>tableCapacity</code> props. <code>neighborCapacity</code> is
optional (defaults to the largest disk); truncation sets the <code>weights</code> status <code>overflow</code>.</li>
<li><code>distanceBand</code> (optional, exclusive with <code>neighborRings</code>) uses a metric band instead: <code>GPUNeighborSearch</code> in radius
mode over the cell centers with <code>spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}</code>,
so the radius in <code>neighborSearchParameters</code> is in meters (the context's <code>units</code>). Any other context throws: a
radius in degrees is an ellipse that narrows east-west with latitude. <code>minimumNeighbors</code> still applies.
<code>distanceBand.rowStandardize</code> (default <code>false</code>, classic binary Gi*) row-standardizes the band through the
search's compile-time <code>rowStandardize</code>, overriding the per-frame field of <code>neighborSearchParameters</code>. The
described weights (<code>information.transform</code> <code>'row'</code> or <code>'binary'</code>, and the search status) feed <code>GPUHotSpotAnalysis</code>.
Every source publishes the unclamped neighbor total as the <code>weights</code> stage <code>requiredCount</code> (the grid-disk
adapter included), for <code>getGPUSpatialWeightsCapacityPlan</code>.</li>
<li><code>analyze: 'density'</code> (default) analyses value (or count) per square kilometer. Web Mercator tiles shrink
with the cosine of latitude, so raw Quadbin counts compare cells of different area; <code>'count'</code> is allowed for
H3 only (cells are approximately equal area) and throws for Quadbin. Quadbin area is the exact spherical
rectangle <code>R^2 dLon (sin(lat1) - sin(lat2))</code> and H3 area comes from <code>GPUCellMeasures</code>, both on the authalic
sphere (<code>GPU_EARTH_AUTHALIC_RADIUS_METERS</code>, which is H3's own radius), so the families share one model.
Quadbin areas are within f32 rounding (about 1e-6 relative); H3 pentagons and edge cells above resolution 5 are
unreliable (see <code>GPUCellMeasures</code>).</li>
</ul>
<p>Statistics and legend (both sources):</p>
<ul>
<li><code>minimumNeighbors</code> defaults to 8 (ArcGIS guidance for analytic Gi*). Rows with fewer neighbors other than themselves
get NaN <code>zScores</code> and <code>pValues</code>, bin 0, and are outside the multiple-testing family;
<code>status</code> stage <code>minimum-neighbors</code> reports <code>invalidCount</code>. Quadbin with one ring has exactly 8 neighbors at
most, so the cells on the study-area border are NaN; use <code>neighborRings: 2</code> or a lower minimum for them.</li>
<li><code>multipleTesting</code> defaults to <code>'benjamini-hochberg'</code> (it replaces <code>falseDiscoveryRate</code>). Legend contract,
stable under any setting: bins <code>+-1</code>, <code>+-2</code>, <code>+-3</code> are 90%, 95% and 99% confidence hot (<code>+</code>) or cold (<code>-</code>)
spots; without correction that is <code>|z| >= 1.645, 1.960, 2.576</code>, with Benjamini-Hochberg the step-up test at
q = 0.10, 0.05, 0.01. <code>result.inference</code> is a <code>GPUInferenceMetadata</code> (alternative <code>'two-sided'</code>, analytic so
<code>permutationCount: 0</code>, the method, and <code>testedRowsDefinition</code>, for example
<code>'included rows with at least 8 active neighbors (islands excluded) and a defined z-score'</code>);
<code>result.permutationInference</code> describes the optional permutation confirmation. Both come from
the contributors' <code>getInferenceMetadata</code> of the one <code>settings</code> object (<code>GPUHotSpotAnalysisRecipeSettings</code>:
<code>significanceLevel</code>, optional fixed moments, <code>seed</code>, <code>permutationCount</code>) that the recipe packs into its
<code>parameters</code> and <code>permutation.parameters</code> <code>GPUParameterBuffer</code>s; <code>result.setSettings</code> repacks them per frame.</li>
<li>The lattice source keeps its queen/rook weights and gets the same guard and metadata.
Values 0 and 1 of <code>minimumNeighbors</code> both use an effective minimum of one: masked rows, islands
and undefined scores stay outside the analytic family. The contributor's full eligibility
description is preserved when settings change.</li>
<li>Permutation confirmation does not apply <code>minimumNeighbors</code>. Its family contains included finite-value
rows with 1 to <code>permutation.maximumNeighbors</code> positive-weight neighbors (default maximum 32), as stated
by <code>result.permutationInference.testedRowsDefinition</code>. The analytic family has its own description in
<code>result.inference.testedRowsDefinition</code>; on a 5×5 queen lattice at the default minimum these families
contain 25 and 9 rows respectively. Multiple-testing correction uses each stage's actual family.</li>
<li>The permutation confirms the statistic the Gi stage maps. <code>GPULocalPermutationTest</code> has a fixed focal
weight (1 for <code>'localGStar'</code>, none for <code>'localG'</code>), so <code>permutation.statistic</code> defaults to <code>'localGStar'</code>,
or to <code>'localG'</code> when <code>selfWeight</code> is 0. <code>'localGStar'</code> with a <code>selfWeight</code> other than 1, or <code>'localG'</code> with
a <code>selfWeight</code> other than 0, throws at construction. <code>output.permutation.observed</code> (optional, <code>float32</code>
per row) receives the permutation test's observed statistic in esda scaling, so the two stages can be
compared.</li>
</ul>
<h4 id="how-it-computes">How it computes</h4>
<p>{/* lens:addHotSpotAnalysisRecipe */}</p>
<p><a href="/luma-contributors/fn/hot-spot-analysis-recipe">View Hot spot analysis (kernel)</a></p>
<p><a href="/luma-contributors/fn/hot-spot-analysis-recipe">View Hot spot analysis (graph)</a></p>
<h3 id="addrateclustermaprecipe"><code>addRateClusterMapRecipe</code></h3>
<p>For Kepler curated rate publication, BH selects the largest rank <code>k</code> with
<code>p_(k) &#x3C;= k * alpha / m</code> and rejects ranks 1 through <code>k</code>. Rejection can be possible without
floor ties. <code>sufficientMinimumPValueTieCount</code> verifies a sufficient scenario using the selected
engine arithmetic (default <code>cpu-reference</code>, optional <code>gpu</code>). GPU floors and cutoffs use stored float32 values.</p>
<p>Turns bird and total observation counts per tract into smoothed rates and significant local Moran clusters.</p>
<p><a href="/luma-contributors/fn/rate-cluster-map-recipe">View Rate cluster map (result)</a></p>
<p>Event counts and populations per polygon to significant local Moran clusters of empirical-Bayes rates (esda
<code>Moran_Local_Rate</code>).</p>
<ul>
<li><code>analyze</code> is <code>'standardized'</code> (default, Assuncao-Reis) or <code>'smoothed'</code> (global empirical-Bayes rate).
<code>clampPriorVariance</code> (default <code>true</code>) is passed to <code>GPUEmpiricalBayesRates</code> and only changes the <code>'smoothed'</code>
path: the prior variance is clamped at zero (Marshall), so counts no more dispersed than Poisson shrink fully
to the pooled rate. <code>false</code> reproduces esda <code>Empirical_Bayes</code>. The standardized path is unaffected.</li>
<li><code>multipleTesting</code> defaults to <code>'benjamini-hochberg'</code> (it replaces <code>permutation.falseDiscoveryRate</code>) and applies
to whichever inference runs: the analytic <code>GPULocalMoran</code> p-values without <code>permutation</code>, or the permutation
pseudo p-values with it. The family is every polygon with a valid rate and at least one neighbor, never a viewport.</li>
<li>Analytic inference is a preview (two-sided normal approximation of the conditional-randomization moments).
Permutation inference is the reference; esda uses 999 permutations and so should you. The alternative defaults to
<code>'two-sided'</code>. Analytic p-values are exposed as <code>result.analytic</code>, permutation ones as <code>result.permutation</code>
(<code>pseudoPValues</code>, and <code>adjustedPValues</code> after the correction).</li>
<li>Islands and polygons with a NaN rate (zero population, masked) end at quadrant 0 and have NaN p-values: they are
outside the test family, not counted as tested but not significant.</li>
<li>Legend contract, stable under any setting: palette index 0 is "not significant" and 1, 2, 3, 4 are high-high,
low-high, low-low, high-low. The correction changes which polygons reach significance, never what a color means.</li>
<li><code>palette</code> must contain at least five packed <code>uint32</code> entries. Supplied <code>output.colors</code> and
<code>output.quadrants</code> must each have exactly one logical row per polygon feature, even when their
backing buffers have spare capacity. Independent outputs must use separate buffers and must not
alias any original input, including the palette and parameter buffers. Active scratch is checked
with the retained outputs too: for example, <code>scratch.spatialLag</code> cannot overwrite <code>smoothedRates</code>.
Invalid ports are rejected
before scheduling, so corrected views can reuse the same recipe ID.</li>
<li><code>events</code> and <code>populations</code> accept <code>float32</code> or <code>uint32</code> (for example the <code>counts</code> of
<code>addPointsInPolygonsChoroplethRecipe</code>); <code>uint32</code> columns are converted by one node (exact below 2^24).</li>
<li>Rows are features: <code>polygons</code> is a <code>GPUPolygonGeometryPort</code> (four-level layout, one packed <code>positions</code>
view), so multipart features get one row and the <code>counts</code> of <code>addPointsInPolygonsChoroplethRecipe</code> on the same
features chain in directly. The <code>weights</code> stage publishes <code>requiredCount</code> for <code>getGPUSpatialWeightsCapacityPlan</code>.</li>
<li>Settings have one source of truth. Pass <code>GPUParameterBuffer</code>s as <code>parameters</code> and <code>permutation.parameters</code>
plus <code>settings: {significanceLevel?, seed?, permutationCount?}</code>: the recipe packs the settings into both buffers
and builds <code>result.inference</code> from the same object, and <code>result.setSettings(settings)</code> repacks them per frame
(an invalid setting throws and writes nothing). Caller-packed views are not accepted.</li>
<li><code>result.inference</code> is the <code>getInferenceMetadata</code> of the <code>GPULocalPermutationTest</code> the recipe built (or of
<code>GPULocalMoran</code> without <code>permutation</code>). It holds the alternative, <code>permutationCount</code> (0 for analytic), <code>seed</code>,
<code>significanceLevel</code> (default 0.05), <code>multipleTesting</code> and <code>testedRowsDefinition</code>. An invalid permutation
count or seed throws when the recipe is built.</li>
</ul>
<h4 id="how-it-computes-1">How it computes</h4>
<p>{/* lens:addRateClusterMapRecipe */}</p>
<p><a href="/luma-contributors/fn/rate-cluster-map-recipe">View Rate cluster map (kernel)</a></p>
<p><a href="/luma-contributors/fn/rate-cluster-map-recipe">View Rate cluster map (graph)</a></p>
<h3 id="addperiodcomparisonrecipe"><code>addPeriodComparisonRecipe</code></h3>
<p>Counts two periods of observations per Quadbin cell and returns the classified, coloured change.</p>
<p><a href="/luma-contributors/fn/period-comparison-recipe">View Period comparison (result)</a></p>
<p>Two periods of events to a classified, colored change map.</p>
<p>For <code>measure: 'sum'</code>, pass one <code>sumScale</code> (default 65536) for both aggregation stages and the
comparison. For example, <code>sumScale: 2 ** 18</code> preserves a one-cell change from 0 to <code>2 ** -18</code>;
the default scale rounds that value to zero. Choose a scale with <code>getGPUCellSumScale</code> using the
largest magnitude and group row count across both periods.</p>
<p>Supply aggregation destinations through <code>scratch.before</code> and <code>scratch.after</code>. The two tables'
logical byte ranges must be disjoint, including status words. Every destination must also be
disjoint from recipe inputs used by later stages. For example, <code>scratch.before.sum</code> and
<code>after.values</code> may use adjacent slices of one buffer. A period's <code>sum</code>, <code>minimum</code>, and
<code>maximum</code> destinations require per-row <code>values</code>.</p>
<p>Use <code>output.comparison.mask</code> to supply the union mask destination. The comparison writes 1 for
occupied rows and 0 for the unused tail. Classification and coloring read this same view, which
is also returned as <code>intermediates.mask</code>. Move any previous <code>scratch.mask</code> override to
<code>output.comparison.mask</code>.</p>
<p>The comparison stage separates destination <code>overflow</code> from <code>candidateOverflow</code> inherited from
either aggregation table. Its <code>requiredCount</code> is the retained-input union requirement and becomes
a lower bound after source loss. Inspect <code>status.stages</code> to find the capacity that needs growing;
adding union slots cannot recover an earlier aggregation's dropped cells.</p>
<ul>
<li><code>delta</code> (after minus before) is always defined. <code>ratio</code> and <code>percentChange</code> are NaN, not 0, for cells whose earlier
value is 0; NaN rows are skipped by <code>GPUClassBreaks</code> and take the palette no-data color.</li>
<li><code>zScore</code> is a descriptive score of the change (<code>'poisson'</code>: <code>delta / sqrt(before + after)</code>, or <code>'standardized'</code>
deltas). It has no null distribution and no multiple-testing correction, so a threshold on it is not a significance
level; use <code>addHotSpotAnalysisRecipe</code> or <code>addRateClusterMapRecipe</code> for inference. With <code>measure: 'count'</code> every
union cell has <code>before + after > 0</code>, so the Poisson denominator is never zero.</li>
</ul>
<h4 id="how-it-computes-2">How it computes</h4>
<p>{/* lens:addPeriodComparisonRecipe */}</p>
<p><a href="/luma-contributors/fn/period-comparison-recipe">View Period comparison (kernel)</a></p>
<p><a href="/luma-contributors/fn/period-comparison-recipe">View Period comparison (graph)</a></p>
<h3 id="addchangeofsupportrecipe"><code>addChangeOfSupportRecipe</code></h3>
<p>Moves tract observation counts onto community areas by raster overlap area and reports what each tract could not transfer.</p>
<p><a href="/luma-contributors/fn/change-of-support-recipe">View Change of support (result)</a></p>
<p>Transfers values between two polygon zone systems by area: both systems are rasterized to one grid
(<code>GPUPolygonRasterization</code>), <code>GPUArealInterpolation</code> builds the overlap areas and both weight sets, and
<code>GPUSpatialLag</code> moves <code>sourceValues</code> to the targets as <code>extensiveValues</code> and <code>intensiveValues</code>.</p>
<ul>
<li>Props: <code>grid</code> (<code>GPURasterMetadata</code>), <code>parameters</code> (<code>getGPUPolygonRasterizationParameterValues(grid)</code>),
<code>source</code> and <code>target</code> zone systems (<code>GPUPolygonGeometryPort</code> plus <code>crossingCapacity</code>),
<code>pairCapacity</code>, optional <code>cellWeights</code>, <code>sourceValues</code> and <code>columnCount</code>, <code>categories</code>, <code>denominator</code>,
<code>sourceAnchorCells</code>, <code>spatialContext</code> and <code>output</code> / <code>scratch</code> overrides.</li>
<li>Denominators (default change): extensive <code>'zone'</code>, intensive <code>'overlap'</code>, so a target only partly
covered by sources is the mean of what covers it. Pass <code>denominator: 'zone'</code> for the old intensive result.</li>
<li>Conservation: the result always carries <code>sourceAreas</code>, <code>sourceTransferredFractions</code> and <code>status.invalidCount</code>;
the last one is also in the <code>areal-interpolation</code> stage <code>status</code>. A source entirely outside the targets,
or smaller than a cell, shows up there instead of silently losing mass; <code>sourceAnchorCells</code> rescues the
latter.</li>
<li>Overflow overrides: <code>output.extensiveWeights.status.overflow</code> is the destination
when <code>output.status.overflow</code> is absent. If both are supplied, their buffers and byte offsets
must match. The recipe writes and returns the caller's destination and passes it to both lags;
a dropped overlap pair therefore produces overflow one and NaN transferred values.</li>
<li><code>output.extensiveWeights.status</code> supports one-row uint32 <code>count</code> (the readable CSR prefix),
<code>requiredCount</code> (unclamped distinct pairs), <code>candidateOverflow</code> (reset to zero on this route),
and <code>overflow</code>. A nested <code>requiredCount</code> may differ from <code>output.status.requiredCount</code>; the
producer writes both. Distinct destinations must use separate physical buffers. Unsupported
diagnostics such as <code>complete</code>, <code>unresolvedCount</code> and <code>invalidCount</code> reject with their full paths.</li>
<li>Coordinates: <code>spatialContext</code> omitted is native planar (cell counts are areas). <code>longitude-latitude</code>
requires metric <code>'great-circle'</code> and declares a longitude/latitude raster whose <code>parameters</code> are in degrees.
The areal stage weights each cell by its area on the authalic sphere in the context's length unit squared
(square meters by default; square kilometers with <code>units: 'kilometers'</code>). It measures area, so
<code>local-azimuthal-equidistant</code> frames throw. Rasterization itself only
tests cell centers with straight polygon edges in degrees. For antimeridian crossings or great-circle
edges, set <code>prepare: true</code> or prepare with <code>GPULonLatPolygonPreparation</code>.
The resolved context is returned as <code>result.spatialContext</code>.</li>
<li><code>prepare</code> defaults to false and requires a longitude/latitude context, <code>preparedPositionCapacity</code>
(applied separately to each zone system), and a per-frame <code>preparationParameters</code> view from
<code>getGPULonLatPolygonPreparationParameterValues(edgeModel, settings)</code>. Preparation runs before each
rasterization and preserves zone IDs. Stages <code>source-preparation</code> and <code>target-preparation</code> expose
<code>overflow</code>, <code>requiredCount</code>, <code>invalidCount</code> and <code>approximation</code>.</li>
<li>Accuracy is bounded by the raster resolution (cell centers decide membership), never an exact polygon
intersection.</li>
</ul>
<h4 id="how-it-computes-3">How it computes</h4>
<p>{/* lens:addChangeOfSupportRecipe */}</p>
<p><a href="/luma-contributors/fn/change-of-support-recipe">View Change of support (kernel)</a></p>
<p><a href="/luma-contributors/fn/change-of-support-recipe">View Change of support (graph)</a></p>
<h3 id="addpointsinpolygonschoroplethrecipe"><code>addPointsInPolygonsChoroplethRecipe</code></h3>
<p>Counts points per polygon and classifies the counts into a coloured choropleth.</p>
<p><a href="/luma-contributors/fn/points-in-polygons-choropleth-recipe">View Points-in-polygons choropleth (result)</a></p>
<p>Points to a per-polygon statistic to class breaks to colors, with <code>backend: 'zonal'</code> (default,
<code>GPUZonalStatistics</code>) or <code>'group'</code> (<code>GPUPointInPolygonJoin</code> then dense <code>GPUGroupStatistics</code>). <code>statistic</code>
is <code>'count'</code> (default), <code>'sum'</code>, <code>'mean'</code>, <code>'minimum'</code> or <code>'maximum'</code>; features with no points keep NaN (mean,
minimum, maximum) or 0 (count, sum).
For multipart points (<code>featureOffsets</code>), both backends use the same feature-level membership
reduction: a feature contributes once to every polygon matched by any point part, under
<code>polygons.boundaryRule</code>. Values must be packed float32 with one row per input feature; an offset
packed view is accepted, while a strided view is refused. A provided <code>featureValues</code> output must
be packed float32 with one row per polygon and use a separate buffer from inputs/counts.
Repeated parts in one
polygon do not multiply a value; parts in different polygons contribute to each, so counts summed
over polygons can exceed the input feature count. Empty features contribute nothing. The join
uses a packed feature-by-polygon mask (four bytes per pair), bounded by the device storage-binding
limit, only for value statistics. Count-only multipart recipes request feature counts directly and
do not allocate that matrix. CPU count aggregation and ordinary point value statistics, including
their operation forms, also reuse sparse row assignments instead of retaining a feature-by-polygon
matrix. Dense CPU membership is reserved for multipart value statistics; explicit membership callers
retain the full matrix. Empty point inputs, with or without <code>[0]</code> feature offsets, return zero counts
and sums, NaN means/minima/maxima and zero uncertainty through both backends and operation forms.
Ordinary point vectors preserve their assignment chunk layout on both backends and in zonal
distribution, including nonempty chunks, zero chunks and multiple empty chunks.
Overflow is zero only when polygon leaf/candidate capacities are complete: two polygons with
<code>leafCapacity: 1</code> still report overflow <code>1</code> even with no point queries. The empty reduction preserves
that join diagnostic. Caller <code>featureValues</code> buffers must be separate from both join status words.
The CPU function captures declared geometry and option fields, including inherited getters for
offsets, <code>boundaryRule</code> and <code>candidateCapacity</code>; property ownership cannot change grouping or boundary semantics.
Options supplied by a Proxy getter are read once before resolving defaults. Both choropleth
backends and <code>addZonalDistributionRecipe</code> group by polygon rows (<code>pointFeatureRows</code>), independently
of caller identifiers. These routes never read point or polygon <code>sourceIds</code>, including unused getters.
The published GPU and CPU choropleth operation factories likewise ignore unused ID descriptors
and do not declare logical ID inputs. Inherited source discriminants retain the point-assignment
stage and its loss status in zonal distribution.
Candidate loss sets recipe <code>status.overflow</code>; dependent counts/statistics can then be low.
The <code>point-in-polygon</code> stage retains the join's completeness and uncertainty status.
Value reductions use dense <code>GPUGroupStatistics</code> over distinct memberships for both backend
choices. Its fixed-point grouped sum preserves representable cancellation residuals and does
not scan all input features serially per polygon. Nonfinite polygon candidates increment
uncertainty while valid polygons retain their aggregates.</p>
<p>Both operation factories reject unknown keys in <code>output</code> at construction. The recognized keys are <code>counts</code>, <code>overflow</code>, <code>uncertainCount</code>, and, for non-count statistics, <code>featureValues</code>.</p>
<p><code>computePointsInPolygonsChoroplethOnCPU</code> computes the packed planar aggregate stage for all five
statistics and both backend choices. It uses the exact CPU membership classifier, float64
sum/mean arithmetic and one final float32 rounding. Empty polygons have zero count/sum and NaN
mean/minimum/maximum. Candidate/leaf loss propagates to <code>overflow</code>, so partial statistics are never
reported complete. On loss, CPU retains unsorted polygon-row prefixes; a spatially sorted GPU
recipe can retain a different incomplete prefix for larger polygon sets. The public staged pilot factories
<code>createPointsInPolygonsChoroplethOperation</code> and <code>createCPUPointsInPolygonsChoroplethOperation</code>
(from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>) share this aggregate-stage contract.
They construct named GPU/CPU aggregate operations; they do not reproduce the full colored map.
Use them in the published <code>GPUGraph</code>, whose compiler lowers the GPU aggregate directly. Count
mode publishes <code>counts</code> as its feature values. Other modes also publish <code>featureValues</code>.
Class breaks, palette mapping and geographic preparation remain separate optional recipe stages,
outside these planar aggregate adapters.</p>
<ul>
<li>Coordinates: <code>spatialContext</code> omitted is native planar. <code>longitude-latitude</code> is accepted because the
mapped statistics are topological: containment uses straight polygon edges in degrees (not geodesics) and
for antimeridian crossings or great-circle edges, set <code>prepare: true</code> or prepare with
<code>GPULonLatPolygonPreparation</code>. No density is mapped, so no polygon area is needed; for
a density per square meter use <code>GPUZonalStatistics</code> directly with spherical <code>areas</code>. Other spaces throw.
The resolved context is returned as <code>result.spatialContext</code> (linear edges after preparation).</li>
<li><code>prepare</code> defaults to false and requires a longitude/latitude context, <code>preparedPositionCapacity</code>,
and a per-frame <code>preparationParameters</code> view from
<code>getGPULonLatPolygonPreparationParameterValues(edgeModel, settings)</code>. Both backends prepare before
containment; feature rows and output counts retain their original IDs. Stage <code>polygon-preparation</code>
exposes <code>overflow</code>, <code>requiredCount</code>, <code>invalidCount</code> and <code>approximation</code>.</li>
</ul>
<h4 id="how-it-computes-4">How it computes</h4>
<p>{/* lens:addPointsInPolygonsChoroplethRecipe */}</p>
<p><a href="/luma-contributors/fn/points-in-polygons-choropleth-recipe">View Points-in-polygons choropleth (kernel)</a></p>
<p><a href="/luma-contributors/fn/points-in-polygons-choropleth-recipe">View Points-in-polygons choropleth (graph)</a></p>
<h3 id="addclusterandoutlinerecipe"><code>addClusterAndOutlineRecipe</code></h3>
<p>Clusters points with DBSCAN and outlines each cluster with its convex hull, area and perimeter.</p>
<p><a href="/luma-contributors/fn/cluster-and-outline-recipe">View Cluster and outline (result)</a></p>
<p>The chain of this recipe is listed in the chain table above.</p>
<h4 id="how-it-computes-5">How it computes</h4>
<p>{/* lens:addClusterAndOutlineRecipe */}</p>
<p><a href="/luma-contributors/fn/cluster-and-outline-recipe">View Cluster and outline (kernel)</a></p>
<p><a href="/luma-contributors/fn/cluster-and-outline-recipe">View Cluster and outline (graph)</a></p>
<h3 id="addfleetdwellrecipe"><code>addFleetDwellRecipe</code></h3>
<p>Kepler fleet dwell and track quality require distinct string spellings of track IDs before GPU
allocation: numeric <code>3</code> and text <code>"3"</code> must be assigned distinguishable string IDs.</p>
<p>Finds where vessels stop and totals the dwell time per anchorage zone.</p>
<p>The stops variant forwards <code>trajectories.temporalContext</code>, <code>timestamps</code> and optional <code>timestampsLow</code>
to <code>GPUTrajectoryMetrics</code>. Float32-relative, Int64 words and double-single times are supported; the
declared encoding must match the bound views. Durations use the declared tick unit. The zone-events
variant takes <code>GPUFleetDwellZoneEventsTrajectories</code>: float32-relative or Int64 words only. It rejects
<code>timestampsLow</code> and incompatible declarations before scheduling nodes, and forwards supported contexts
to <code>GPUZoneEvents</code>.
Both variants reject incompatible time declarations before registering their recipe outputs, so
the caller can correct the declaration and retry on the same graph with the same recipe ID.</p>
<p>Only the GPU-written <code>stops.status.count</code> prefix enters the zone join. A private adapter view gives
unused slots nonfinite coordinates, which the join excludes before counting candidates; the public
centroids keep the metrics contributor's zero-filled padding. An empty stop list therefore cannot
consume <code>zones.candidateCapacity</code> or set <code>status.joinOverflow</code> because of spare stop slots.
<code>joinOverflow</code> still reports capacity loss among real stop candidates, and <code>joinUncertainCount</code>
reports unresolved containment among them. Check those words and the metrics stage's overflow before
using a per-zone summary as complete.
When caller-owned centroids and a stop mask occupy disjoint subviews whose aligned storage bindings
overlap, the recipe produces the mask and private join positions in separate dispatches. For example,
two centroids at bytes 0–15 and two mask values at bytes 16–23 of one buffer remain supported.</p>
<p><a href="/luma-contributors/fn/fleet-dwell-recipe">View Fleet dwell by zone (result)</a></p>
<p>The chain of this recipe is listed in the chain table above.</p>
<h4 id="how-it-computes-6">How it computes</h4>
<p>{/* lens:addFleetDwellRecipe */}</p>
<p><a href="/luma-contributors/fn/fleet-dwell-recipe">View Fleet dwell by zone (kernel)</a></p>
<p><a href="/luma-contributors/fn/fleet-dwell-recipe">View Fleet dwell by zone (graph)</a></p>
<h3 id="addspatialregressionrecipe"><code>addSpatialRegressionRecipe</code></h3>
<p>Fits observations per tract on income and car-free households and tests the residuals for spatial dependence.</p>
<p><a href="/luma-contributors/fn/spatial-regression-recipe">View Spatial regression (result)</a></p>
<p>The chain of this recipe is listed in the chain table above.</p>
<h4 id="how-it-computes-7">How it computes</h4>
<p>{/* lens:addSpatialRegressionRecipe */}</p>
<p><a href="/luma-contributors/fn/spatial-regression-recipe">View Spatial regression (kernel)</a></p>
<p><a href="/luma-contributors/fn/spatial-regression-recipe">View Spatial regression (graph)</a></p>
<h3 id="addstraightlinecatchmentsrecipe"><code>addStraightLineCatchmentsRecipe</code></h3>
<p>Allocates every raster cell to its nearest facility and sums a value raster per catchment.</p>
<p><a href="/luma-contributors/fn/straight-line-catchments-recipe">View Straight-line catchments (result)</a></p>
<p>The chain of this recipe is listed in the chain table above.</p>
<p><code>output.statistics</code> supports partial overrides of exactly six columns: <code>cellCount</code>, <code>validCount</code>,
<code>sum</code>, <code>mean</code>, <code>minimum</code> and <code>maximum</code>. Each supplied destination is retained; omitted columns
use graph storage. <code>cellCount</code> includes every assigned cell and <code>validCount</code>
includes cells with accepted values. The sum, mean, and extrema use the value raster's units. <code>statistics.status.overflow</code> is the one-row uint32 out-of-range-zone flag and must
share the outer <code>status.overflow</code> destination. Moment and dictionary destinations, including
<code>populationVariance</code>, and other unwritten status destinations reject before allocation; use
<code>GPURasterZonalStatistics</code> directly to request those columns.</p>
<h4 id="how-it-computes-8">How it computes</h4>
<p>{/* lens:addStraightLineCatchmentsRecipe */}</p>
<p><a href="/luma-contributors/fn/straight-line-catchments-recipe">View Straight-line catchments (kernel)</a></p>
<p><a href="/luma-contributors/fn/straight-line-catchments-recipe">View Straight-line catchments (graph)</a></p>
<h3 id="addshorelinechangerecipe"><code>addShorelineChangeRecipe</code></h3>
<p>{/* lens:addShorelineChangeRecipe */}</p>
<p>Pass directed baseline lines and one or more station coordinates. <code>GPULinearReferencing</code> snaps
each station to the nearest baseline segment within <code>radius</code>. The segment tangent and
<code>seawardSide</code> orient the cast. When a repeated vertex wins the snap, the cast uses the next
nonzero segment incident to that vertex, or the previous incident segment at the end of the line.
For regular spacing, generate station coordinates at chosen measures with <code>GPULineLocate</code>. The snap radius is one finite, nonnegative float32 word.</p>
<p>Give each acquisition one feature row, with 1–64 dates total. Supply <code>shorelines.featureOffsets</code>
to group multipart linestrings. Line and feature offsets must follow the packed geometry contract.
With multiple intersections for one station and acquisition, the most seaward crossing wins.
The recipe considers both endpoints of a collinear overlap. Signed distance is positive seaward
and negative landward relative to the snapped baseline point.</p>
<h4 id="parameters">Parameters</h4>
<p>Use <code>getGPUShorelineChangeParameterValues(settings)</code> to fill the caller-owned float32 view of
<code>GPU_SHORELINE_CHANGE_PARAMETER_LENGTH</code> (65) words. The packer computes Student t critical
values in binary64 before packing them for the GPU.</p>
<table>
<thead>
<tr>
<th>Setting</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>landwardDistance</code></td>
<td>Nonnegative landward reach in native coordinate units.</td>
</tr>
<tr>
<td><code>seawardDistance</code></td>
<td>Nonnegative seaward reach in native coordinate units. At least one reach must be positive after float32 rounding.</td>
</tr>
<tr>
<td><code>seawardSide</code></td>
<td><code>'left'</code> or <code>'right'</code> when looking along the baseline's vertex order.</td>
</tr>
<tr>
<td><code>confidenceLevel</code></td>
<td>Two-sided confidence level for the ordinary regression slope, in <code>(0, 1)</code>. Defaults to <code>0.95</code>.</td>
</tr>
</tbody>
</table>
<p>Shape, capacity and context metadata are fixed at declaration. Replay can rewrite geometry, snap
radius, dates, positional uncertainty and packed settings. Use a common local or projected planar
frame and <code>temporalContext</code> with <code>unit: 'second'</code> and <code>encoding: 'float32-relative'</code>. Rebase
coordinates and the time epoch near the data for float32 precision. Declare
<code>baselineCandidateCapacity</code> for the station batch separately from <code>pairCapacity</code>. The shoreline
side uses a full BVH. Packed views and scratch are subject to device binding limits.</p>
<h4 id="outputs-and-status">Outputs and status</h4>
<table>
<thead>
<tr>
<th>Destination</th>
<th>Format and rows</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>transects.positions</code></td>
<td><code>float32x2</code>, two positions per station, landward end first</td>
</tr>
<tr>
<td><code>transects.lineOffsets</code></td>
<td><code>uint32</code>, station count plus one</td>
</tr>
<tr>
<td><code>transects.validity</code></td>
<td><code>uint32</code>, one flag per station</td>
</tr>
<tr>
<td><code>distances</code> and <code>validity</code></td>
<td><code>float32</code> and <code>uint32</code>, one row per station and date in transect-major order</td>
</tr>
<tr>
<td><code>validCount</code></td>
<td><code>uint32</code>, per station, counting selected crossings with finite dates</td>
</tr>
<tr>
<td><code>endpointRate</code> and <code>regressionRate</code></td>
<td><code>float32x4</code>, per station, in estimate, half-width, lower bound, upper bound order</td>
</tr>
<tr>
<td><code>status.complete</code></td>
<td><code>uint32</code>, one word certifying crossing completeness</td>
</tr>
<tr>
<td><code>status.requiredCandidateCount</code></td>
<td><code>uint32</code>, one baseline candidate retry word. Omit the caller destination to use a graph-owned view.</td>
</tr>
</tbody>
</table>
<p>The result aliases the original station ID and date views. Use <code>transectRow * dates.length + dateRow</code>
to locate a crossing. Missing crossings have a NaN distance and zero validity. The earliest and
latest usable dates determine the endpoint rate (EPR). The lowest input date row wins at either
tied endpoint. EPR requires two distinct dates. Its half-width (EPRunc) is the quadrature of the
two positional uncertainties divided by elapsed years. Use NaN for unavailable uncertainty.</p>
<p>Ordinary least squares uses all usable observations, including repeated times, and requires at least
three observations with temporal spread. The slope interval uses <code>n - 2</code> degrees of freedom and
the packed confidence setting. Rates use native coordinate units per 365.25-day Julian year.
Missing estimates and interval lanes use NaN. If the residual sum of squares exceeds the finite
float32 range, the interval lanes remain NaN and the finite slope is retained.</p>
<p>A baseline candidate or BVH capacity loss, pair overflow, unresolved retained intersection, or
unusable cast parameters clears <code>outputs.status.complete</code> and withholds all crossing and rate
rows. Transect geometry remains separately available and can be provisional after baseline
capacity loss. A missing intersection inside a valid search window is ordinary missing data.
Check <code>baseline-referencing.candidateOverflow</code> and <code>outputs.status.requiredCandidateCount</code> for
baseline loss and retry size. After baseline leaf loss, the retry count covers retained leaves.
The <code>shoreline-intersection</code> stage exposes <code>count</code>, <code>requiredCount</code>, <code>overflow</code> and
<code>unresolvedCount</code>. Its unresolved count covers retained pairs and can be a lower bound under
overflow. The <code>crossing-selection</code> stage reports <code>complete</code> and separately counts unresolved
proper-hit coordinates with a nonfinite position, a nonfinite or subnormal reconstruction
denominator, or an absolute unit-direction cross product at most <code>2^-12</code>.</p>
<p>The formulas and sign convention follow sections 6.3 and 7 of the <a href="https://doi.org/10.3133/ofr20211091">USGS DSAS 5.1 user guide</a>.
The binary64 fixture uses original geometry built from twelve survey labels in the DSAS 4.3 manual.
The labels give EPR 1.09 and LRR 1.34 at published precision and a 95% half-width of 0.49130003
(0.49 to two decimals). The worked example reports 0.50. <a href="https://cmgds.marine.usgs.gov/publications/DSAS/of2008-1278/data/DSASv4_3.pdf#page=49">USGS DSAS 4.3 manual, p. 49</a></p>
<h2 id="ancillary-weighted-redistribution">Ancillary-weighted redistribution</h2>
<p><a href="/luma-contributors/docs/api/gpu-spatial-analysis/dasymetric-redistribution">Dasymetric redistribution</a> combines fractional source-cell coverage,
an ancillary raster and explicit whole-cell target ownership. Source totals remain traceable through
allocated and unallocated outputs; the recipe does not approximate target polygon intersections by
multiplying marginal coverage fractions.</p>`};export{e as default};