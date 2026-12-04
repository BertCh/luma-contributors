var e={slug:`api/analysis-catalog`,title:`Analysis catalog`,html:`<h1 id="analysis-catalog">Analysis catalog</h1>
<p>Browse the <a href="/luma-contributors/explore/">interactive catalog</a> for contributors across dataframe, spatial analysis,
network, raster and terrain analysis. Contributor cards include examples, parameters and recorded
input/output figures where available. For example, open <a href="/luma-contributors/fn/point-density">point density</a> for its
recorded GPU computation on a small real dataset. Entries without a recording remain discoverable
in the catalog.</p>
<p>The package root, <code>@luma-contributors/analysis</code>, exports the lookup functions
<code>searchGPUAnalysisTasks</code>, <code>queryGPUAnalysisOperators</code>, <code>getGPUAnalysisOperator</code>, and
<code>getGPUAnalysisOperatorForms</code>, along with their argument and result types. Use
<code>@luma-contributors/analysis/catalog</code> for the full operator and capability catalogs, data ontology,
analysis advice, and audit helpers.</p>
<p>Look up one operator by its package entry point and export name.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {getGPUAnalysisOperator} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> pointDensity</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> getGPUAnalysisOperator</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  package: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  exportName: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'GPUPointDensity'</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">console.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">log</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(pointDensity?.summary);</span></span></code></pre>
<p>The Kepler example’s <a href="https://github.com/visgl/luma-contributors/blob/master/examples/deck/kepler-compute/VALIDATION-CATALOG.md">validation and regression catalog</a> binds the existing GTWR, space-time kriging, Vecchia, applicability, conformal, scoring and FDR contributors with executable forms and diagnostics tables.</p>
<p>Kepler's geometry operations require finite float32 projected XY. Buffer routes additionally
require raw source XY to fit finite float32 before projection, even if a local frame could make an
out-of-range source coordinate fit. Both dissolved and per-feature buffers validate every source
before collection-wide tolerance calculation or GPU workspace allocation. Correct the source coordinates for
this input error. Buffer capacity retries remain available for finite inputs whose arrangement
needs more storage; additional capacity cannot repair NaN, infinity or float32 coordinate overflow.
The geometry validity binding instead retains each offending source row with a
<code>non-finite-coordinate</code> diagnostic and still reports valid source rows.</p>
<p>Kepler's native MultiPoint, MultiLineString and MultiPolygon readers consume every GeoArrow chunk
through the public geometry preparation path. Source row order, empty features, actual XY and
cumulative feature, line, polygon and ring offsets are preserved, including zero physical chunks.
The readers accept XY planar geometry of their named family. Float64 coordinates that lose
precision under the default reject-loss policy (for example 0.1) and XYZ input are refused.
The installed Apache Arrow runtime also refuses int64-offset columns because it lacks LargeList.
Spherical edges are refused whether declared at the descriptor top level or in metadata;
conflicting declarations are refused.</p>
<p>Kepler's <code>polygon-triangles</code> tables use the same CPU/GPU publication schema. Each counted triangle
retains its source and triangle IDs, including original part indices after empty parts. <code>degeneracy</code> is <code>none</code>, <code>line</code> or <code>point</code>, with Polygon,
LineString or Point geometry respectively; the catalog therefore declares mixed geometry.</p>
<p>Kepler's <code>listCatalogEntries()</code> lists the full analysis catalog and explicitly qualified binding
extensions. Every row has an <code>identity</code> with <code>package</code> and <code>exportName</code>. Use both fields to join
bindings and lens scenarios and to key UI rows. The network and spatial
<code>addVisibilityGraphRecipe</code> exports have separate rows. The <code>runnable</code> field reports how an entry
can run in the host, and <code>reason</code> describes entries with no runnable route. For entries with
bindings, <code>engine</code> reports the execution routes available across those bindings. The <code>bindingIds</code>
and <code>lensScenarioIds</code> fields identify the registered operations and scenarios for that identity.
<code>groupCatalogLensScenarios()</code> returns a map keyed by <code>JSON.stringify([package, exportName])</code> for
scenarios with a resolvable identity.</p>
<h3 id="kepler-binding-transport-and-admission">Kepler binding transport and admission</h3>
<p>The Gaussian predictive score, ensemble score and FDR bindings accept native numeric tables as
well as point features. Their input port has <code>acceptsTable: true</code>; native transport is
<code>{type: 'table', table}</code> through the typed catalog data route (<code>runDataGpu</code> for GPU execution).
Feature transport remains a FeatureCollection with numeric properties and optional point geometry.
Native tables declare <code>rowCount</code>, matching <code>columns</code> and <code>columnTypes</code> keys, and that many values
in every column; <code>geometryColumn</code> is absent. Required numeric column mappings still apply.
Column-only tables need no synthetic points or geometry vertex count. The binding's
<code>maximumFeatures</code> is a total row cap on the table route (2,048 for these validation bindings),
and a feature cap on the feature route; geometry-specific admission applies only to features.
<code>feature_index</code> identifies the zero-based input row in either transport, not a caller ID.
Output <code>geometryFromInput: 'points'</code> means inherit the selected input's geometry: native tables
remain geometry-free and feature results preserve their point geometry. The older scalar
<code>geometry</code> field is a compatibility fallback. Clip output similarly uses
<code>geometryFromInput: 'features'</code> to inherit the subject's line or polygon geometry.</p>
<p>Binding parameters accept finite numbers or trimmed decimal/scientific numeric text matching
<code>^[+-]?(?:\\d+(?:\\.\\d*)?|\\.\\d+)(?:[eE][+-]?\\d+)?$</code>, for example <code>-0.5</code>, <code>.25</code>, <code>1.</code> or <code>2e-3</code>.
Scalar numeric parameters reject hexadecimal, binary and octal text, booleans and arrays;
integer parameters additionally require whole numbers. Numeric lists accept arrays of finite
numbers or comma-separated decimal/scientific text, rejecting empty entries. Both explicit spellings of a numeric alias
are validated before comparing them, and conflicting values reject rather than choosing one.
For the generated ten-step FTLE binding, <code>timeStep</code> is signed seconds in [-1, 1], excluding zero:
<code>Math.fround(timeStep * 10)</code> must also be finite and nonzero. A tiny nonzero double whose duration
rounds to Float32 zero is refused. The flow-map packs the step itself as Float32 too: choose
<code>Math.fround(timeStep)</code> finite and nonzero. The current duration-only check can admit <code>-1e-46</code>,
which packs to negative zero and cannot advance particles, even though its ten-step duration is
nonzero in Float32. A negative step that remains nonzero in Float32 selects backward integration.</p>
<p>Units follow the selected binding route: geographic metric-grid controls use metres after local
projection; planar controls use coordinate units. Explicit <code>source-coordinate-units</code> metadata
means source coordinate units. Legacy <code>unit: 'crs'</code> retains the conservative label <strong>CRS units</strong>;
it does not promise metres or a particular projection. Consult each binding's coordinate mode,
column mappings, numeric constraints and capacity limits before executing it.</p>
<p><code>result.stages</code> is optional. Raster embedding PCA and projection supply it with each stage's
CPU/GPU execution location, including the CPU eigensolver. Check for its presence before
iterating. Scoring and FDR results may omit it. When stages are absent, read
<code>result.dispatchedContributors</code> if supplied as evidence of actual GPU work; that list
does not reconstruct CPU stages or certify the complete pipeline. If neither field is supplied,
execution-stage evidence is unavailable. A GPU binding may contain CPU stages; do not infer
every stage's location from its engine or reconstruct supplied provenance from contributor names.</p>
<p>Kepler's bucketed CPU DBSCAN route admits at most <strong>20,000 total input points</strong>. The curated
cluster-and-footprint recipe has a separate limit of <strong>6,000 total input points</strong> on both CPU and
GPU routes. These are total-input admission limits, not per-chunk limits or a general GPU DBSCAN
ceiling. The Kepler ICP binding accepts <code>maximumIterations</code>, with a default of 10 and a range
of 1–30. The producer's independent default is 20 with range 1–100.</p>
<p>Enabled next actions preserve geometry-free results as typed table text. Keeping a table run
captures its original scalar schema and values in a <code>source-table</code> snapshot, including caller
columns named <code>row_index</code>; replay does not generate replacement row indices. This source admits
at most 100000 total rows, 64 columns, 1000000 cells and 262144 JSON characters per snapshot;
consuming bindings may enforce smaller row limits. Nonfinite numeric missing-value sentinels and
signed zero survive serialization. The original three host source operations retain their order,
with <code>source-table</code> appended.</p>
<p>Saved conflicting spellings open as a blocked editable form. Correct the canonical control or
reset edits before Run; default invocation parsing and every execution route still reject
explicit conflicts.</p>
<p>Find an operation: <a href="#spatial-analysis-chooser">spatial</a>, <a href="#network-chooser">network</a>,
<a href="#terrain-chooser">terrain</a>, <a href="#raster-analysis-chooser">raster</a>,
<a href="#dataframe-analysis-chooser">dataframe</a>, <a href="#geospatial-chooser">geospatial</a>,
<a href="#point-cloud-analysis-chooser">point cloud</a>, <a href="#gaussian-splat-analysis-chooser">Gaussian splat</a>,
or <a href="#computation-records-and-views-chooser">computation records and views</a>.</p>
<h3 id="kepler-metric-sphere-selection-for-gaussian-splats">Kepler metric sphere selection for Gaussian splats</h3>
<p>Kepler's GPU-only <code>splat-select-sphere</code> binding uses
<a href="/luma-contributors/docs/api/splat-analysis#gpusplatselection"><code>GPUSplatSelection</code></a> to retain valid Gaussian centres
inside a closed sphere in one decoded local Cartesian scene. Both routes accept 1 through 4,096
input rows (<code>MAXIMUM_CATALOG_SPLAT_ROWS</code>), subject to device storage binding limits.</p>
<p>Import <code>runCatalogResidentSplatSelection</code> from <code>@luma-contributors/kepler</code> and call
<code>runCatalogResidentSplatSelection({device, signal}, scene, {center, radiusMeters})</code> for resident
columns. Supply <code>scene.rowCount</code>, <code>scene.metersPerUnit</code> and one live luma.gl <code>Buffer</code> per column
on <code>device</code>, with <code>STORAGE</code> usage and tightly packed data starting at byte zero.</p>
<table>
<thead>
<tr>
<th>Scene column</th>
<th>Packed values per row</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>positions</code></td>
<td>Three float32 centre coordinates in scene units</td>
</tr>
<tr>
<td><code>scales</code></td>
<td>Three float32 linear one-sigma axis lengths in scene units</td>
</tr>
<tr>
<td><code>rotations</code></td>
<td>Four float32 quaternion components in wxyz order</td>
</tr>
<tr>
<td><code>opacities</code></td>
<td>One float32 linear opacity</td>
</tr>
<tr>
<td><code>sourceIds</code></td>
<td>One uint32 caller ID</td>
</tr>
<tr>
<td><code>mask</code> (optional)</td>
<td>One uint32 word. Zero excludes the row before Gaussian validity checks.</td>
</tr>
</tbody>
</table>
<p>For a geometry-free scalar table use
<code>runCatalogOperationAsync(SPLAT_SELECTION_BINDING, {center, radiusMeters, metersPerUnit}, {scene}, {device, signal})</code>
with <code>scene</code> as a catalog table input (<code>{type: 'table', table}</code>). Supply numeric <code>x</code>, <code>y</code>, <code>z</code>,
<code>scale_x</code>, <code>scale_y</code>, <code>scale_z</code>, <code>rotation_w</code>, <code>rotation_x</code>, <code>rotation_y</code>, <code>rotation_z</code>, <code>opacity</code>
and <code>source_id</code> columns. The optional numeric <code>mask</code> uses the same uint32 convention. Use
<code>table.coordinateSystem: 'planar'</code> or omit the declaration for local Cartesian coordinates.
Workflow table decoding preserves explicit coordinate declarations, so <code>EPSG:4326</code> is rejected
by the binding before upload on both the direct table and workflow routes.</p>
<p>Supply three scene-coordinate components in <code>center</code> that round to finite float32 values. The
positive <code>radiusMeters</code> divided by <code>metersPerUnit</code> must round to a positive normal finite float32.
The boundary is inclusive at float32 precision. <code>metersPerUnit</code> must be finite and positive, apply
to all three axes and keep finite float32 coordinates finite when converted to meters. Meter
coordinates scale about the scene origin.</p>
<table>
<thead>
<tr>
<th>Report table</th>
<th>Contents</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>selected-splats</code></td>
<td>Retained centres in ascending <code>source_row</code> order, exact <code>source_id</code> values through <code>0xfffffffe</code>, <code>validity = 1</code>, local <code>x</code>, <code>y</code>, <code>z</code> and local <code>x_meters</code>, <code>y_meters</code>, <code>z_meters</code>. The missing ID word <code>0xffffffff</code> becomes null.</td>
</tr>
<tr>
<td><code>splat-selection-status</code></td>
<td>One row with <code>row_count</code>, <code>count</code>, <code>invalid_count</code> for unmasked invalid Gaussian rows, and <code>meters_per_unit</code>. The status row is present for an empty selection.</td>
</tr>
</tbody>
</table>
<p>Keep caller-owned resident buffers alive with stable contents until the promise settles. The
session owns its scratch and outputs and reads back counts and retained rows. Pass an abort
signal to withhold superseded results. A cancelled run drains submitted work before releasing
its resources and rejecting.</p>
<h3 id="kepler-network-snapping">Kepler network snapping</h3>
<p><code>network-snap-points</code> takes Point and MultiPoint features and a LineString or MultiLineString
network. It accepts up to 5,000 point positions, 20,000 line features and 200,000 line vertices.
The built network is limited to 50,000 edges. <code>maximumSnapDistance</code> defaults to 100 and accepts
values from 0 to 1,000,000 inclusive. A point exactly at that distance is eligible. Distances use
planar coordinate units or metres in a local azimuthal equidistant frame for <code>EPSG:4326</code>.</p>
<p>The <code>snapped-points</code> table has one row per input point position, including the parts of a
MultiPoint in input order. <code>source_id</code> identifies the caller's point feature. <code>edge_id</code> identifies
the built edge, and <code>edge_source_id</code> identifies the caller's line feature. <code>fraction</code> measures
position along the whole built edge from its first node. Unsnapped rows retain their input
position and carry null edge, fraction and distance fields. An empty network emits these rows
with an empty <code>dispatchedContributors</code> list and no <code>summary.snap_search</code> field. At the raw GPU
operator boundary the missing-edge word is <code>0xffffffff</code>, and missing fractions and distances are <code>-1</code>.</p>
<p>Explicit CPU execution and GPU fallback share the same snap adapter. For eligible queries and
segment endpoints that pack exactly into float32, it gives <code>computeMapMatchingOnCPU</code> one
disconnected CSR edge per segment and one track per point. The result seeds a host search on the
original projected coordinates. The host checks every segment's bounding box per query and
evaluates candidates whose bounds can match or improve the best distance. It resolves ties by
built-edge order and then segment order. Zero-radius hits require a closed bounding-box hit
and a certified orientation of zero. Queries with nonfinite projected coordinates remain
unsnapped. Coordinates that lose precision in float32 packing use host selection directly.
The <code>network-flow-aggregation</code> binding batches both ends of each valid pair through this
adapter. <code>network-cost-matrix</code> batches origins followed by destinations. Each uses its own
routing and row mapping.</p>
<p>Automatic execution prefers WebGPU when a device is supplied. The GPU search pads the caller's
radius for float32 roundoff. The host checks zero-radius rows, hits near zero or the caller's
limit, and hits where a competing segment's bounds overlap the candidate's rounding interval.
Other interior hits retain their float32 distance and segment fraction. Even on this path the
host can visit every segment's bounds for a hit. Nonfinite projected topology or magnitudes
above <code>2 ** 60</code> require host checks. Extreme float64 differences and products can underflow
or overflow in host distance and fraction calculations.</p>
<p>The shared host search is <a href="/luma-contributors/docs/api/gpu-network/operators#float64-nearest-segment"><code>computeNearestSegmentOnCPU</code></a>.
Kepler also rechecks a GPU-selected segment when distinct original endpoints pack to the same
float32 point or when the GPU reports an endpoint and the Float64 projection lies in the interior.</p>
<p>For geographic data, the segment distance and projection are computed in the local search
frame. The whole-edge fraction places the published point on the source polyline using the
same interpolation as shortest paths and service-area slices. Latitude and ordinary longitude
interpolate linearly. Segments that cross the antimeridian interpolate along the wrapped
longitude delta and preserve the source endpoints.</p>
<h2 id="the-operator-catalog">The operator catalog</h2>
<p>The interactive catalog links to recorded runs. The operator catalog is a data model that lists
every exported contributor class and every <code>add*Recipe</code> function of all ten entry
points: <code>analysis-core</code>, <code>computation-record</code>, <code>gpu-spatial-analysis</code>, <code>gpu-network</code>,
<code>gpu-terrain</code>, <code>raster-analysis</code>, <code>dataframe-analysis</code>, <code>pointcloud-analysis</code>, <code>splat-analysis</code> and
<code>geospatial-analysis</code>. <code>analysis-core</code> includes
<a href="/luma-contributors/docs/api/analysis-core/dirty-region-invalidation#gpudirtyregioninvalidation"><code>GPUDirtyRegionInvalidation</code></a>,
<a href="/luma-contributors/docs/api/analysis-core/fitting-kernels#gpuadaptivetimestep"><code>GPUAdaptiveTimeStep</code></a>,
<a href="/luma-contributors/docs/api/analysis-core/fitting-kernels#gpucounterrandomstream"><code>GPUCounterRandomStream</code></a> and the fitting producers
<a href="/luma-contributors/docs/api/analysis-core/fitting-kernels#gpudensenetwork"><code>GPUDenseNetwork</code></a>, <a href="/luma-contributors/docs/api/analysis-core/fitting-kernels#gpufittingcoordinateencoder"><code>GPUFittingCoordinateEncoder</code></a>, <a href="/luma-contributors/docs/api/analysis-core/fitting-kernels#gpufittinggradientsums"><code>GPUFittingGradientSums</code></a>, <a href="/luma-contributors/docs/api/analysis-core/fitting-kernels#gpufittingminibatchorder"><code>GPUFittingMinibatchOrder</code></a> and
<a href="/luma-contributors/docs/api/analysis-core/fitting-kernels#gpuadamstep"><code>GPUAdamStep</code></a>.
<a href="/luma-contributors/docs/api/analysis-core/fitting-kernels#gpumultilevelmontecarlo"><code>GPUMultilevelMonteCarlo</code></a> estimates a finest-model mean from coupled simulations.</p>
<p><a href="/luma-contributors/docs/api/analysis-core/ensemble-kalman-filter#gpuensemblekalmanfilter"><code>GPUEnsembleKalmanFilter</code></a>
assimilates point observations into a gridded forecast ensemble.</p>
<p><a href="/luma-contributors/docs/api/analysis-core/ensemble-kalman-filter#gpuparticlefilterlocalization"><code>GPUParticleFilterLocalization</code></a>
updates a planar pose ensemble from odometry and one occupancy or landmark-range observation.</p>
<p><a href="/luma-contributors/docs/api/analysis-core/fitting-kernels#gpuensemblecmaes"><code>GPUEnsembleCMAES</code></a> fits continuous
parameters when each forward evaluation returns a scalar loss.
<a href="/luma-contributors/docs/api/analysis-core/fitting-kernels#gpuensemblecmaesbatch"><code>GPUEnsembleCMAESBatch</code></a> evaluates
one population and provides matched GPU and CPU graph forms.</p>
<p><a href="/luma-contributors/docs/api/analysis-core/fitting-kernels#gpuposeleastsquares"><code>GPUPoseLeastSquares</code></a> makes one
robust, damped reprojection attempt per independent calibrated pinhole pose.</p>
<p><a href="/luma-contributors/docs/api/analysis-core/active-sets#gpuactiveset"><code>GPUActiveSet</code></a> compacts masked rows and prepares
indirect dispatch. <a href="/luma-contributors/docs/api/analysis-core/active-sets#gpuactivesetpropagation"><code>GPUActiveSetPropagation</code></a>
records activation rounds and logical work on an index grid.</p>
<p><a href="/luma-contributors/docs/api/analysis-core/fitting-kernels#gpuscenarioensemble"><code>GPUScenarioEnsemble</code></a> runs a caller GPU
model over scenario batches and summarizes aligned cells.</p>
<p><a href="/luma-contributors/docs/api/analysis-core/certified-decision#gpucertifieddecision"><code>GPUCertifiedDecision</code></a> filters packed
orientation, incircle and threshold signs and identifies uncertain rows for CPU rechecking.</p>
<p>The neural compute kernels are available through
<a href="/luma-contributors/docs/api/analysis-core/neural-kernels#gpuneuralkernelset"><code>GPUNeuralKernelSet</code></a> or directly as
<a href="/luma-contributors/docs/api/analysis-core/neural-kernels#gpuneuralactivation"><code>GPUNeuralActivation</code></a>,
<a href="/luma-contributors/docs/api/analysis-core/neural-kernels#gpuneuralconvolution"><code>GPUNeuralConvolution</code></a>,
<a href="/luma-contributors/docs/api/analysis-core/neural-kernels#gpuneuraldeformableconvolution"><code>GPUNeuralDeformableConvolution</code></a>,
<a href="/luma-contributors/docs/api/analysis-core/neural-kernels#gpuneuraldepthwiseconvolution"><code>GPUNeuralDepthwiseConvolution</code></a>,
<a href="/luma-contributors/docs/api/analysis-core/neural-kernels#gpuneuralflashattention"><code>GPUNeuralFlashAttention</code></a>,
<a href="/luma-contributors/docs/api/analysis-core/neural-kernels#gpuneuralmatmul"><code>GPUNeuralMatMul</code></a>,
<a href="/luma-contributors/docs/api/analysis-core/neural-kernels#gpuneuralresiduallayernorm"><code>GPUNeuralResidualLayerNorm</code></a>, and
<a href="/luma-contributors/docs/api/analysis-core/neural-kernels#gpuneuralrotaryembedding"><code>GPUNeuralRotaryEmbedding</code></a>.
A test fails when an exported contributor or recipe has no entry.</p>
<p>Each operator has a primary capability family (<code>network-routing</code>,
<code>terrain-hydrology</code>, <code>raster-focal</code>, <code>raster-time-series</code>, <code>dataframe-aggregation</code>,
<code>pointcloud-ground</code>), its package, input and output data kinds, an optional one-line <code>summary</code>,
<code>dimensionality</code> (<code>'2d+time'</code> for temporal operators, <code>'3d'</code> for point clouds and splat scenes),
and the tests and documentation that cover it.</p>
<p>All 261 original spatial descriptors now have summaries from public TSDoc, with editorial overrides
where the opening documentation is absent or chiefly provenance. Both spatial and all-entry text
queries search these summaries. The static metadata is prepared by
<code>node scripts/generate-spatial-catalog-summaries.mjs</code>; review its printed module before updating
<code>spatial-analysis-operator-summaries.ts</code>. Text queries use these prepared summaries; route metadata
comes from the source-owned planner records described below.
The type remains optional for other catalog extensions; consumers should fall back to <code>exportName</code>
when a record has no summary.</p>
<p>An operator's identity is its full entry-point <code>package</code> plus <code>exportName</code>. The spatial and network
entry points each export <code>addVisibilityGraphRecipe</code>: the spatial CSR recipe builds adjacency and
degree, while the network CSR recipe adds exact or sampled network metrics. Pass both fields to
<code>getGPUAnalysisOperator</code> for either recipe. A bare name still resolves when unique and throws when
ambiguous. Catalog records, evidence, limits and arrays are frozen and their types are readonly;
copy a descriptor before adding application-specific fields.</p>
<p>The canonical data-kind tuple and <code>REUSED_ANALYSIS_OPERATORS</code> are also frozen at declaration;
mutating them cannot change a later guard or discovery call.</p>
<p>Neither visibility recipe produces polygons. The spatial recipe's CSR mode reports <code>count</code>,
<code>requiredCount</code>, <code>overflow</code>, <code>candidateOverflow</code> and <code>invalidCount</code>; network CSR adds its network
metric statuses, including <code>zeroWeightCycle</code>. The dense reference overload retains its packed
status and result layout.</p>
<p>The website inventory retains each overload's props and return fields. Its checker selects the
contract from the example call's inline literal <code>mode</code>; for visibility an omitted mode selects
the reference overload. Required options distinguish overloads when multiple modes allow omission.
Explicit CSR calls are checked against CSR return fields. Overload examples
with an unresolved or unknown mode fail validation. Documentation and same-name lens evidence
use the full entry-point identity. Extraction deduplicates actual re-exports and reports eligible
declarations with missing qualified metadata, including public factories.</p>
<p><code>getGPUAnalysisCapabilityCatalog()</code> derives each family's <code>operators</code> and <code>operatorIdentities</code> from
the finalized records. Use <code>operatorIdentities</code> to retain entry-point information. Historical
<code>GPU_SPATIAL_ANALYSIS_CAPABILITIES</code> membership stays unchanged.</p>
<p>Join an operator's <code>primaryCapability</code> to the capability's <code>id</code>. The capability carries the
discovery domain, pipeline stage and related capability IDs. The website inventory stores the
capability ID as <code>ontology.capability</code>.</p>
<p>The all-entry records for <code>GPUConstrainedDelaunayTriangulation</code>, <code>GPUDelaunayTessellation</code>,
<code>GPUMinimumBounds</code> and <code>GPUPolygonTriangulation</code> also expose optional <code>forms.cpu</code> and <code>forms.gpu</code>
identities. For example, the minimum-bounds record links <code>CPUMinimumBoundsOperation</code> and
<code>GPUMinimumBoundsOperation</code>, each qualified by <code>@luma-contributors/analysis/gpu-spatial-analysis</code>.
These are operation forms of the existing contributor, so they add no contributor records.
Polygon triangulation's forms use that public spatial entry even though their implementation
lives in analysis-core. Omitted <code>forms</code> means no form metadata was recorded.</p>
<h3 id="stability-tiers">Stability tiers</h3>
<p>Every operator and capability record carries a <code>stability</code> field. All records are
<code>'experimental'</code> today. An experimental API may change or be removed before or after the
alpha without a deprecation period.</p>
<p>A <code>'stable'</code> record must meet every part of the R19-22 admission rule.</p>
<ul>
<li>An independent correctness oracle.</li>
<li>A CPU twin or a documented reason for having none.</li>
<li>A documentation heading for the operator.</li>
<li>An audited catalog record.</li>
<li>A translated-scene fixture.</li>
<li>A completeness fixture.</li>
<li>Device results on GPUs from two vendors.</li>
</ul>
<h3 id="tier-and-limits">Tier and limits</h3>
<p>Every operator has a <code>tier</code>:</p>
<ul>
<li><code>'scale'</code>: the kernels are parallel over the data and sized by device limits. Limits that still
exist (for example a neighbor capacity of 64) are listed in <code>limits</code>.</li>
<li><code>'reference'</code>: a single-invocation, exhaustive or small-dense design with a hard maximum size. Use
these for small problems, oracles and teaching, not for million-row inputs. <code>limits</code> lists each
maximum as <code>{name, maximum, reason, source}</code>, where <code>source</code> is the file that enforces it, or
<code>limitation</code> describes a serial step that has no numeric maximum.</li>
<li><code>'unknown'</code>: the execution tier has not been audited. It does not imply a scale implementation.</li>
</ul>
<p>Of the 593 all-entry catalog records, including helpers, 68 are <code>scale</code>, 32 are <code>reference</code>,
and 493 are <code>unknown</code>. The historical spatial catalog contains 7 <code>scale</code>, 11 <code>reference</code>, and 243
<code>unknown</code> records. The default all-entry query omits helpers and returns 63 <code>scale</code>, 32
<code>reference</code>, and 491 <code>unknown</code> records across the tier filters.</p>
<p>A capability's <code>outputBound</code> describes the family. An operator's <code>cardinality</code> describes its own
output bound. Across all entries, 56 records are source-sized, 37 fixed-sized, 29 capacity-bounded,
10 mixed, and 461 unspecified. For example, <code>GPUClassBreaks</code> writes <code>maximumClassCount + 1</code>
break edges, one class count and, when requested, <code>maximumClassCount</code> frequency rows.</p>
<p>The operator coordinate field uses <code>['unspecified']</code> when it has no authored model. The 33 splat
operators are discoverable as local Cartesian.</p>
<p>For unaudited metadata, <code>status: 'unknown'</code> differs from a confirmed empty status list and
<code>readback: 'unknown'</code> differs from confirmed <code>'none'</code>. Queries can select <code>'unknown'</code> for <code>tier</code>,
<code>status</code> or <code>readback</code>; a query for a known status excludes unknown records. Audited exceptions
include K-shortest paths' convergence, iteration and candidate-overflow status and the snapshot
arena's <code>'explicit-adapter'</code> readback.</p>
<p>In the all-entry catalog, an audited empty <code>status</code> list means no one-row status view under a
catalog status name. It does not rule out per-row or packed code words, solver <code>code</code>, or counts
under other names such as <code>caseInvalidCount</code>. Unaudited metadata is <code>'unknown'</code>, including records
whose source has not been inspected; it must not be read as an audited absence. The
<a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-spatial-analysis/ontology/catalog-status-source.node.spec.ts">catalog status source check</a>
checks named exceptions as well as inspectable output types; it is not an audit of every shader write.</p>
<p>A status list is the union of kinds an operator publishes or forwards, including optional views,
nested table ports and recipe stages. It does not promise that every invocation or mode exposes
every kind. For example:</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPUAnalysisOperator,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  queryGPUAnalysisOperators</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/catalog'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Unaudited: the recording contract describes copies, but its catalog status is not audited.</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUAnalysisOperator</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  package: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma-contributors/analysis/computation-record'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  exportName: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'GPUSnapshotTap'</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">})?.status; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// 'unknown'</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Audited absence of catalog scalar kinds: this operator instead has a status code word.</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUAnalysisOperator</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  package: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  exportName: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'GPUAreaOfApplicability'</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">})?.status; </span><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// []</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Includes GPUCellAggregation, GPUCellRollup and GPUCellPyramid table overflow,</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// plus addBuildingTessellationRecipe's local recipe-level and reference per-overlay overflow.</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">queryGPUAnalysisOperators</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({status: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'overflow'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Includes GPUCellRollup and GPUCellPyramid: inherited source loss reaches these outputs.</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">queryGPUAnalysisOperators</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({status: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'candidateOverflow'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Selects unaudited records; a query for 'overflow' excludes them.</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">queryGPUAnalysisOperators</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({status: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'unknown'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span></code></pre>
<p>For <code>addBuildingTessellationRecipe</code>, local mode exposes the recipe-level flag
<code>result.status.overflow</code>, alongside <code>result.status.count</code>, <code>result.status.requiredCount</code>,
<code>result.status.candidateOverflow</code> and <code>result.status.invalidCount</code>. The default reference layout
returns one polygon-overlay output per building: <code>result.outputs[i].status.overflow</code> diagnoses that
overlay's final capacity, alongside <code>result.outputs[i].status.count</code>,
<code>result.outputs[i].status.candidateOverflow</code> and <code>result.outputs[i].status.requiredRingCount</code>.
The separate <code>result.outputs[i].boundary.status.requiredCount</code> is the selected boundary-edge
requirement, not an output feature or geometry ring requirement. A caller-owned overlay may omit
<code>requiredRingCount</code> and instead supply optional <code>result.outputs[i].status.ringCount</code> (stored rings),
<code>result.outputs[i].status.uncertainCount</code> (uncertain intersection pairs) and
<code>result.outputs[i].status.nodedSegmentRequiredCount</code> (unclamped noded-piece requirement).
Discovery includes those supplied views as well as the default views. These are per-overlay
polygon/ring and boundary-edge diagnostics, rather than a local recipe-level flag. The reference
recipe's own <code>result.status</code> contains packed <code>sampling</code> status and per-building <code>complete</code> flags.
Thus the mode distinction is the port path and scope, not the existence of all count or overflow
views. Check the selected result shape before reading a catalog-listed kind.</p>
<p>The qualified <code>gpu-spatial-analysis</code> identities <code>addBuildingTessellationReferenceRecipe</code> and
<code>addLocalBuildingTessellationRecipe</code> are also discoverable in the <code>building-and-street-analysis</code>
family. Both consume boundary lines, an enclosure polygon, building-ID attributes and parameters;
both produce polygon geometry, attributes and diagnostic summaries. The reference route returns
<strong>dissolved polygon rings</strong> in <code>result.outputs[i]</code> with the per-overlay status above. The local
route returns <strong>fixed-stride convex polygon pieces</strong> in <code>result.outputs.positions</code> and <code>result.outputs.cells</code>,
with packed per-building <code>result.outputs.buildingStatus</code> and the five recipe-level scalar views.
Read each <code>cells</code> record's first word for that piece's vertex count; its second word is the required
vertex count, followed by source-building and source-sample IDs. A piece can have more than three
vertices. Internal piece edges remain; this representation has no dissolved shell/hole hierarchy.
See the <a href="/luma-contributors/docs/api/gpu-spatial-analysis/urban-morphology#addbuildingtessellationrecipe--ur01">urban morphology contract</a>
for both named imports and output layouts.</p>
<p>The reference route accepts at most 64 buildings, 32 total enclosure vertices and 128 total
boundary samples per call. The local route accepts at most 1,000,000 buildings, 16,777,216 total
samples, 32 total enclosure vertices and 32 enclosure rings per call; per building it admits at
most 32 own samples and 256 candidates, per convex piece at most 128 vertices, and per indexed
query attempt at most 8,192 visited rows. Device storage limits may lower these bounds;
reference overlay capacities and local certification/overflow still apply.</p>
<p>Publisher and forwarding examples use different port scopes:</p>
<ul>
<li><code>GPUShapeGenerator</code> publishes optional <code>vertexCount</code> at <code>output.vertexCount</code>; it appears in
<code>queryGPUAnalysisOperators({status: 'vertexCount'})</code> even when a caller omits that view.</li>
<li><code>GPUCellAggregation</code> publishes table <code>output.status.count</code>, <code>overflow</code> and optional <code>requiredCount</code>.
<code>GPUCellRollup</code> publishes the same final-output fields and <code>candidateOverflow</code> for inherited
source loss. <code>GPUCellPyramid</code> publishes them under <code>output.levels[i].status</code>; coarser levels
carry inherited <code>candidateOverflow</code>. A scalar table count is distinct from the packed level-count array.</li>
<li><code>GPUSpatialWeightsTransform</code> and <code>GPUSpatialWeightsTranspose</code> preserve capacity flags under
<code>outputWeights.status</code>. <code>GPUChunkedSpatialWeightsTransform</code> also preserves chunk-local capacity
flags at <code>outputWeights.chunks[i].weights.status</code>. When an input supplies <code>complete</code>, these
operators publish the derived matrix-level certificate at <code>outputWeights.status.complete</code>.
Optional <code>output.status.inputIncomplete</code> reports a failed input certificate on the current
submission. Packed transpose excludes input <code>count</code> and <code>requiredCount</code> because out-of-range
columns can be dropped. Read <code>outputWeights.offsets[columnCount]</code> for the retained slot count.</li>
<li><code>GPUSegmentSnap</code> has per-line <code>output.status.candidateOverflow</code> diagnostics, so its audited
scalar status list remains <code>[]</code>; it is excluded from scalar <code>candidateOverflow</code> discovery.</li>
<li><code>GPUEmergingHotSpots</code> advertises optional <code>includedCount</code>: <code>output.includedCount</code> is the exact
included input population (finite bins in included cells), rather than emitted rows or per-cell
hot/cold slice counts. <code>GPUEmpiricalBayesRates</code> and <code>GPUMultivariateLocalGeary</code> also publish an optional
<code>output.includedCount</code> population.</li>
<li><code>addSpatialRegressionRecipe</code> exposes solver <code>stage.code</code> in <code>result.status.stages</code> for ordinary
least squares and spatial diagnostics. <code>stage.status.invalidCount</code> counts excluded rows in each
stage's input domain. Optional GWR stages instead expose per-observation <code>rowCodes</code>.</li>
</ul>
<p>Additional status scopes are independent even when their names match:</p>
<table>
<thead>
<tr>
<th>Producer and destination</th>
<th>Population or promise</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>addDrainageNetworkRecipe</code>, <code>result.status.stages</code> entry <code>stage: 'downstream-distance'</code></td>
<td><code>status.unresolvedCount</code> counts cells whose downstream distance remains unresolved.</td>
</tr>
<tr>
<td><code>addDrainageNetworkRecipe</code>, <code>result.status.stages</code> entry <code>stage: 'stream-network'</code></td>
<td><code>status.unresolvedCount</code> counts unresolved stream-network cells, separately from the distance population. Do not add the two counts or reinterpret them as successful fallbacks.</td>
</tr>
<tr>
<td><code>addBuildingAdjacencyRecipe</code></td>
<td><code>result.status.complete</code> certifies shared-path coverage for the result, including supplied run vertices and candidates. It is not a count or a generic compact-table flag.</td>
</tr>
<tr>
<td><code>GPUIslandAttachment</code></td>
<td>Optional <code>output.status.count</code> counts emitted CSR links. <code>candidateOverflow</code> carries input loss flags and is set when input <code>requiredCount</code> exceeds the terminal CSR offset, including when supplied alone. <code>uncertainCount</code> counts fallback islands on the grid route and is zero on scan routes. <code>outputWeights.status.complete</code> qualifies a supplied input certificate against that certificate and both loss flags. Optional <code>output.status.inputIncomplete</code> flags a zero input certificate.</td>
</tr>
<tr>
<td><code>GPUCellLevelSelection</code></td>
<td>Mandatory <code>count</code> and optional <code>requiredCount</code> count the selected level's occupied rows, not input cells or all pyramid levels.</td>
</tr>
<tr>
<td><code>GPUTrajectoryLocations</code></td>
<td>Optional <code>iterationCount</code> is the configured round budget (<code>maximumIterations</code>). Final <code>converged</code> and <code>iterationLimitReached</code> report stability after that budget; the counter is not an early-stop count.</td>
</tr>
</tbody>
</table>
<p><code>queryGPUAnalysisOperators({status: 'complete'})</code> includes building adjacency;
<code>{status: 'unresolvedCount'}</code> includes drainage; <code>{status: 'candidateOverflow'}</code> includes island
attachment; <code>{status: 'requiredCount'}</code> includes selected-level rows; <code>{status: 'iterationCount'}</code>
includes trajectory locations. These queries describe supported destinations, including optional
ones, rather than asserting that a caller supplied every destination. Trajectory locations has
no historical spatial descriptor; the historical spatial discovery API stays array-valued.</p>
<p>The historical <code>getGPUSpatialAnalysisOperator</code> and <code>queryGPUSpatialAnalysisOperators</code> keep their
array-only status type and known-kind filters for compatibility. An unaudited descriptor is projected to <code>[]</code> in that historical API, so its empty arrays
can mean omitted metadata. The all-entry API retains <code>'unknown'</code> for that descriptor and uses
<code>[]</code> only with affirmative audit evidence. Known-kind queries exclude unknown records in the
all-entry API; the historical query keeps its array-membership behavior.</p>
<p>A <code>candidateOverflow</code> always written as 0 is not listed. Other mode-specific kinds include
<code>GPUOffsetCurve</code> with <code>output.layout: 'compact'</code> and <code>addPatchProximityRecipe</code> with
<code>mode: 'boundary'</code>. <code>GPUOPTICS</code> publishes its kinds under <code>output.ports.status</code>.</p>
<p>Audited compact ports advertise <code>candidateOverflow</code> independently of final-capacity <code>overflow</code>.
For publishers that count retained candidates before compaction, <code>requiredCount</code> is a lower bound
after candidate loss. Check the publisher's contract: visibility CSR instead publishes <code>0xffffffff</code>
for an unknown requirement after candidate search exhaustion; never use it as an allocation size.
The <a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-spatial-analysis/urban-ecology/visibility-graph-csr.spec.ts">visibility CSR regression</a>,
“CSR failures suppress asymmetric graphs and misleading metrics”, distinguishes four required
directed slots from that unknown sentinel. Polygonize and make-valid publish <code>requiredRingCount</code>,
with no feature <code>requiredCount</code>. <code>GPUPolygonPrecisionReduction</code> also exposes delegated
<code>output.nodedSegments.status.requiredCount</code> and <code>output.directedEdges.status.requiredCount</code>:
these count noded edges and directed edges respectively, not output features or geometry rings.
Gather publishes clamped <code>status.count</code>, final-capacity <code>overflow</code>,
optional inherited <code>candidateOverflow</code> and optional <code>matchedCount</code>, with no <code>requiredCount</code>.
Nearest-join <code>neighborRows</code> and gather's <code>neighbors.rows</code> are original feature rows;
<code>neighborIds</code> may be caller identities.</p>
<p>Local Moran, local Geary, hot-spot analysis and global spatial statistics advertise the separate
input-weight <code>overflow</code> and <code>candidateOverflow</code> flags. Local statistics also publish <code>invalidCount</code>.
Point-in-polygon joins expose <code>candidateOverflow</code> separately; their top-level <code>status.overflow</code>
aggregates BVH, candidate and final-match capacity loss, while <code>matches.status.overflow</code> reports
only final-match capacity loss. Optional compact matches publish <code>matches.status.count</code> and
<code>matches.status.overflow</code>; their <code>requiredCount</code> view is optional even when <code>matches</code> is supplied.
When supplied, <code>matches.status.requiredCount</code> counts retained assignments before final compaction;
it is a lower bound on the full requirement after candidate loss.</p>
<p>Nearest-feature weights publish <code>outputWeights.status.overflow</code> and optional
<code>outputWeights.status.candidateOverflow</code>; they do not publish <code>requiredCount</code>. Local variability
retains the input weights' capacity flags in <code>status.stages</code> alongside per-stage <code>invalidCount</code>.
Cell-flow topology and surface preparation publish stage <code>invalidCount</code>, without an <code>overflow</code>
port. Discovery status lists describe these actual output or recipe-stage ports, including optional
ports, rather than inheriting the whole recipe family's status vocabulary.</p>
<p>SKATER, Ward, AZP and Max-p enforce a 32,768 estimated-command-node construction budget. This is
admission for the selected rows and budgets, rather than a universal row cap. SKATER compiles at
most <code>min(maximumRegionCount - 1, rows - 1)</code> cuts. Tile reprojection estimates
<code>3 + 2 * sources.length</code> nodes, admitting at most 16,382 source tiles under the same budget.</p>
<p>Raster limitations state the selected area and grid conditions: terrain derivatives require
orthogonal axes, and ground cell-size modes require axis alignment. Fractional zonal aggregation
supports uniform planar, ground and explicit cell-area units; explicit <code>cellAreas</code> require uniform
mode. Embedding pyramid sums/counts retain original support, including cancelling children;
direction validity is separate from support counts. Evidence may include <code>additionalTests</code>
beside its primary <code>tests</code> path for distinct supported modes.</p>
<p>For example <code>GPUNetworkFacilityOptimization</code> is <code>'reference'</code>: it enumerates 2^facilities subsets, or
facilities^demand assignments for the capacitated p-median, and rejects more than 2^20 candidates.
The tier describes the code as it is now. When a contributor is reworked to remove its limit, its entry
in <code>all-entry-points/operator-annotations.ts</code> changes with it.</p>
<p>Catalog assembly requires a qualified key whenever an annotation, kind record or question override
refers to an export name shared by multiple entry points. Internal contributor annotations are
maintained separately.</p>
<p><code>resolveGPUAnalysisOperatorKinds</code> checks the qualified kind supplement first when the input
supplies a <code>package</code>, then falls back to the bare export name. A nonempty catalog kind list
takes precedence for that side.</p>
<p>Limits for <code>GPUNetworkInhomogeneousK</code> apply
in every correction mode: at most 1,024 events, 256 radii, 65,536 nodes, 65,536 edges, 1,048,576
event pairs, and 16,777,216 event-by-node distance rows. Event pairs must also fit the caller's
<code>maximumPairCount</code> budget. Their reasons name the enforcing source constants.</p>
<p><code>GPUParameterBuffer</code> is listed because its ID is stable, but it is a helper, not an operation. It has
<code>role: 'helper'</code> and is left out of <code>queryGPUAnalysisOperators</code> unless <code>includeHelpers</code> is true.</p>
<h3 id="forms-task-search-and-output-plans">Forms, task search and output plans</h3>
<p>Qualified records expose <code>forms.cpu</code>, <code>forms.gpu</code> and <code>forms.arrays</code> where recorded. An array
form names its public <code>package</code>, <code>exportName</code>, <code>signature</code>, <code>supportedInputs</code> and <code>differences</code>.
Graph and array forms may also carry <code>contract.signature</code>, <code>contract.supportedInputs</code>,
<code>contract.defaults</code>, <code>contract.limits</code>, <code>contract.optionHandling</code> and <code>contract.source</code>.
For example, inspect the qualified <code>GPUPointToCell</code> record's <code>forms.cpu.contract</code> for the named
operation signature, and <code>forms.arrays</code> for <code>computePointToCellOnCPU</code>'s packed-array signature.
Source expressions are descriptive; <code>'unknown'</code> means undisclosed, including option handling,
and does not certify that no default, limit or validation requirement exists.</p>
<p>Every descriptor returned by <code>getGPUAnalysisOperatorCatalog</code> has a <code>cpuTwin</code> field. A registered
twin identifies the CPU graph class under <code>operation</code> and the standalone function under <code>compute</code>.
Both are qualified by <code>package</code> and <code>exportName</code>. The value <code>'none'</code> means there is no registered
CPU graph twin. Independently available array functions remain discoverable under <code>forms.arrays</code>.</p>
<p>Use <code>getGPUAnalysisOperatorForms({package, exportName})</code> to look up recorded forms, recipe stages
and invocation contracts for that export. Pass a nested CPU, GPU, array or variant identity back
into the lookup to follow it. For example, find the <code>tiled-builder</code> variant of <code>GPURasterRegionGraph</code>
and then look up <code>addRasterRegionGraphTiles</code> to read its <code>recipeStages</code>. The lookup returns
<code>undefined</code> for an unrecorded identity.</p>
<p>Read those differences before substituting it for a GPU form: omitted CPU budgets, precision,
tie rules and device limits can differ. <code>forms.variants</code> describes prepared or chunked alternatives;
<code>forms.recipeStages</code> qualifies the stages a recipe declares on the caller's graph and gives their
<code>appliesWhen</code> conditions. For example, <code>addExcessRiskRecipe</code> lists <code>GPUEmpiricalBayesRates</code>, and
<code>addRasterZonalDistributionRecipe</code> lists <code>GPUGroupStatistics</code> for supplied whole-cell zone
assignments. Preflight mirrors of caller-owned resources are temporary and outside the stage list.
Missing metadata leaves the relationship unspecified.</p>
<p>Import task search and operator lookup from the package root and output planning from the catalog.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {getGPUAnalysisOperator, searchGPUAnalysisTasks} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {describeOutputs} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/catalog'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> similarPixels</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> searchGPUAnalysisTasks</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'find similar pixels'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> changed</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> searchGPUAnalysisTasks</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'change point'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, {question: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'what-changed'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> ndvi</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> searchGPUAnalysisTasks</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'NDVI'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">);</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// NDVI has owner: 'upstream' and identity:</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// {package: '@luma.gl/graph/gpu-raster', exportName: 'GPURasterNDVI'}.</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">for</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> result</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> of</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> changed) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">  if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> (result.owner </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">===</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">) {</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">    const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> operator</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> getGPUAnalysisOperator</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(result.identity);</span></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">    // Inspect operator?.forms and operator?.routes before choosing an execution route.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  }</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> ols</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> describeOutputs</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  package: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  exportName: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'GPUOrdinaryLeastSquares'</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'default'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, {predictorCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, rowCount: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">100</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> lines</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> describeOutputs</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  package: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma-contributors/analysis/gpu-spatial-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  exportName: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'GPULineChunk'</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">}, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'chunk'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, {lineCapacity: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, vertexCapacity: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">20</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span></code></pre>
<p><code>searchGPUAnalysisTasks('find similar pixels')</code> finds embedding-pixel search;
<code>searchGPUAnalysisTasks('change point', {question: 'what-changed'})</code> distinguishes single-change
testing from segmentation. <code>searchGPUAnalysisTasks('NDVI')</code> returns an upstream-owned task with
<code>owner: 'upstream'</code>; it does not add an upstream producer to the analysis census. Task results
carry qualified <code>identity</code>, <code>questions</code> and ranking <code>score</code>. The question facet selects the
analysis question; it does not change the producer's calculation or defaults.</p>
<p>For <code>describeOutputs</code>, sizes, capacities and active lengths count format rows: one <code>float32x2</code>
row holds two float32 elements. A declaration describes available ports, including optional
ports; it does not request their allocation. Unknown layouts return
<code>{declaration: 'absent', outputs: []}</code>. An empty list in that result is not an audited claim that
the contributor has no outputs. A known layout rejects unknown modes or missing/invalid sizes.</p>
<table>
<thead>
<tr>
<th>Qualified producer</th>
<th>Mode and sizes</th>
<th>Allocation and readable result</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>@luma-contributors/analysis/gpu-spatial-analysis:GPUOrdinaryLeastSquares</code></td>
<td><code>'default'</code>, <code>{predictorCount: 2, rowCount: 100}</code></td>
<td>Coefficients, standard errors and t statistics recommend capacity 16, accept minimumCapacity 3, and expose activeLength 3 (intercept first). Summary length is 22; optional fitted/residual/prediction arrays have 100 rows. Inspect <code>output.status.code</code> before interpreting the fit.</td>
</tr>
<tr>
<td><code>@luma-contributors/analysis/gpu-spatial-analysis:GPULineChunk</code></td>
<td><code>'chunk'</code>, <code>{lineCapacity: 5, vertexCapacity: 20}</code></td>
<td>Six offset rows are reserved; read the offset prefix through <code>output.status.count + 1</code>. <code>output.status.overflow</code> diagnoses truncation. Substring mode uses <code>lineCount</code> instead of <code>lineCapacity</code>.</td>
</tr>
</tbody>
</table>
<p>OLS capacity 16 is a maximum reservation recommendation, not a minimum allocation. Data beyond
active prefixes is unspecified unless the domain contract promises clearing. Line counts refer to
emitted lines; the terminal readable line offset bounds the vertex prefix. Solver codes and
matrix-level loss flags are distinct from compact row counts and per-row validity.</p>
<p>OLS predictions are available for finite predictor rows including masked rows or missing responses;
training-only centers are retained. Invalid predictor rows and failed fits produce NaN predictions.
By contrast, <code>output.fitted</code> and <code>output.residuals</code> are NaN outside valid training rows and on a
failed fit. A masked row with finite predictors can therefore have a usable prediction while its
training-row outputs are missing. These row rules are separate from the model-wide solver code.</p>
<p>For lines, optional <code>output.sourceLineIndices</code> has the tail sentinel
<code>0xffffffff past output.status.count</code>. Other tails follow their declared rules.
<code>output.status.requiredVertexCount</code> counts vertices for retained pieces only. It is a complete
vertex requirement only when <code>requiredCount === count</code> (no line-piece loss); with dropped lines,
it is a lower bound and cannot size the complete vertex result by itself.</p>
<p>The printed line example omits <code>lineCount</code> and <code>positionCount</code>, so both feasibility constraints
report <code>checked: false</code>. They do not certify that the input will fit. Supplying
<code>{lineCapacity: 5, vertexCapacity: 20, lineCount: 2, positionCount: 8}</code> checks
<code>lineCount * (lineCapacity + 1)</code> = 12 and <code>2 * lineCapacity + positionCount</code> = 18 against
4,294,967,295; those two constraints then report <code>checked: true</code>. Device bindings, per-frame
piece counts and vertex output capacity still need their own checks.</p>
<p><code>routes</code> are descriptive constraints with a <code>name</code>, <code>kind</code>, <code>quantity</code>, <code>unit</code>, <code>scope</code>,
<code>appliesWhen</code>, source and accuracy implications. A <code>hard-limit</code> is an enforced ceiling;
<code>auto-crossover</code> describes route selection; <code>allocation</code> describes storage growth. For example,
the point-density route records binding bytes, while geographic-distribution metadata describes
its group-count crossover. A route without a <code>planner</code> has no executable feasibility decision:
its presence does not certify construction or replace the contributor's validation and device
binding checks. Consult the linked domain contract for route-specific limits and completeness.</p>
<h4 id="source-validated-route-constraints">Source-validated route constraints</h4>
<p>These rows state individual host-enforced conditions or route decisions. They are not complete
feasibility plans: passing one row does not certify all bindings, output capacity or runtime
completeness. Boundaries and units below are checked against the corresponding source and catalog
route records; GPU numerical qualification is separate.
Class-breaks, prepared/predicate joins, neighbor search, island attachment, weights traces,
rank Markov, geographic distribution, spatial interaction, cell pyramid, point density, kernel
density and expectation-based scan identify qualified public planners. Resolve each identity
in its named package and call <code>getExecutionPlan</code> with that producer's shape and device-limit
contract. The exact-storage rows identify
<code>@luma-contributors/analysis/dataframe-analysis:GPUClassBreaks</code>. The network-qualified <code>addVisibilityGraphRecipe.executionPlanner</code> member accepts CSR
props and the graph; it is separate from spatial visibility adjacency. Descriptive byte
expressions alone never certify whole-request feasibility, and Gaussian auto eligibility is
decided per frame.</p>
<table>
<thead>
<tr>
<th>Qualified producer</th>
<th>Condition and subject</th>
<th>Source-enforced boundary, unit and alternative</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>gpu-spatial-analysis:GPUSpatialInteraction</code></td>
<td><code>auto-dense-pair-crossover</code>, auto method with doubly constrained grid calibration; domain scope</td>
<td>Dense through 4,096 total flow pairs when origins and destinations are each at most 128; exceeding any selects sparse. Other dense requests reject above these limits. Sparse has separate convergence checks.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis:GPUGeographicDistribution</code></td>
<td><code>auto-chunked-crossover</code>, <code>reduction: 'auto'</code>; domain scope</td>
<td>Chunked through 64 groups, sorted above 64; at most 16,777,215 total input rows on either route. Reduction order changes float32 rounding.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis:GPUSpatialPredicateJoin</code></td>
<td><code>engine: 'auto'</code> for intersects/contains/within on non-point singlepart sides</td>
<td>Relate at average-left-vertices times average-right-vertices >= 1,024. Explicit relate output or non-legacy predicates force relate; dwithin has its distance route.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis:GPUNeighborSearch</code></td>
<td>Auto search, or k-nearest output</td>
<td>Auto chooses grid, including longitude/latitude; explicit BVH requires planar coordinates and no times. In k-nearest mode <code>k &#x3C;= 256</code> neighbors per output row; radius mode uses distance support instead.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis:GPUCellPyramid</code></td>
<td><code>input rows</code> on every route; domain scope</td>
<td>At most 2,147,483,648 total input rows. The <code>tile rows</code> route separately caps scratchTileSize at 1,073,741,824 rows per tile. Requested level-count scratch needs <code>resolutions.length * 64 * 4</code> bytes within both device buffer limits; bindings and command budgets remain separate.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis:GPUPointDensity</code></td>
<td><code>workgroup</code> weighted sums/means requested by statistic or output ports, sumAccumulation auto/workgroup; binding scope</td>
<td><code>gridSize[0] * gridSize[1] * 12 &#x3C;= min(134217728, device.maxStorageBufferBindingSize, device.maxBufferSize)</code> bytes: at most 11,184,810 whole-grid cells before tighter device limits. Input chunking does not lift this limit. Larger weighted grids require explicit atomic accumulation, whose float rounding is order dependent.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis:GPUKernelDensity</code></td>
<td>Every method's index grid</td>
<td><code>(indexGridSize[0] * indexGridSize[1] + 1) * 4</code> bytes must fit maxStorageBufferBindingSize. Binned is Gaussian-only and has additional padded convolution constraints.</td>
</tr>
<tr>
<td><code>dataframe-analysis:GPUClassBreaks</code></td>
<td>Natural breaks enabled, exact mode, <code>materialized</code> storage; domain scope</td>
<td>Qualified <code>GPUClassBreaks</code> planner: at most 1,024 total value rows. Recompute retains exact dynamic programming with less storage and more work.</td>
</tr>
<tr>
<td><code>dataframe-analysis:GPUClassBreaks</code></td>
<td>Natural breaks enabled, exact mode, <code>recompute</code> storage (or auto above 1,024); domain scope</td>
<td>Qualified <code>GPUClassBreaks</code> planner: at most 8,192 total value rows. Monotone and approximate alternatives can change boundaries.</td>
</tr>
<tr>
<td><code>dataframe-analysis:GPUClassBreaks</code></td>
<td>Natural breaks enabled, exact mode, <code>divide-and-conquer</code> storage</td>
<td>Qualified <code>GPUClassBreaks</code> planner admits up to 16,384 packed source rows. The class capacity is 128 when only natural breaks is compiled and 64 otherwise. Exhaustive split evaluation uses double-single scores and can choose different cuts from the float32 exact routes.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis:GPUExpectationBasedSpaceTimeScan</code></td>
<td>Auto nearest-zone search</td>
<td>Indexed when maximumNeighbors &#x3C; zone count and &#x3C;= 65; the producer independently limits maximumNeighbors to 64 and maximumWindowLength to 32. Full scan does not lift either bound.</td>
</tr>
<tr>
<td><code>gpu-terrain:GPUTerrainTiledFlow</code></td>
<td>Command budget of the route selected on the graph device</td>
<td>At most 32,768 commands total. For 6,452 one-cell tiles and one sweep, selected resident estimates 12,932 commands; separately named <code>worstCaseCommandNodeCount</code> is 32,772. Selected tiled admits 6,451 tiles (32,767 commands), rejects 6,452.</td>
</tr>
<tr>
<td><code>gpu-network:addVisibilityGraphRecipe</code></td>
<td>CSR automatic metrics batches</td>
<td>Auto searches smaller feasible whole batches under lane divisibility, allocation/binding bytes and at most 32,768 total recipe commands. Use the network recipe's <code>executionPlanner</code> adapter; sampled maximum depth is a lower bound.</td>
</tr>
<tr>
<td><code>raster-analysis:GPURasterFractionalCategoricalStatistics</code></td>
<td>Zone/category groups including missing category</td>
<td><code>zoneCount * (categoryCapacity + 1) &#x3C;= 4,294,967,294</code> for tiled, &#x3C;= 65,535 for exact; output binding and whole-recipe schedule checks are independent.</td>
</tr>
<tr>
<td><code>raster-analysis:GPURasterFractionalCategoricalStatistics</code></td>
<td>Tuple schedule</td>
<td>At most 32,768 estimated commands. Dense IDs admit up to 127 tiles (<code>8 + 256 * tiles</code>); a <code>zoneDictionary</code> admits up to 125 (<code>11 + 260 * tiles</code>). Device bindings apply on both routes.</td>
</tr>
</tbody>
</table>
<p>Producer packages are <code>@luma-contributors/analysis/&#x3C;entry></code>. These route records have source
paths, scopes and accuracy implications; only a validated family planner can certify its own
complete set of admission conditions.</p>
<p>The tiled route is available through <code>GPUClassBreaks</code> and <code>GPUClassBreaksOperation</code>. The Kepler
compute example calls <code>GPUClassBreaks</code> directly in an opt-in WebGPU module worker. The worker
fits choropleth thresholds to up to 16,384 packed finite Float32 values and accepts 1–128
requested classes. The resident palette supports 1–63 colors. The worker reports interior
thresholds from the double-single objective, which can yield different cuts under float64
scoring. See <a href="/luma-contributors/docs/api/gpu-dataframe-analysis#tiled-exact-jenks-in-the-kepler-compute-example">Tiled exact Jenks in the Kepler compute example</a>.</p>
<p>Local Moran's executed route reports <code>pValueConstruction</code>: the CPU reference counts absolute
exceedances once (<code>upper-tail-count</code>), whereas the GPU uses <code>doubled-minimum-tail</code>. With 19 draws
their attainable floors are 0.05 and 0.10 respectively, including CPU fallback. Point-column
<code>spacing.invalidCount</code> includes rejected coordinate pairs before distance sampling; <code>rowCount</code>
counts source rows, <code>pointCount</code> counts accepted locations and <code>sampleSize</code> counts the distance
sample.</p>
<h3 id="querying-it">Querying it</h3>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPUAnalysisCapabilityCatalog,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPUAnalysisOperator,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPUAnalysisOperatorCatalog,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  queryGPUAnalysisOperators</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/catalog'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Operators with a reference tier or a reference route.</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">queryGPUAnalysisOperators</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({tier: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'reference'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// Temporal operators of the raster entry point.</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">queryGPUAnalysisOperators</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  package: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  dimensionality: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'2d+time'</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// One operator, with its limits.</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUAnalysisOperator</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'GPUNetworkFlow'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">)?.limits;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6A737D;--shiki-dark:#6A737D">// A name shared by two entry points needs its import subpath.</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0">getGPUAnalysisOperator</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  package: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma-contributors/analysis/gpu-network'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  exportName: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'addVisibilityGraphRecipe'</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span></code></pre>
<p><code>queryGPUAnalysisOperators</code> also accepts the filters of <code>queryGPUSpatialAnalysisOperators</code>
(<code>primaryCapability</code>, <code>input</code>, <code>output</code>, <code>coordinateModel</code>, <code>semantics</code>, <code>evidence</code>, <code>search</code>),
plus <code>status</code>, <code>readback</code> and <code>tier</code>. Gaussian random fields are discoverable through both point
and surface inputs and outputs, reflecting their point-sampling and grid modes.</p>
<p>The <code>tier</code> filter matches the operator's tier or one of its registered route tiers.
<code>GPUSegregationChange</code> is returned by both <code>scale</code> and <code>reference</code> queries. Its <code>reference</code>
route is <code>person-allocation</code>, capped at 1,024 units and 1,024 people per period.</p>
<p><code>coordinateModel</code> matches the operator's <code>coordinateModels</code> record. <code>GPUPointBuffer</code> matches
<code>planar</code> and <code>spherical</code>, corresponding to native planar and great-circle longitude/latitude
contexts. The <code>geospatial-transformation</code> capability lists the models available across its
operators, including <code>ellipsoidal</code> for datum grid transformations.</p>
<p><code>GPUDatumGridTransform</code> also accepts an <a href="/luma-contributors/docs/api/geospatial#epoch-aware-datum-grid-transforms">epoch parameter and a bounded tile working set</a>
for caller-decoded corrections.</p>
<p><code>GPU_SPATIAL_ANALYSIS_OPERATORS</code>, <code>GPU_SPATIAL_ANALYSIS_CAPABILITIES</code> and the functions that read them
still describe <code>gpu-spatial-analysis</code> (and <code>GPUTerrainPeakProminence</code>) only. They remain historical
entry-point APIs; the website inventory generator uses <code>getGPUAnalysisOperatorCatalog()</code> and
<code>getGPUAnalysisCapabilityCatalog()</code> for all entries. Operators of the other entry points come from
<code>getGPUAnalysisOperatorCatalog()</code>. The original operators also carry <code>tier</code>,
<code>limits</code> and <code>role</code> now.</p>
<p>Operators added to the catalog after the first families do not repeat the family scale figures
(<code>representativeSourceRows</code>, <code>transientMemory</code>, <code>dispatch</code>); their <code>evidence</code> records tests and
documentation, with <code>status: 'partial'</code> and <code>contract: 'unaudited'</code> until a contract is assigned.</p>
<h3 id="discover-operations-by-input-and-output-data-type">Discover operations by input and output data type</h3>
<p>On Explore, open <strong>Compare inputs and outputs</strong> to browse the thirteen catalog data types.
Rows are inputs and columns are outputs. Open a populated cell to see its operations.</p>
<p>The website catalog's <code>buildCatalogConversionMatrix(entries)</code> takes lightweight summaries with
<code>authoredDataTypes</code> and matches them to analysis descriptors by entry point and export name.
An optional second argument supplies a different descriptor list. The pure query
<code>getCatalogConversions(matrix, from, to)</code> returns the witnesses for one ordered cell, including
their catalog IDs, qualified exports and matched port kinds. The <code>raster</code> → <code>polygons</code> cell
includes <code>GPURasterMaskPolygons</code>. The reverse cell includes <code>GPUPolygonRasterization</code>.</p>
<p>Each witness needs matching evidence on both port sides. Audited operators pair ports within
one supported route. An affine transform preserves the input geometry type. Compressed-raster
bilinear sampling consumes points and returns sample values, while its focal route publishes
a raster. The matrix also includes explicit pair relations and independently requestable table
products. <code>GPUGeoParquetTable</code> supplies a table → table witness for requested scalar columns,
which have their own validity and completeness alongside the selected geometry family.
Incidental settings, scratch views and companion fields supply no independent route.</p>
<p>Coverage depends on the granularity of the published port kinds and the available route evidence.
The matrix omits entries classified as helpers, including I/O adapters such as
<code>uploadGeoArrowGeometryPort</code>, and recognized metadata helpers without operator records.
Other tabular products alongside geometry may require a route audit. Read <code>matrix.issues</code> for
unresolved pairs, missing or ambiguous descriptors and facets that could not be matched. A blank
cell marks a gap in catalog evidence for manual review. An operation can require companion inputs.
Check buffer compatibility, conversion fidelity and chain execution against the operation contracts.</p>
<h3 id="find-a-tensor-model-contract">Find a tensor-model contract</h3>
<p>Call <code>getGPUAnalysisModelCapabilityCatalog()</code> to list the native model contracts. Call
<code>getGPUAnalysisModelCapability(identity)</code> to resolve one frozen <code>GPUAnalysisModelCapability</code>
record. Prefer a qualified <code>{package, exportName}</code> identity in stored plans. Bare names follow
the operator catalog's ambiguity rules and throw when ambiguous. Unknown identities and
operators without a model record return <code>undefined</code>.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPUAnalysisModelCapability,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  getGPUAnalysisOperator</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/catalog'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> identity</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  package: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'@luma-contributors/analysis/raster-analysis'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  exportName: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'GPURasterPrithviEncoder'</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">as</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> model</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> getGPUAnalysisModelCapability</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(identity);</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> operator</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> getGPUAnalysisOperator</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(identity);</span></span></code></pre>
<p>Read <code>coordinateFrame</code>, ordered <code>bands</code>, native <code>input</code> and <code>output</code> ports, and the <code>weights</code>
binding and layout before connecting views. Supply the packed weights, shards or checkpoint
data required by the selected model route. <code>shapeLimits</code> lists inclusive bounds on individual
quantities. Apply <code>shapeRequirements</code> for joint limits and read <code>memory</code> for scratch, caller
budgets and device preflights. For example, RAFT Small limits the input to 65,536 pixels even
though either axis can reach 512. <code>defaultWeightShardBytes</code> describes a packing default.</p>
<p>Combine the base ports with the selected <code>routes</code> entry and supply every required destination.
Both dense backward routes require parameter and input gradients. Supervised loss also requires
<code>backward.meanLoss</code>. Neural-field fit and decode share <code>status.complete</code> and
<code>status.approximation</code>. Fit adds iteration and invalidity scalars. The embedding head declares
classification fit, regression fit and both inference routes separately. BootsTAPIR requires the
three-word tracking status. Embedding change classification requires completeness and
approximation destinations.</p>
<p>For compact output, <code>livePrefix</code> names each result group's count port. Read rows in <code>[0, count)</code>
and retain the accompanying status fields. RF-DETR admits 1–300 output rows and
requires count, required count, overflow, completeness and invalid count. Pack its per-frame
parameters with <code>getGPUImageObjectDetectionParameterValues</code> in the order <code>[threshold, a, b, c, d, e, f]</code>.
XFeat uses separate counts for each image and for the matches, and requires the affine
destinations. Its native invalid count and match completeness are optional.</p>
<p>For SAM 2 handoffs, match <code>featureSemantic</code> alongside format and dimensions. The default
image encoder mode adds <code>no_mem_embed</code> for image decode. Video prompt and propagation use the
raw features from <code>embeddingMode: 'video'</code>. The prompt stage adds the learned vector itself.
Pass both skip maps and the encoder certificate with the embedding. SAM 2 video uses a fixed
1024 × 1024 model canvas, source axes of 1–4,096 pixels, up to 64 prompt points and an imported
bank of 1–7 frames for one object. MobileSAM quantizes calibrated 0–255 RGB before resize.
EfficientTAM resizes calibrated 0–1 RGB in float32 and takes its binary mask alone on the square
model canvas.</p>
<p>For DA3, the caller's frame applies to conditioning cameras. Both image-only and conditioned
routes predict depth and cameras in the model's relative frame and scale. Align those predictions
before metric use. DA3 accepts 1–8 views with common axes of 14–518 pixels in multiples of 14.
Conditioning uses one 3 × 3 intrinsics matrix and one 3 × 4 extrinsics matrix per view, additional
camera-encoder shards, and optional nine-word pose rows for enabled views. See the
<a href="/luma-contributors/docs/api/gpu-raster/multiview-depth#gpuimagemultiviewdepth">multiview depth contract</a>.</p>
<p>For Galileo, follow each group's <code>bandAxes</code> for values and validity. Space-time cells carry
consecutive acquisitions. For partitioned cloud masking, read probabilities, labels and validity
after final publication. A nonfinal partition exposes running logits at cells with positive
weight sum and the tiling status. The minimum budget includes one tile slot plus 16 correction
bytes per output-window cell. The neural tile codec declares distinct encode and decode ports.
Encode publishes reconstruction, error report and status views. Each decode halo window is
limited to 262,144 output cells, subject to the separate total-resolution cap of 1,048,576 cells.</p>
<p>For batch-one raster composition, supply a <code>GPUModelCapability</code> profile for the exact
configured model. Use <code>validateGPUModelCapability</code> to check the profile, padded tile and memory
estimate. For example, two interleaved channels from <code>GPUModelTensorInput</code> can feed a
two-input <code>GPUDenseNetwork</code> with one batch row per pixel. Restore the predictions through
<code>GPUModelTensorOutput</code> using the preparation geometry, input validity and prediction certificate.
Native video, prompt, camera and compact-result ports require model-specific wiring. See
<a href="/luma-contributors/docs/api/gpu-raster/model-tensor#model-capability-and-allocation">raster model tensor I/O</a>.</p>
<h2 id="public-class-reference-targets">Public class reference targets</h2>
<p>Use the entry suffix and export name together. An entry suffix below means
<code>@luma-contributors/analysis/&#x3C;entry></code>. The package root provides operator lookup. These links supplement the
existing class headings, including producers documented in family sections. They are documentation
navigation targets, separate from the catalog's repository-relative <code>evidence.documentation</code>
file paths, which remain suitable for file-existence checks. Same-name exports stay qualified;
the two visibility recipes retain distinct spatial and network contracts:</p>
<table>
<thead>
<tr>
<th>Entry</th>
<th>Exports</th>
<th>Reference</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addVisibilityGraphRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/urban-morphology#addisovistsrecipe-and-addvisibilitygraphrecipe--ur05">Spatial adjacency</a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>addVisibilityGraphRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/visibility-graph#addvisibilitygraphrecipe">Network metrics</a></td>
</tr>
</tbody>
</table>
<h3 id="canonical-prose-contracts">Canonical prose contracts</h3>
<p>Recording anchors remain available. These qualified links resolve directly to contract prose,
including grouped contracts, rather than a recording marker or generated Parameters heading.</p>
<table>
<thead>
<tr>
<th>Entry</th>
<th>Exports</th>
<th>Reference</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>gpu-network</code></td>
<td><code>GPUNetworkInhomogeneousK</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/point-process#inhomogeneous-network-k">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>GPUGraphCoarsening</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/operators#gpugraphcoarsening">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>geospatial-analysis</code></td>
<td><code>GPUGeoParquetTable</code></td>
<td><a href="/luma-contributors/docs/api/geospatial#gpugeoparquettable">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUTileFeatureMerge</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gputilefeaturemerge">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>geospatial-analysis</code></td>
<td><code>prepareGeoArrowGeometryPort</code>, <code>uploadGeoArrowGeometryPort</code>, <code>materializeGeoArrowGeometryPort</code>, <code>materializeGPUGeoArrowGeometryPort</code></td>
<td><a href="/luma-contributors/docs/api/geospatial#geoarrow-geometry-ports">GeoArrow geometry ports</a></td>
</tr>
<tr>
<td><code>geospatial-analysis</code></td>
<td><code>PartitionedTableScan</code></td>
<td><a href="/luma-contributors/docs/api/geospatial#partitionedtablescan">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>geospatial-analysis</code></td>
<td><code>MeshArrowIngress</code></td>
<td><a href="/luma-contributors/docs/api/geospatial#mesharrowingress">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>geospatial-analysis</code></td>
<td><code>exportGPUIndexedMeshToOBJ</code></td>
<td><a href="/luma-contributors/docs/api/geospatial#exportgpuindexedmeshtoobj">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterFocalPairs</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/focal-pairs#focal-cross-band-statistics">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterConservativeRemapping</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/remote-sensing#conservative-remapping-rs03">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterCurvilinearConservativeRemapping</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/remote-sensing#gpurastercurvilinearconservativeremapping">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterWindow</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/remote-sensing#gpurasterwindow">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterBandCalibration</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/remote-sensing#gpurasterbandcalibration">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterMosaic</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/remote-sensing#gpurastermosaic">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterTopographicCorrection</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/remote-sensing#gpurastertopographiccorrection">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterExportTiles</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/remote-sensing#gpurasterexporttiles">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterOrthorectification</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/remote-sensing#gpurasterorthorectification">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>RPC00BTransform</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/remote-sensing#rpc00btransform">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>CPURPCGeographicToPixelOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/remote-sensing#cpurpcgeographictopixeloperation">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>CPURPCPixelToGeographicOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/remote-sensing#cpurpcpixeltogeographicoperation">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>addRasterStackAlignmentRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/remote-sensing#addrasterstackalignmentrecipe">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterTexture</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/remote-sensing#glcm-texture-rs04">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterStructureTensor</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/remote-sensing#gpurasterstructuretensor">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterBackscatter</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/remote-sensing#gpurasterbackscatter">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterLeeSpeckleFilter</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/remote-sensing#gpurasterleespecklefilter">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPUTesseraRadarPack</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/remote-sensing#gputesseraradarpack">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPUGalileoRadarNormalize</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/remote-sensing#gpugalileoradarnormalize">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterTemporal</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/remote-sensing#temporal-stacks-rs06">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterOpticalFlow</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/optical-flow#gpurasteropticalflow">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterMaskWarp</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/optical-flow#gpurastermaskwarp">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterSceneFlow</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/optical-flow#gpurastersceneflow">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPUVideoPointTracking</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/video-point-tracking#gpuvideopointtracking">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterMonocularDepth</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/monocular-depth#gpurastermonoculardepth">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPUImageMultiviewDepth</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/multiview-depth#gpuimagemultiviewdepth">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPUTwoViewTriangulation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/multiview-depth#gputwoviewtriangulation">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPUImagePlaneSweepDepth</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/plane-sweep-depth#gpuimageplanesweepdepth">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPUImageSegmentAnything</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/segment-anything#gpuimagesegmentanything">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPUImageSegmentAnything2</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/segment-anything-2#gpuimagesegmentanything2">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPUVideoSegmentAnything2</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/segment-anything-2#gpuvideosegmentanything2">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPUVideoSegmentAnything</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/segment-anything#gpuvideosegmentanything">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>addPromptExtractionImageRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/segment-anything#addpromptextractionimagerecipe">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>addPromptExtractionRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/segment-anything#addpromptextractionrecipe">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPUImageFeatureMatch</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/image-feature-match#gpuimagefeaturematch">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPUImageFeatureMatchLightGlue</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/image-feature-match#gpuimagefeaturematchlightglue">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPUDepthOdometry</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/depth-odometry#gpudepthodometry">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPUKeyframeSelection</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/image-feature-match#gpukeyframeselection">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPUImageGeometryEstimate</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/image-geometry#gpuimagegeometryestimate">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPUImageHeightSurface</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/image-geometry#gpuimageheightsurface">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterSpatialSuperResolution</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/image-geometry#gpurasterspatialsuperresolution">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPUImageDenseFeatures</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/image-dense-features#gpuimagedensefeatures">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPUImageObjectDetection</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/image-dense-features#gpuimageobjectdetection">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPUDFineObjectDetectionHead</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/image-dense-features#gpudfineobjectdetectionhead">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPUModelTensorInput</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/model-tensor#gpumodeltensorinput">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPUModelTensorOutput</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/model-tensor#gpumodeltensoroutput">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPUModelMaskDecoder</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/model-tensor#gpumodelmaskdecoder">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPUTiledInference</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/raster-embeddings#gputiledinference">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterCloudMask</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/remote-sensing#gpurastercloudmask">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterPredictionConfidence</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpurasterpredictionconfidence">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterGaussianExceedance</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpurastergaussianexceedance">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterChangeSignificance</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpurasterchangesignificance">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPUImageSkyline</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/image-skyline#gpuimageskyline">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPUImageSkySegmentation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/sky-segmentation#gpuimageskysegmentation">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterGuidedFilter</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/sky-segmentation#gpurasterguidedfilter">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPUImageHazeFit</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/image-haze-fit#gpuimagehazefit">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterRegistration</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/remote-sensing#translation-registration-rs07">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterGCPWarp</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/expansion#gpurastergcpwarp">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterDenseDisplacement</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/remote-sensing#gpurasterdensedisplacement">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterSimilarityRegistration</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/remote-sensing#gpurastersimilarityregistration">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterInterferometricCoherence</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/remote-sensing#gpurasterinterferometriccoherence">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterSpectralUnmixing</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/remote-sensing#spectral-unmixing-rs10">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterSpectralClassification</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/remote-sensing#gpurasterspectralclassification">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterEndmemberDiscovery</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/remote-sensing#gpurasterendmemberdiscovery">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterSpectralISRA</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/remote-sensing#gpurasterspectralisra">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterSpectralNMF</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/remote-sensing#gpurasterspectralnmf">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterPansharpen</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/remote-sensing#gpurasterpansharpen">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterDarkObjectCorrection</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/remote-sensing#gpurasterdarkobjectcorrection">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterSeasonalBreak</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/remote-sensing#seasonal-decomposition-breaks-and-monitoring-rs11">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterBFASTBreakpoints</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/raster-change-monitoring#gpurasterbfastbreakpoints">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterNDWI</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/spectral-indices#formula-and-band-contracts">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterNBR</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/spectral-indices#formula-and-band-contracts">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterEVI</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/spectral-indices#formula-and-band-contracts">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterSAVI</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/spectral-indices#formula-and-band-contracts">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterQualityMask</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/spectral-indices#gpurasterqualitymask">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUInstrumentalVariablesCovariance</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/coverage-statistics#iv-covariance-and-robust-spatial-2sls">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPURestrictedRegimeRegression</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/coverage-statistics#regimes-panels-and-sur">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUProbitRegression</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/coverage-statistics#probit-and-local-collinearity">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPULocalCollinearity</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/coverage-statistics#probit-and-local-collinearity">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUFuzzyContiguity</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/coverage-statistics#weights-and-spatial-evaluation">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUIslandAttachment</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/coverage-statistics#weights-and-spatial-evaluation">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialCrossValidation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/coverage-statistics#weights-and-spatial-evaluation">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialCrossValidatedOLS</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/coverage-statistics#weights-and-spatial-evaluation">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialSyntheticControl</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/coverage-statistics#gpuspatialsyntheticcontrol">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialInterferenceSensitivity</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/coverage-statistics#gpuspatialinterferencesensitivity">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUS2PolygonCovering</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/global-coordinates#adaptive-polygon-covers">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSphericalPolygonContains</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/global-coordinates#general-spherical-topology">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSphericalPolygonOverlay</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/global-coordinates#general-spherical-topology">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSphericalArcOverlay</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/global-coordinates#general-spherical-topology">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUInhomogeneousPointPattern</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/point-process#intensity-and-polygon-corrections">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUPointPatternEnvelope</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/point-process#simulation-curves-and-global-tests">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUPoissonDiskSample</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/point-process#gpupoissondisksample">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUPoissonDiskSampleElimination</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/point-process#gpupoissondisksampleelimination">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialBalancedSample</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/point-process#spatial-probability-sampling">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialSampleLocalVariance</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/point-process#gpuspatialsamplelocalvariance">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUContinuousSurveyResponse</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/point-process#gpucontinuoussurveyresponse">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUOPTICS</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/point-process#optics-ordering">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>gpu-terrain</code></td>
<td><code>GPUTerrainFlowFractions</code></td>
<td><a href="/luma-contributors/docs/api/gpu-terrain/terrain-processing#branching-consumers">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>gpu-terrain</code></td>
<td><code>GPUTerrainPourPointSnap</code></td>
<td><a href="/luma-contributors/docs/api/gpu-terrain/operators#gputerrainpourpointsnap">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>gpu-terrain</code></td>
<td><code>GPUTerrainDepressionHierarchy</code></td>
<td><a href="/luma-contributors/docs/api/gpu-terrain/terrain-processing#depression-hierarchy-and-stage-curves">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>gpu-terrain</code></td>
<td><code>GPUTerrainCatchmentSummary</code></td>
<td><a href="/luma-contributors/docs/api/gpu-terrain/terrain-processing#basin-summaries-and-profiles">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>gpu-terrain</code></td>
<td><code>GPUTerrainDEMCoregistration</code></td>
<td><a href="/luma-contributors/docs/api/gpu-terrain/terrain-processing#dem-comparison">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>gpu-terrain</code></td>
<td><code>GPUTerrainDEMDifference</code></td>
<td><a href="/luma-contributors/docs/api/gpu-terrain/terrain-processing#gputerraindemdifference">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPULocalGeary</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpulocalgeary">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialPearson</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpuspatialpearson-and-gpugammastatistic">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUGammaStatistic</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpuspatialpearson-and-gpugammastatistic">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUNearestFeatureWeights</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-joins#gpunearestfeatureweights">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterFillHoles</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/expansion#operations-and-contracts">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPUPolygonAttributeBurn</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpupolygonattributeburn">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterZonalDistribution</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpurasterzonaldistribution">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterWindowReduction</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpurasterwindowreduction">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>RasterWindowExecution</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#rasterwindowexecution">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterFractionalZonalDistribution</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/fractional-zonal-distribution#gpurasterfractionalzonaldistribution">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialWeightsAlgebra</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-weights#gpuspatialweightsalgebra">Inputs, outputs and limits</a></td>
</tr>
</tbody>
</table>
<p>| <code>gpu-terrain</code> | <code>GPUTerrainBreach</code> | <a href="/luma-contributors/docs/api/gpu-terrain/terrain-processing#breaching-and-explicit-burning">Inputs, outputs and limits</a> |
| <code>gpu-terrain</code> | <code>GPUTerrainBranchingFlow</code> | <a href="/luma-contributors/docs/api/gpu-terrain/terrain-processing#branching-consumers">Inputs, outputs and limits</a> |
| <code>gpu-terrain</code> | <code>GPUTerrainTiledFlow</code> | <a href="/luma-contributors/docs/api/gpu-terrain/terrain-processing#cross-tile-d8-and-branching-accumulation-and-reach-ids">Inputs, outputs and limits</a> |
| <code>gpu-terrain</code> | <code>TerrainPagedDepressionFill</code> | <a href="/luma-contributors/docs/api/gpu-terrain/terrain-processing#terrainpageddepressionfill">Inputs, outputs and limits</a> |
| <code>gpu-terrain</code> | <code>TerrainPagedD8Accumulation</code> | <a href="/luma-contributors/docs/api/gpu-terrain/terrain-processing#terrainpagedd8accumulation">Inputs, outputs and limits</a> |
| <code>gpu-terrain</code> | <code>TerrainPagedBranchingFlow</code> | <a href="/luma-contributors/docs/api/gpu-terrain/terrain-processing#terrainpagedbranchingflow">Inputs, outputs and limits</a> |
| <code>gpu-terrain</code> | <code>GPUForcingSchedule</code> | <a href="/luma-contributors/docs/api/gpu-terrain/terrain-processing#gpuforcingschedule">Inputs, outputs and limits</a> |
| <code>gpu-terrain</code> | <code>addTerrainStaticInundationRecipe</code> | <a href="/luma-contributors/docs/api/gpu-terrain/terrain-processing#addterrainstaticinundationrecipe">Inputs, outputs and limits</a> |
| <code>gpu-terrain</code> | <code>GPUTerrainSurfaceRunoff</code> | <a href="/luma-contributors/docs/api/gpu-terrain/terrain-processing#gputerrainsurfacerunoff">Inputs, outputs and limits</a> |
| <code>gpu-terrain</code> | <code>createGPUTerrainRunoffCMAESModel</code> | <a href="/luma-contributors/docs/api/gpu-terrain/terrain-processing#creategputerrainrunoffcmaesmodel">Inputs, outputs and limits</a> |
| <code>gpu-terrain</code> | <code>GPUTerrainRunoffMultilevelMonteCarlo</code> | <a href="/luma-contributors/docs/api/gpu-terrain/terrain-processing#gputerrainrunoffmultilevelmontecarlo">Inputs, outputs and limits</a> |
| <code>gpu-terrain</code> | <code>GPUTerrainRunoffEnsemble</code> | <a href="/luma-contributors/docs/api/gpu-terrain/terrain-processing#gputerrainrunoffensemble">Inputs, outputs and limits</a> |
| <code>gpu-terrain</code> | <code>GPUTerrainShallowWaterRunoff</code> | <a href="/luma-contributors/docs/api/gpu-terrain/terrain-processing#gputerrainshallowwaterrunoff">Inputs, outputs and limits</a> |
| <code>gpu-terrain</code> | <code>GPURasterTracerTransport</code> | <a href="/luma-contributors/docs/api/gpu-terrain/terrain-processing#gpurastertracertransport">Inputs, outputs and limits</a> |
| <code>gpu-terrain</code> | <code>GPURasterInundationRecord</code> | <a href="/luma-contributors/docs/api/gpu-terrain/terrain-processing#gpurasterinundationrecord">Inputs, outputs and limits</a> |
| <code>gpu-terrain</code> | <code>GPURasterInfiltration</code> | <a href="/luma-contributors/docs/api/gpu-terrain/operators#gpurasterinfiltration">Inputs, outputs and limits</a> |
| <code>gpu-terrain</code> | <code>GPUTerrainHydraulicErosion</code> | <a href="/luma-contributors/docs/api/gpu-terrain/terrain-processing#gputerrainhydraulicerosion">Inputs, outputs and limits</a> |
| <code>gpu-terrain</code> | <code>GPUTerrainSedimentTransport</code> | <a href="/luma-contributors/docs/api/gpu-terrain/terrain-processing#gputerrainsedimenttransport">Inputs, outputs and limits</a> |
| <code>gpu-terrain</code> | <code>GPUTerrainStreamPowerErosion</code> | <a href="/luma-contributors/docs/api/gpu-terrain/terrain-processing#gputerrainstreampowererosion">Inputs, outputs and limits</a> |
| <code>gpu-terrain</code> | <code>GPUTerrainRockfallEnsemble</code> | <a href="/luma-contributors/docs/api/gpu-terrain/terrain-processing#gputerrainrockfallensemble">Inputs, outputs and limits</a> |
| <code>gpu-terrain</code> | <code>GPUTerrainSlopeStability</code> | <a href="/luma-contributors/docs/api/gpu-terrain/terrain-processing#gputerrainslopestability">Inputs, outputs and limits</a> |
| <code>gpu-terrain</code> | <code>GPUVegetationStandModel</code> | <a href="/luma-contributors/docs/api/gpu-terrain/terrain-processing#gpuvegetationstandmodel">Inputs, outputs and limits</a> |
| <code>gpu-terrain</code> | <code>GPUTerrainTraversabilityCost</code> | <a href="/luma-contributors/docs/api/gpu-terrain/operators#gputerraintraversabilitycost">Inputs, outputs and limits</a> |
| <code>gpu-terrain</code> | <code>GPUTerrainAdaptiveMesh</code> | <a href="/luma-contributors/docs/api/gpu-terrain/terrain-processing#gputerrainadaptivemesh">Inputs, outputs and limits</a> |
| <code>gpu-terrain</code> | <code>GPUTerrainCameraRangeImage</code> | <a href="/luma-contributors/docs/api/gpu-terrain/operators#gputerraincamerarangeimage">Inputs, outputs and limits</a> |
| <code>gpu-terrain</code> | <code>GPUPhotoTerrainDrape</code> | <a href="/luma-contributors/docs/api/gpu-terrain/operators#gpuphototerraindrape">Inputs, outputs and limits</a> |
| <code>gpu-terrain</code> | <code>GPUSkylineCameraPose</code> | <a href="/luma-contributors/docs/api/gpu-terrain/operators#gpuskylinecamerapose">Inputs, outputs and limits</a> |
| <code>gpu-terrain</code> | <code>GPUTerrainNoisePropagation</code> | <a href="/luma-contributors/docs/api/gpu-terrain/operators#gputerrainnoisepropagation">Inputs, outputs and limits</a> |
| <code>gpu-terrain</code> | <code>GPUTerrainRadioCoverage</code> | <a href="/luma-contributors/docs/api/gpu-terrain/operators#gputerrainradiocoverage">Inputs, outputs and limits</a> |
| <code>gpu-terrain</code> | <code>GPUSkyVisibilityDilution</code> | <a href="/luma-contributors/docs/api/gpu-terrain/operators#gpuskyvisibilitydilution">Inputs, outputs and limits</a> |
| <code>gpu-terrain</code> | <code>GPUIncrementalTerrainCastShadow</code> | <a href="/luma-contributors/docs/api/gpu-terrain/operators#gpuincrementalterraincastshadow">Inputs, outputs and limits</a> |
| <code>gpu-terrain</code> | <code>GPUViewshedCoveragePlacement</code> | <a href="/luma-contributors/docs/api/gpu-terrain/operators#gpuviewshedcoverageplacement">Inputs, outputs and limits</a> |
| <code>gpu-terrain</code> | <code>addViewshedCoverageMasksRecipe</code> | <a href="/luma-contributors/docs/api/gpu-terrain/operators#addviewshedcoveragemasksrecipe">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPUSplineTrajectoryFit</code> | <a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpusplinetrajectoryfit">Inputs, outputs and limits</a> |
| <code>gpu-terrain</code> | <code>GPUVirtualDepthCamera</code> | <a href="/luma-contributors/docs/api/gpu-terrain/operators#gpuvirtualdepthcamera">Inputs, outputs and limits</a> |
| <code>gpu-terrain</code> | <code>GPUMeanRadiantTemperature</code> | <a href="/luma-contributors/docs/api/gpu-terrain/operators#gpumeanradianttemperature">Inputs, outputs and limits</a> |
| <code>gpu-terrain</code> | <code>addMeanRadiantTemperatureRecipe</code> | <a href="/luma-contributors/docs/api/gpu-terrain/operators#addmeanradianttemperaturerecipe">Inputs, outputs and limits</a> |
| <code>gpu-terrain</code> | <code>addRoofStatisticsRecipe</code> | <a href="/luma-contributors/docs/api/gpu-terrain/operators#addroofstatisticsrecipe">Inputs, outputs and limits</a> |
| <code>gpu-terrain</code> | <code>addUrbanSunJourneyRecipe</code> | <a href="/luma-contributors/docs/api/gpu-terrain/operators#addurbansunjourneyrecipe">Contract</a> |
| <code>gpu-terrain</code> | <code>addUrbanSurfaceRecipe</code> | <a href="/luma-contributors/docs/api/gpu-terrain/operators#addurbansurfacerecipe">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPUCrowdSimulation</code> | <a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpucrowdsimulation">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPUMPPIController</code> | <a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpumppicontroller">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPURasterFireSpread</code> | <a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpurasterfirespread">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPURasterFireSpreadEnsemble</code> | <a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpurasterfirespreadensemble">Parallel Worlds inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPURasterFireFuel</code> | <a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpurasterfirefuel">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPUWeightedVoronoiField</code> | <a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpuweightedvoronoifield">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPURasterTerrainWind</code> | <a href="/luma-contributors/docs/api/gpu-raster/terrain-wind#gpurasterterrainwind">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPUViewFactorHits</code>, <code>GPURadiositySolve</code> | <a href="/luma-contributors/docs/api/gpu-raster/view-factor-radiosity">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPUReactionDiffusion</code> | <a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpureactiondiffusion">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPURasterCellularAutomaton</code> | <a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpurastercellularautomaton">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPUWaveFunctionCollapse</code> | <a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpuwavefunctioncollapse">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPUWaveFunctionCollapsePropagation</code> | <a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpuwavefunctioncollapsepropagation">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPUNeuralCellularAutomaton</code> | <a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpuneuralcellularautomaton">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPUPhysarumNetwork</code> | <a href="/luma-contributors/docs/api/gpu-raster/physarum-network#gpuphysarumnetwork">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPUContourBoxplot</code> | <a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpucontourboxplot">Inputs, outputs and limits</a> |
| <code>gpu-network</code> | <code>GPUTensorFieldStreetTracing</code> | <a href="/luma-contributors/docs/api/gpu-network/network-movement-coverage#gputensorfieldstreettracing">Inputs, outputs and limits</a> |
| <code>gpu-network</code> | <code>GPUStreetParcelExtraction</code> | <a href="/luma-contributors/docs/api/gpu-network/network-movement-coverage#gpustreetparcelextraction">Inputs, outputs and limits</a> |
| <code>gpu-network</code> | <code>GPUSyntheticRoadScene</code> | <a href="/luma-contributors/docs/api/gpu-network/network-movement-coverage#gpusyntheticroadscene">Inputs, outputs and limits</a> |
| <code>gpu-network</code> | <code>GPUTerrainEdgeCosts</code> | <a href="/luma-contributors/docs/api/gpu-network/operators#gputerrainedgecosts">Inputs, outputs and limits</a> |
| <code>gpu-network</code> | <code>GPUStreetParcelSubdivision</code> | <a href="/luma-contributors/docs/api/gpu-network/network-movement-coverage#gpustreetparcelsubdivision">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPURasterMaskPolygons</code> | <a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpurastermaskpolygons">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPURasterToPoints</code> | <a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpurastertopoints">Inputs, outputs and limits</a> |
| <code>gpu-spatial-analysis</code> | <code>GPURasterMaskPolygonSimplification</code> | <a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpurastermaskpolygonsimplification">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPUVolumeIsosurface</code> | <a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpuvolumeisosurface">Inputs, outputs and limits</a> |
| <code>gpu-spatial-analysis</code> | <code>GPUMeshSimplification</code> | <a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpumeshsimplification">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPUVolumeGradient</code> | <a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpuvolumegradient">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPUEmptySpaceSkipField</code> | <a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpuemptyspaceskipfield">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPUNestedEmptySpaceSkipTraversal</code> | <a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpunestedemptyspaceskiptraversal">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPUVolumeVoxelization</code> | <a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpuvolumevoxelization">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPUVolumeOccupancyFusion</code> | <a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpuvolumeoccupancyfusion">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPUSemanticVoxelFusion</code> | <a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpusemanticvoxelfusion">Inputs, outputs and limits</a> |
| <code>gpu-spatial-analysis</code> | <code>GPUMeshSignedDistanceField</code>, <code>GPUMeshSignedDistanceFieldOperation</code> | <a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpumeshsigneddistancefield">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPULabelSurfaceNets</code> | <a href="/luma-contributors/docs/api/gpu-raster/label-surface-nets#gpulabelsurfacenets">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPUFlowPathlines</code> | <a href="/luma-contributors/docs/api/gpu-raster/flow-map-and-particle-diagnostics#gpuflowpathlines">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPUFlowRibbonFrames</code> | <a href="/luma-contributors/docs/api/gpu-raster/flow-map-and-particle-diagnostics#gpuflowribbonframes">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPUDifferentiableFieldSampling</code> | <a href="/luma-contributors/docs/api/gpu-raster/flow-map-and-particle-diagnostics#gpudifferentiablefieldsampling">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPUFlowParameterInverse</code> | <a href="/luma-contributors/docs/api/gpu-raster/flow-map-and-particle-diagnostics#gpuflowparameterinverse">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPULagrangianVortexBoundaries</code> | <a href="/luma-contributors/docs/api/gpu-raster/flow-map-and-particle-diagnostics#gpulagrangianvortexboundaries">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPUResidenceTime</code> | <a href="/luma-contributors/docs/api/gpu-raster/flow-map-and-particle-diagnostics#gpuresidencetime">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPUVariationalHyperbolicLCS</code> | <a href="/luma-contributors/docs/api/gpu-raster/flow-map-and-particle-diagnostics#gpuvariationalhyperboliclcs">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPUParticleFootprint</code> | <a href="/luma-contributors/docs/api/gpu-raster/flow-map-and-particle-diagnostics#gpuparticlefootprint">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPUVectorFieldTopology</code> | <a href="/luma-contributors/docs/api/gpu-raster/flow-map-and-particle-diagnostics#gpuvectorfieldtopology">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPUTensorFieldEigen</code> | <a href="/luma-contributors/docs/api/gpu-raster/flow-map-and-particle-diagnostics#gputensorfieldeigen">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPURasterRankFilter</code> | <a href="/luma-contributors/docs/api/gpu-raster/expansion#operations-and-contracts">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPURasterFillProvenance</code> | <a href="/luma-contributors/docs/api/gpu-raster/fill-nodata#gpurasterfillprovenance">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPURasterReconstruction</code> | <a href="/luma-contributors/docs/api/gpu-raster/expansion#operations-and-contracts">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPURasterSkeleton</code> | <a href="/luma-contributors/docs/api/gpu-raster/expansion#operations-and-contracts">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>addRoadExtractionRecipe</code> | <a href="/luma-contributors/docs/api/gpu-raster/expansion-lenses#addroadextractionrecipe">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPURoadTilePreparation</code> | <a href="/luma-contributors/docs/api/gpu-raster/expansion#gpuroadtilepreparation">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>addPreparedRoadExtractionRecipe</code> | <a href="/luma-contributors/docs/api/gpu-raster/expansion-lenses#addpreparedroadextractionrecipe">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPURoadEndpointStitching</code> | <a href="/luma-contributors/docs/api/gpu-raster/expansion#gpuroadendpointstitching">Inputs, outputs and limits</a> |
| <code>gpu-network</code> | <code>addRoadExtractionCostMatrix</code> | <a href="/luma-contributors/docs/api/gpu-raster/expansion-lenses#addroadextractioncostmatrix">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPURasterSkeletonNetwork</code> | <a href="/luma-contributors/docs/api/gpu-raster/expansion#gpurasterskeletonnetwork">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>addPhysarumTrailNetworkRecipe</code> | <a href="/luma-contributors/docs/api/gpu-raster/expansion-lenses#addphysarumtrailnetworkrecipe">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPURasterWatershedSegmentation</code> | <a href="/luma-contributors/docs/api/gpu-raster/expansion#watershed-methods">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>addRasterObjectClassificationRecipe</code> | <a href="/luma-contributors/docs/api/gpu-raster/remote-sensing#addrasterobjectclassificationrecipe">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPURasterSuperpixels</code> | <a href="/luma-contributors/docs/api/gpu-raster/expansion#gpurastersuperpixels">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPURPC00BForward</code> | <a href="/luma-contributors/docs/api/gpu-raster/expansion#gpurpc00bforward">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPUScalarFieldPersistence</code> | <a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpuscalarfieldpersistence">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPUSegmentationTopologyCleanup</code> | <a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpusegmentationtopologycleanup">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPUTiledSegmentationTopologyCleanup</code> | <a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gputiledsegmentationtopologycleanup">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPUInstanceDeduplication</code> | <a href="/luma-contributors/docs/api/gpu-raster/raster-patches#gpuinstancededuplication">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPURasterConnectedComponents</code> | <a href="/luma-contributors/docs/api/gpu-raster/raster-patches#gpurasterconnectedcomponents">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPURasterOccupancyFrontiers</code> | <a href="/luma-contributors/docs/api/gpu-raster/raster-patches#gpurasteroccupancyfrontiers">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPUTileSeamReconciliation</code> | <a href="/luma-contributors/docs/api/gpu-raster/raster-patches#gputileseamreconciliation">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPURasterWatershedSeamEvidence</code> | <a href="/luma-contributors/docs/api/gpu-raster/raster-patches#gpurasterwatershedseamevidence">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPURasterRegionGraph</code> | <a href="/luma-contributors/docs/api/gpu-raster/remote-sensing#region-adjacency-and-merging-rs08">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>addInstanceSegmentationRecipe</code> | <a href="/luma-contributors/docs/api/gpu-raster/segment-anything#addinstancesegmentationrecipe">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>GPUTinyCLIPEncoder</code> | <a href="/luma-contributors/docs/api/gpu-raster/segment-anything#gputinyclipencoder">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>TinyCLIPTokenizer</code> | <a href="/luma-contributors/docs/api/gpu-raster/segment-anything#gputinyclipencoder">Token IDs, padding and text limits</a> |
| <code>raster-analysis</code> | <code>GPUTinyCLIPDetectionSelection</code> | <a href="/luma-contributors/docs/api/gpu-raster/segment-anything#gputinyclipdetectionselection">Inputs, outputs and limits</a> |
| <code>raster-analysis</code> | <code>addTinyCLIPPromptExtractionRecipe</code> | <a href="/luma-contributors/docs/api/gpu-raster/segment-anything#addtinyclippromptextractionrecipe">Inputs, outputs and limits</a> |
| <code>pointcloud-analysis</code> | <code>GPUPointCloudRasterize</code> | <a href="/luma-contributors/docs/api/pointcloud-analysis#gpupointcloudrasterize">Inputs, outputs and limits</a> |
| <code>pointcloud-analysis</code> | <code>COPCPointCloudPages</code> | <a href="/luma-contributors/docs/api/pointcloud-analysis#copcpointcloudpages">Inputs, outputs and limits</a> |
| <code>pointcloud-analysis</code> | <code>GPUCOPCPageOctree</code> | <a href="/luma-contributors/docs/api/pointcloud-analysis#gpucopcpageoctree">Inputs, outputs and limits</a> |
| <code>pointcloud-analysis</code> | <code>GPUPointCloudPlotMetrics</code> | <a href="/luma-contributors/docs/api/pointcloud-analysis#gpupointcloudplotmetrics">Inputs, outputs and limits</a> |
| <code>gpu-spatial-analysis</code> | <code>GPUPointCloudSection</code> | <a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpupointcloudsection">Inputs, outputs and limits</a> |
| <code>pointcloud-analysis</code> | <code>GPUPointCloudVoxelCentroids</code> | <a href="/luma-contributors/docs/api/pointcloud-analysis#gpupointcloudvoxelcentroids">Inputs, outputs and limits</a> |
| <code>pointcloud-analysis</code> | <code>GPUPointCloudGroundHeight</code> | <a href="/luma-contributors/docs/api/pointcloud-analysis#gpupointcloudgroundheight">Inputs, outputs and limits</a> |
| <code>pointcloud-analysis</code> | <code>GPUPointCloudCoordinateViews</code> | <a href="/luma-contributors/docs/api/pointcloud-analysis#gpupointcloudcoordinateviews">Inputs, outputs and limits</a> |
| <code>pointcloud-analysis</code> | <code>GPUPointCloudClothGround</code> | <a href="/luma-contributors/docs/api/pointcloud-analysis#gpupointcloudclothground">Inputs, outputs and limits</a> |
| <code>pointcloud-analysis</code> | <code>GPUPointCloudRuleClassification</code> | <a href="/luma-contributors/docs/api/pointcloud-analysis#gpupointcloudruleclassification">Inputs, outputs and limits</a> |
| <code>pointcloud-analysis</code> | <code>addPointCloudRuleClassificationRecipe</code> | <a href="/luma-contributors/docs/api/pointcloud-analysis#addpointcloudruleclassificationrecipe">Inputs, outputs and limits</a> |
| <code>pointcloud-analysis</code> | <code>GPUPointCloudNormalOrientation</code> | <a href="/luma-contributors/docs/api/pointcloud-analysis#gpupointcloudnormalorientation">Inputs, outputs and limits</a> |
| <code>pointcloud-analysis</code> | <code>LASPointCloud</code> | <a href="/luma-contributors/docs/api/pointcloud-analysis#laspointcloud">Inputs, outputs and limits</a> |
| <code>pointcloud-analysis</code> | <code>GPUPointCloudPlaneSegmentation</code> | <a href="/luma-contributors/docs/api/pointcloud-analysis#gpupointcloudplanesegmentation">Inputs, outputs and limits</a> |
| <code>gpu-terrain</code> | <code>addPointCloudTreeCrownsRecipe</code> | <a href="/luma-contributors/docs/api/gpu-terrain/terrain-processing#addpointcloudtreecrownsrecipe">Inputs, outputs and limits</a> |
| <code>splat-analysis</code> | <code>GPUVolumeSplatFit</code> | <a href="/luma-contributors/docs/api/splat-analysis#gpuvolumesplatfit">Inputs, outputs and limits</a> |
| <code>splat-analysis</code> | <code>GPUVolumeSplatFitSequence</code> | <a href="/luma-contributors/docs/api/splat-analysis#gpuvolumesplatfitsequence">Inputs, outputs and limits</a> |
| <code>splat-analysis</code> | <code>GPUSplatTrainingStep</code> | <a href="/luma-contributors/docs/api/splat-analysis#gpusplattrainingstep">Inputs, outputs and limits</a> |
| <code>splat-analysis</code> | <code>GPUSplatTrainingProjection</code> | <a href="/luma-contributors/docs/api/splat-analysis#gpusplattrainingprojection">Inputs, outputs and limits</a> |
| <code>splat-analysis</code> | <code>GPUSplatTrainingProjectionAdjoint</code> | <a href="/luma-contributors/docs/api/splat-analysis#gpusplattrainingprojectionadjoint">Inputs, outputs and limits</a> |
| <code>splat-analysis</code> | <code>GPUSplatWalkableSurface</code> | <a href="/luma-contributors/docs/api/splat-analysis#gpusplatwalkablesurface">Inputs, outputs and limits</a> |
| <code>splat-analysis</code> | <code>GPUSplatClearanceCorridor</code> | <a href="/luma-contributors/docs/api/splat-analysis#gpusplatclearancecorridor">Inputs, outputs and limits</a> |
| <code>splat-analysis</code> | <code>GPUSplatFeatureLifting</code> | <a href="/luma-contributors/docs/api/splat-analysis#gpusplatfeaturelifting">Inputs, outputs and limits</a> |
| <code>splat-analysis</code> | <code>GPUSplatCodebookEncode</code> | <a href="/luma-contributors/docs/api/splat-analysis#gpusplatcodebookencode">Inputs, outputs and limits</a> |
| <code>splat-analysis</code> | <code>GPUSplatCodebookQuery</code> | <a href="/luma-contributors/docs/api/splat-analysis#gpusplatcodebookquery">Inputs, outputs and limits</a> |
| <code>splat-analysis</code> | <code>GPUSplatSemanticComponents</code> | <a href="/luma-contributors/docs/api/splat-analysis#gpusplatsemanticcomponents">Inputs, outputs and limits</a> |
| <code>splat-analysis</code> | <code>GPUSplatRelight</code> | <a href="/luma-contributors/docs/api/splat-analysis#gpusplatrelight">Inputs, outputs and limits</a> |
| <code>splat-analysis</code> | <code>GPUSplatMeasurement</code> | <a href="/luma-contributors/docs/api/splat-analysis#gpusplatmeasurement">Inputs, outputs and limits</a> |
| <code>splat-analysis</code> | <code>GPUMeshWeld</code> | <a href="/luma-contributors/docs/api/splat-analysis#gpumeshweld">Inputs, outputs and limits</a> |
| <code>splat-analysis</code> | <code>GPUMeshExpansion</code> | <a href="/luma-contributors/docs/api/splat-analysis#gpumeshexpansion">Inputs, outputs and limits</a> |
| <code>splat-analysis</code> | <code>GPUSplatToTriplet</code> | <a href="/luma-contributors/docs/api/splat-analysis#gpusplattotriplet">Inputs, outputs and limits</a> |
| <code>splat-analysis</code> | <code>GPUSplatFromTriplet</code> | <a href="/luma-contributors/docs/api/splat-analysis#gpusplatfromtriplet">Inputs, outputs and limits</a> |
| <code>splat-analysis</code> | <code>GPUSplatBlockedTransportMorph</code> | <a href="/luma-contributors/docs/api/splat-analysis#gpusplatblockedtransportmorph">Inputs, outputs and limits</a> |
| <code>splat-analysis</code> | <code>GPUSplatDepthCamera</code> | <a href="/luma-contributors/docs/api/splat-analysis#gpusplatdepthcamera">Inputs, outputs and limits</a> |
| <code>splat-analysis</code> | <code>GPUSplatDepthCameraOperation</code> | <a href="/luma-contributors/docs/api/splat-analysis#gpusplatdepthcamera">Named camera measurements and ray count</a> |
| <code>splat-analysis</code> | <code>GPUSplatCrossSectionOperation</code> | <a href="/luma-contributors/docs/api/splat-analysis#gpusplatcrosssectionoperation">Named inputs, outputs and limits</a> |</p>
<h3 id="analysis-core-producers">Analysis core producers</h3>
<table>
<thead>
<tr>
<th>Entry</th>
<th>Exports</th>
<th>Reference</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>analysis-core</code></td>
<td><code>GPUCertifiedDecision</code></td>
<td><a href="/luma-contributors/docs/api/analysis-core/certified-decision#gpucertifieddecision">Contract</a></td>
</tr>
<tr>
<td><code>analysis-core</code></td>
<td><code>GPUActiveSet</code></td>
<td><a href="/luma-contributors/docs/api/analysis-core/active-sets#gpuactiveset">Contract</a></td>
</tr>
<tr>
<td><code>analysis-core</code></td>
<td><code>GPUActiveSetPropagation</code></td>
<td><a href="/luma-contributors/docs/api/analysis-core/active-sets#gpuactivesetpropagation">Contract</a></td>
</tr>
<tr>
<td><code>analysis-core</code></td>
<td><code>GPUCounterRandomStream</code></td>
<td><a href="/luma-contributors/docs/api/analysis-core/fitting-kernels#gpucounterrandomstream">Contract</a></td>
</tr>
<tr>
<td><code>analysis-core</code></td>
<td><code>GPUDirtyRegionInvalidation</code></td>
<td><a href="/luma-contributors/docs/api/analysis-core/dirty-region-invalidation#gpudirtyregioninvalidation">Contract</a></td>
</tr>
<tr>
<td><code>analysis-core</code></td>
<td><code>GPUMultilevelMonteCarlo</code></td>
<td><a href="/luma-contributors/docs/api/analysis-core/fitting-kernels#gpumultilevelmontecarlo">Coupling, sample allocation and limits</a></td>
</tr>
<tr>
<td><code>analysis-core</code></td>
<td><code>GPUEnsembleKalmanFilter</code></td>
<td><a href="/luma-contributors/docs/api/analysis-core/ensemble-kalman-filter#gpuensemblekalmanfilter">Contract</a></td>
</tr>
<tr>
<td><code>analysis-core</code></td>
<td><code>GPUParticleFilterLocalization</code></td>
<td><a href="/luma-contributors/docs/api/analysis-core/ensemble-kalman-filter#gpuparticlefilterlocalization">Contract</a></td>
</tr>
<tr>
<td><code>analysis-core</code></td>
<td><code>GPUAdaptiveTimeStep</code></td>
<td><a href="/luma-contributors/docs/api/analysis-core/fitting-kernels#gpuadaptivetimestep">Contract</a></td>
</tr>
<tr>
<td><code>analysis-core</code></td>
<td><code>GPUScenarioEnsemble</code></td>
<td><a href="/luma-contributors/docs/api/analysis-core/fitting-kernels#gpuscenarioensemble">Adapter, buffer layout and fold limits</a></td>
</tr>
<tr>
<td><code>analysis-core</code></td>
<td><code>GPUDenseNetwork</code></td>
<td><a href="/luma-contributors/docs/api/analysis-core/fitting-kernels#gpudensenetwork">Contract</a></td>
</tr>
<tr>
<td><code>analysis-core</code></td>
<td><code>GPUNeuralKernelSet</code></td>
<td><a href="/luma-contributors/docs/api/analysis-core/neural-kernels#gpuneuralkernelset">Contract</a></td>
</tr>
<tr>
<td><code>analysis-core</code></td>
<td><code>GPUNeuralActivation</code></td>
<td><a href="/luma-contributors/docs/api/analysis-core/neural-kernels#gpuneuralactivation">Contract</a></td>
</tr>
<tr>
<td><code>analysis-core</code></td>
<td><code>GPUNeuralConvolution</code></td>
<td><a href="/luma-contributors/docs/api/analysis-core/neural-kernels#gpuneuralconvolution">Contract</a></td>
</tr>
<tr>
<td><code>analysis-core</code></td>
<td><code>GPUNeuralDeformableConvolution</code></td>
<td><a href="/luma-contributors/docs/api/analysis-core/neural-kernels#gpuneuraldeformableconvolution">Contract</a></td>
</tr>
<tr>
<td><code>analysis-core</code></td>
<td><code>GPUNeuralDepthwiseConvolution</code></td>
<td><a href="/luma-contributors/docs/api/analysis-core/neural-kernels#gpuneuraldepthwiseconvolution">Contract</a></td>
</tr>
<tr>
<td><code>analysis-core</code></td>
<td><code>GPUNeuralFlashAttention</code></td>
<td><a href="/luma-contributors/docs/api/analysis-core/neural-kernels#gpuneuralflashattention">Contract</a></td>
</tr>
<tr>
<td><code>analysis-core</code></td>
<td><code>GPUNeuralMatMul</code></td>
<td><a href="/luma-contributors/docs/api/analysis-core/neural-kernels#gpuneuralmatmul">Contract</a></td>
</tr>
<tr>
<td><code>analysis-core</code></td>
<td><code>GPUNeuralResidualLayerNorm</code></td>
<td><a href="/luma-contributors/docs/api/analysis-core/neural-kernels#gpuneuralresiduallayernorm">Contract</a></td>
</tr>
<tr>
<td><code>analysis-core</code></td>
<td><code>GPUNeuralRotaryEmbedding</code></td>
<td><a href="/luma-contributors/docs/api/analysis-core/neural-kernels#gpuneuralrotaryembedding">Contract</a></td>
</tr>
<tr>
<td><code>analysis-core</code></td>
<td><code>GPUFittingCoordinateEncoder</code></td>
<td><a href="/luma-contributors/docs/api/analysis-core/fitting-kernels#gpufittingcoordinateencoder">Contract</a></td>
</tr>
<tr>
<td><code>analysis-core</code></td>
<td><code>GPUFittingGradientSums</code></td>
<td><a href="/luma-contributors/docs/api/analysis-core/fitting-kernels#gpufittinggradientsums">Contract</a></td>
</tr>
<tr>
<td><code>analysis-core</code></td>
<td><code>GPUFittingMinibatchOrder</code></td>
<td><a href="/luma-contributors/docs/api/analysis-core/fitting-kernels#gpufittingminibatchorder">Contract</a></td>
</tr>
<tr>
<td><code>analysis-core</code></td>
<td><code>GPUAdamStep</code></td>
<td><a href="/luma-contributors/docs/api/analysis-core/fitting-kernels#gpuadamstep">Contract</a></td>
</tr>
<tr>
<td><code>analysis-core</code></td>
<td><code>GPUEnsembleCMAES</code></td>
<td><a href="/luma-contributors/docs/api/analysis-core/fitting-kernels#gpuensemblecmaes">Contract</a></td>
</tr>
<tr>
<td><code>analysis-core</code></td>
<td><code>GPUEnsembleCMAESBatch</code></td>
<td><a href="/luma-contributors/docs/api/analysis-core/fitting-kernels#gpuensemblecmaesbatch">Contract</a></td>
</tr>
<tr>
<td><code>analysis-core</code></td>
<td><code>GPUPoseLeastSquares</code></td>
<td><a href="/luma-contributors/docs/api/analysis-core/fitting-kernels#gpuposeleastsquares">Contract</a></td>
</tr>
</tbody>
</table>
<h3 id="inverse-problem-testing-helpers">Inverse-problem testing helpers</h3>
<table>
<thead>
<tr>
<th>Entry</th>
<th>Exports</th>
<th>Reference</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>testing/inverse-problem</code></td>
<td><code>TwinExperiment</code></td>
<td><a href="/luma-contributors/docs/api/analysis-core/fitting-kernels#twinexperiment">Contract</a></td>
</tr>
<tr>
<td><code>testing/inverse-problem</code></td>
<td><code>FiniteDifferenceGradientCheck</code></td>
<td><a href="/luma-contributors/docs/api/analysis-core/fitting-kernels#finitedifferencegradientcheck">Contract</a></td>
</tr>
<tr>
<td><code>testing/inverse-problem</code></td>
<td><code>AdjointDotProductCheck</code></td>
<td><a href="/luma-contributors/docs/api/analysis-core/fitting-kernels#adjointdotproductcheck">Contract</a></td>
</tr>
</tbody>
</table>
<h3 id="producers-documented-with-a-family">Producers documented with a family</h3>
<p>The linked section describes the named producer's ports, algorithm or supported modes; a generated
Parameters heading alone is not a reference target. Recording taps use the recording contracts.</p>
<table>
<thead>
<tr>
<th>Entry</th>
<th>Exports</th>
<th>Reference</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>computation-record</code></td>
<td><code>GPUSnapshotArena</code></td>
<td><a href="/luma-contributors/docs/api/computation-record#snapshots">Contract</a></td>
</tr>
<tr>
<td><code>computation-record</code></td>
<td><code>GPUSnapshotTap</code></td>
<td><a href="/luma-contributors/docs/api/computation-record#snapshots">Contract</a></td>
</tr>
<tr>
<td><code>computation-record</code></td>
<td><code>GPUComputationRecorder</code></td>
<td><a href="/luma-contributors/docs/api/computation-record#recording-a-command-graph">Contract</a></td>
</tr>
<tr>
<td><code>dataframe-analysis</code></td>
<td><code>GPUProgressiveAggregation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-dataframe-analysis#gpuprogressiveaggregation">Batch state, sampling assumptions and error bounds</a></td>
</tr>
<tr>
<td><code>dataframe-analysis</code></td>
<td><code>GPUMinimumCountSuppression</code></td>
<td><a href="/luma-contributors/docs/api/gpu-dataframe-analysis#gpuminimumcountsuppression">Distinct-person eligibility, publication states and recording</a></td>
</tr>
<tr>
<td><code>dataframe-analysis</code></td>
<td><code>GPUEnsembleFold</code></td>
<td><a href="/luma-contributors/docs/api/gpu-dataframe-analysis#gpuensemblefold">Persistent ensemble state and phase contracts</a></td>
</tr>
<tr>
<td><code>dataframe-analysis</code></td>
<td><code>GPUEnsembleReliability</code></td>
<td><a href="/luma-contributors/docs/api/gpu-dataframe-analysis#gpuensemblereliability">Ensemble calibration diagnostics and limits</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPULocalRegressionPrediction</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-regression#gpulocalregressionprediction">GWR, MGWR and GTWR prediction</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialLaggedRegression</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-regression#gpuspatiallaggedregression">Lagged designs, estimators and limits</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUGlobalPoissonGLM</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-regression#gpuglobalpoissonglm">Poisson exposure offsets, fit status and limits</a></td>
</tr>
<tr>
<td><code>dataframe-analysis</code></td>
<td><code>GPUSpatialInteractionGLM</code></td>
<td><a href="/luma-contributors/docs/api/gpu-dataframe-analysis#gpuspatialinteractionglm">Count regression, Fisher standard errors and limits</a></td>
</tr>
<tr>
<td><code>dataframe-analysis</code></td>
<td><code>GPUPermutationImportance</code></td>
<td><a href="/luma-contributors/docs/api/gpu-dataframe-analysis#gpupermutationimportance">Predictor adapters, loss metrics and limits</a></td>
</tr>
<tr>
<td><code>dataframe-analysis</code></td>
<td><code>GPUForestTraining</code></td>
<td><a href="/luma-contributors/docs/api/gpu-dataframe-analysis#gpuforesttraining">Binned inputs, exact Gini splits and model layout</a></td>
</tr>
<tr>
<td><code>dataframe-analysis</code></td>
<td><code>GPUClassificationAgreement</code></td>
<td><a href="/luma-contributors/docs/api/gpu-dataframe-analysis#gpuclassificationagreement">Paired labels, confusion matrix, validity and limits</a></td>
</tr>
<tr>
<td><code>dataframe-analysis</code></td>
<td><code>GPUParetoRanking</code></td>
<td><a href="/luma-contributors/docs/api/gpu-dataframe-analysis#gpuparetoranking">Pareto fronts, weight sensitivity and limits</a></td>
</tr>
<tr>
<td><code>dataframe-analysis</code></td>
<td><code>GPUAreaAdjustedAccuracy</code></td>
<td><a href="/luma-contributors/docs/api/gpu-dataframe-analysis#gpuareaadjustedaccuracy">Stratified sampling, area estimates and uncertainty</a></td>
</tr>
<tr>
<td><code>dataframe-analysis</code></td>
<td><code>GPUColumnCorrelation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-dataframe-analysis#gpucolumncorrelation">Pairwise Pearson, counts and validity</a></td>
</tr>
<tr>
<td><code>dataframe-analysis</code></td>
<td><code>GPUColumnPCA</code></td>
<td><a href="/luma-contributors/docs/api/gpu-dataframe-analysis#gpucolumnpca">Complete-case covariance, scores and fit status</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSegregationChange</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/landscape-ecology#gpusegregationchange">Shapley decomposition and row permutation nulls</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUPairwiseResistanceOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/landscape-ecology#cpupairwiseresistanceoperation">Focal-pair resistance and validity</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUResistanceConnectivityOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/landscape-ecology#cpuresistanceconnectivityoperation">Grounded CPU solve and packed status</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSegregationCounterfactualTables</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/landscape-ecology#gpusegregationcounterfactualtables">Two-group replacement tables and reference limits</a></td>
</tr>
<tr>
<td><code>dataframe-analysis</code></td>
<td><code>GPUStreamingWindowAggregation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-dataframe-analysis#gpustreamingwindowaggregation">Persistent state, window updates and limits</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>addStationStackRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/raster-time-series#addstationstackrecipe">Fixed-period station stacks and rolling means</a></td>
</tr>
<tr>
<td><code>dataframe-analysis</code></td>
<td><code>GPUStationStackLagDifference</code></td>
<td><a href="/luma-contributors/docs/api/gpu-dataframe-analysis#gpustationstacklagdifference">Period lag, difference and validity</a></td>
</tr>
<tr>
<td><code>dataframe-analysis</code></td>
<td><code>GPUStationStackToRows</code></td>
<td><a href="/luma-contributors/docs/api/gpu-dataframe-analysis#gpustationstacktorows">Projection to source-row order</a></td>
</tr>
<tr>
<td><code>dataframe-analysis</code></td>
<td><code>GPUAsOfJoin</code></td>
<td><a href="/luma-contributors/docs/api/gpu-dataframe-analysis#gpuasofjoin">Backward lookup, timestamp ordering and tolerance</a></td>
</tr>
<tr>
<td><code>dataframe-analysis</code></td>
<td><code>GPUIntervalOverlapJoin</code></td>
<td><a href="/luma-contributors/docs/api/gpu-dataframe-analysis#gpuintervaloverlapjoin">Half-open intervals, pair order and capacity</a></td>
</tr>
<tr>
<td><code>dataframe-analysis</code></td>
<td><code>GPUPartitionWindows</code></td>
<td><a href="/luma-contributors/docs/api/gpu-dataframe-analysis#gpupartitionwindows">Partition ordering, rank, row offsets and running totals</a></td>
</tr>
<tr>
<td><code>dataframe-analysis</code></td>
<td><code>GPUEmbeddingMixture</code></td>
<td><a href="/luma-contributors/docs/api/gpu-dataframe-analysis#gpuembeddingmixture">Diagonal mixture inputs, posteriors and limits</a></td>
</tr>
<tr>
<td><code>dataframe-analysis</code></td>
<td><code>GPUSensitivityIndices</code></td>
<td><a href="/luma-contributors/docs/api/gpu-dataframe-analysis#gpusensitivityindices">Sobol and Morris designs, estimators and limits</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialPanelErrorRandomEffectsMaximumLikelihood</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-regression#gpuspatialpanelerrorrandomeffectsmaximumlikelihood">Panel layout, likelihood search and clustered covariance</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUDynamicSpatialPanelRegression</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-regression#gpudynamicspatialpanelregression">First-difference 2SLS, instrument layout and fit diagnostics</a></td>
</tr>
<tr>
<td><code>dataframe-analysis</code></td>
<td><code>GPUSpaceTimeKFunction</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/space-time-density-and-k-function#space-time-k-pair-correlation-local-statistics-gpuspacetimekfunction">Dataframe pair-statistics contract</a></td>
</tr>
<tr>
<td><code>dataframe-analysis</code></td>
<td><code>GPUSpaceTimeDiggleTest</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/space-time-density-and-k-function#diggle-test-of-space-time-interaction-gpuspacetimediggletest">Dataframe interaction-test contract</a></td>
</tr>
<tr>
<td><code>geospatial-analysis</code></td>
<td><code>CPUA5PointToCellOperation</code></td>
<td><a href="/luma-contributors/docs/api/geospatial#a5-point-lookup">Contract</a></td>
</tr>
<tr>
<td><code>geospatial-analysis</code></td>
<td><code>GPUA5PointToCell</code></td>
<td><a href="/luma-contributors/docs/api/geospatial#gpua5pointtocell">Contract</a></td>
</tr>
<tr>
<td><code>geospatial-analysis</code></td>
<td><code>GPUA5CellAggregation</code></td>
<td><a href="/luma-contributors/docs/api/geospatial#gpua5cellaggregation">Contract</a></td>
</tr>
<tr>
<td><code>geospatial-analysis</code></td>
<td><code>GPUS2CoveringMinimization</code></td>
<td><a href="/luma-contributors/docs/api/geospatial#gpus2coveringminimization">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUTransitionDiagnostics</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-dynamics#gputransitionmatrix">Contract</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPURandomPointsOnLine</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-density#gpudotdensity-and-gpurandompointsinpolygon">Contract</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPURoseStatistic</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#additional-spatial-statistics-and-bounded-optimization">Contract</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPULocationAllocation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpulocationallocation">Contract</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSparseFacilityLocation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpusparsefacilitylocation">Contract</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPURegionMask</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpuregionstatistics">Contract</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUPickRegionMask</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpuregionstatistics">Contract</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPULocalRBF</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/interpolation-expansion#gpulocalrbf-local-radial-basis-interpolation">Contract</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUGlobalRBF</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/interpolation-expansion#gpuglobalrbf-global-radial-basis-interpolation">Contract</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUGlobalKriging</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/interpolation-expansion#gpuglobalkriging-indexed-global-covariance-kriging">Contract</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUNaturalNeighbor</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/interpolation-expansion#gpunaturalneighbor-natural-neighbors">Contract</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUTINGrid</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/interpolation-expansion#gputingrid">Contract</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUConditionalGaussianSimulation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/interpolation-expansion#gpuconditionalgaussiansimulation-conditional-gaussian-simulation">Contract</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUKrigingVarianceReduction</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-density#gpukrigingvariancereduction">Contract</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUKrigingMutualInformation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-density#gpukrigingmutualinformation">Contract</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUProgressiveDensity</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-density#gpuprogressivedensity">Batch state and census bounds</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addGPUPredictionReconciliationPolygonInput</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpupredictionreconciliation">Polygonizer input adapter</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUAZPRegions</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpuazpregions">Contract</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUWardRegions</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpuwardregions">Contract</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUMaxPRegions</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpumaxpregions">Contract</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialPanelLagMaximumLikelihood</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/coverage-statistics#random-and-unit-effects-spatial-lag-maximum-likelihood">Contract</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUTrackSimilaritySearch</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/track-similarity-measures#lower-bounds-and-pruned-search">Contract</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUTrajectoryKalman</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/network-movement-coverage#bounded-network-optimization-and-trajectory-analysis">Contract</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUTrajectoryRestriction</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/network-movement-coverage#bounded-network-optimization-and-trajectory-analysis">Contract</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUNestedInterpolationValidation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/spatial-validation-advanced#nested-variogram-and-bandwidth-selection">Contract</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUAreaOfApplicability</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/spatial-validation-advanced#area-of-applicability">Contract</a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>GPUNetworkFlow</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/network-movement-coverage#bounded-network-optimization-and-trajectory-analysis">Contract</a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>GPUNetworkCirculation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/network-movement-coverage#gpunetworkcirculation">Contract</a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>GPUTrafficAssignment</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/network-movement-coverage#gputrafficassignment">Contract</a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>GPUNetworkTimeRouting</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/network-movement-coverage#bounded-network-optimization-and-trajectory-analysis">Contract</a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>GPULinkClosureCriticality</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/operators#gpulinkclosurecriticality">Baseline, closure metrics and limits</a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>GPUNetworkStopTour</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/operators#gpunetworkstoptour">Contract</a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>addNetworkStopTourLegPathRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/operators#addnetworkstoptourlegpathrecipe">Contract</a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>GPUNetworkPointRouting</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/network-movement-coverage#bounded-network-optimization-and-trajectory-analysis">Contract</a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>GPUNetworkDeltaSteppingRouting</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/network-movement-coverage#gpunetworkdeltasteppingrouting">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>GPUVehicleRelocation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/network-movement-coverage#gpuvehiclerelocation">Inputs, outputs and limits</a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>GPUNetworkFacilityOptimization</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/network-movement-coverage#bounded-network-optimization-and-trajectory-analysis">Contract</a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>GPUCapacitatedPMedian</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/network-movement-coverage#gpucapacitatedpmedian">Contract</a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>GPUNetworkRationalAccess</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/network-movement-coverage#bounded-network-optimization-and-trajectory-analysis">Contract</a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>GPUAlternativeRoutes</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/alternative-routes#alternative-routes">Contract</a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>GPUMapMatchedEdgeVolumes</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/map-matched-edge-volumes#edge-volumes-of-map-matched-tracks">Contract</a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>GPUNetworkStructure</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/expansion#directed-components-and-undirected-resilience">Contract</a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>GPUNetworkAudit</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/operators#gpunetworkaudit">Contract</a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>GPUNetworkStronglyConnectedComponents</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/expansion#large-graph-strongly-connected-components">Contract</a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>GPUNetworkNearestPOIs</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/operators#gpunetworknearestpois">Contract</a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>GPUStreetStatistics</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/operators#gpustreetstatistics">Contract</a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>GPUStreetSimplification</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/operators#gpustreetsimplification">Contract</a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>GPUStreetTurnAngles</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/operators#gpustreetturnangles">Contract</a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>GPUNetworkTraversalAdapter</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/operators#gpunetworktraversaladapter">Contract</a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>GPURiverReaches</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/operators#gpuriverreaches">Contract</a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>GPUGraphSignalFilter</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/operators#gpugraphsignalfilter">Contract</a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>GPUGraphFourier</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/operators#gpugraphfourier">Contract</a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>GPUGraphNeuralOperator</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/operators#gpugraphneuraloperator">Contract</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterEmbeddingCovariance</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/raster-embeddings#pca-to-rgb">Contract</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPUEmbeddingFewShotClassifier</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/raster-embeddings#gpuembeddingfewshotclassifier">Contract</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterEmbeddingAnomaly</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/raster-embeddings#gpurasterembeddinganomaly">Contract</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterEmbeddingProjection</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/raster-embeddings#pca-to-rgb">Contract</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterEmbeddingChangeClassifier</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/raster-embeddings#gpurasterembeddingchangeclassifier">Contract</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterEmbeddingHead</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/raster-embeddings#gpurasterembeddinghead">Contract</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterTrainingSamples</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/training-samples#gpurastertrainingsamples">Contract</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterTrainingFold</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/training-samples#gpurastertrainingfold">Contract</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterEmbeddingTrajectory</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/raster-embeddings#gpurasterembeddingtrajectory">Contract</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterStandardizedIndexCalibration</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/raster-time-series#spi-and-spei">Contract</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterStandardizedIndex</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/raster-time-series#spi-and-spei">Contract</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPUTesseraNanoEncoder</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/raster-embeddings#gputesserananoencoder">Contract</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterGalileoEncoder</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/raster-embeddings#gpurastergalileoencoder">Contract</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterPrithviEncoder</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/raster-embeddings#gpurasterprithviencoder">Contract</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPUFourierNeuralOperator</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/raster-embeddings#gpufourierneuraloperator">Contract</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterBlockCodec</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/operations#gpurasterblockcodec">Contract</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPUAnalysisAwareCodecSelection</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/operations#gpuanalysisawarecodecselection">Contract</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterWaveletTransform</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpurasterwavelettransform">Contract</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterTemporalWaveletTransform</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpurastertemporalwavelettransform">Contract</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterBlockCompressedStatistics</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpurasterblockcompressedstatistics">Contract</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterNeuralField</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/neural-field#gpurasterneuralfield">Contract</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterNeuralTileCodec</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/neural-field#gpurasterneuraltilecodec">Contract</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURepresentationErrorReport</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/representation-error#gpurepresentationerrorreport">Contract</a></td>
</tr>
</tbody>
</table>
<h3 id="infrastructure-reference">Infrastructure reference</h3>
<p>These helpers manage host state, allocation or graph integration rather than representing an
independent numerical operator. Recording infrastructure uses the same recording contracts as taps.</p>
<table>
<thead>
<tr>
<th>Entry</th>
<th>Exports</th>
<th>Reference</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>computation-record</code></td>
<td><code>GPUSnapshotArena</code></td>
<td><a href="/luma-contributors/docs/api/computation-record#snapshots">Contract</a></td>
</tr>
<tr>
<td><code>computation-record</code></td>
<td><code>GPUComputationRecorder</code></td>
<td><a href="/luma-contributors/docs/api/computation-record#recording-a-command-graph">Contract</a></td>
</tr>
<tr>
<td><code>computation-record</code></td>
<td><code>GPUComputationByteLedger</code></td>
<td><a href="/luma-contributors/docs/api/computation-record#declared-storage-and-explicit-transfers">Declared storage and explicit transfers</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPURegionStatisticsReadback</code></td>
<td><a href="#gpuregionstatisticsreadback">Contract</a></td>
</tr>
<tr>
<td><code>catalog</code></td>
<td><code>AnalysisGeographicExtentAccumulator</code></td>
<td><a href="#analysisgeographicextentaccumulator">Contract</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>FlowFieldViewportTracker</code></td>
<td><a href="#flowfieldviewporttracker">Contract</a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>planRasterWindows</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/operations#planrasterwindows">Contract</a></td>
</tr>
<tr>
<td><code>analysis-core</code></td>
<td><code>AnalysisValidationError</code></td>
<td><a href="#analysisvalidationerror">Contract</a></td>
</tr>
<tr>
<td><code>analysis-core</code></td>
<td><code>GPUParameterBuffer</code></td>
<td><a href="#gpuparameterbuffer">Contract</a></td>
</tr>
<tr>
<td><code>analysis-core</code></td>
<td><code>GPUContributorOperation</code></td>
<td><a href="#gpucontributoroperation">Contract</a></td>
</tr>
<tr>
<td><code>analysis-core</code></td>
<td><code>validateGPURepresentationDescriptor</code></td>
<td><a href="#validategpurepresentationdescriptor">Contract</a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>prepareOvertureTransportationExtract</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/overture-transportation-extract#prepareoverturetransportationextract">Contract</a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>prepareOvertureTransportationRouting</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/overture-transportation-extract#prepareoverturetransportationrouting">Contract</a></td>
</tr>
<tr>
<td><code>geospatial-analysis</code></td>
<td><code>exportGeoArrowResult</code></td>
<td><a href="/luma-contributors/docs/api/geospatial#exportgeoarrowresult">File formats, CRS and provenance</a></td>
</tr>
<tr>
<td><code>analysis-core</code></td>
<td><code>GPUIndexedMesh</code></td>
<td><a href="/luma-contributors/docs/api/model#gpuindexedmesh">Contract and producer mappings</a></td>
</tr>
<tr>
<td><code>analysis-core</code></td>
<td><code>GPURepresentationHandoff</code></td>
<td><a href="/luma-contributors/docs/api/model#gpurepresentationhandoff">Contract</a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>selectGPULocalFrame</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-lines#addlocalframerecipe">Projection choice, bounds and scale</a></td>
</tr>
<tr>
<td><code>analysis-core</code></td>
<td><code>validateGPURepresentationFrameCompatibility</code></td>
<td><a href="#validategpurepresentationframecompatibility">Contract</a></td>
</tr>
</tbody>
</table>
<h4 id="analysisvalidationerror"><code>AnalysisValidationError</code></h4>
<p>From <code>@luma-contributors/analysis/analysis-core</code>, <code>AnalysisValidationError</code> classifies a
construction-time refusal. Inspect <code>code</code> and <code>path</code> to identify the failed precondition;
<code>received</code> preserves the caller's value and <code>expected</code> describes the required relationship.
<code>id</code> identifies the instance. <code>contributor</code> records an explicit producer identity when supplied;
legacy string identities carry that string rather than an inferred class name. The ordinary
error message still begins with the instance ID. Correct the named input before constructing
again; increasing output capacity does not repair an invalid option or malformed input view.</p>
<h4 id="gpuparameterbuffer"><code>GPUParameterBuffer</code></h4>
<p>From <code>analysis-core</code>, <code>GPUParameterBuffer</code> owns a packed <code>float32</code>, <code>uint32</code> or <code>sint32</code> storage
buffer. <code>importToGraph(graph)</code> returns its graph view; <code>write(values, firstElement?)</code> uploads a
matching typed-array range for subsequent encodings. Destroy compiled graphs that use the buffer
before calling <code>destroy()</code>. See <a href="/luma-contributors/docs/api/gpu-spatial-analysis/concepts#conventions">parameter updates</a>
and the <a href="/luma-contributors/docs/api/analysis-core/fitting-kernels#gpuadamstep">fitting example</a>.</p>
<h4 id="gpucontributoroperation"><code>GPUContributorOperation</code></h4>
<p>From <code>analysis-core</code>, <code>GPUContributorOperation</code> adapts a contributor to a named-value <code>GPUGraph</code>
operation: it resolves graph inputs and outputs and contributes the GPU command nodes. Use the
concrete domain wrappers listed below, or supply the bridge's contributor factory when authoring
an operation. The <a href="/luma-contributors/docs/api/operation-forms-and-cpu-twins#choosing-cpu-or-gpu">operation forms guide</a>
describes packed-value support and the asynchronous mixed-execution boundary.</p>
<h4 id="validategpurepresentationdescriptor"><code>validateGPURepresentationDescriptor</code></h4>
<p>From <code>@luma-contributors/analysis/analysis-core</code>,
<code>validateGPURepresentationDescriptor(id, descriptor, views?, expectedFrame?, scope?)</code> checks
the declared layout and frame at a representation boundary. Use a <code>GPURepresentationDescriptor</code>
to name the representation and declare one or more fields with their format, byte stride,
row domain, value unit and empty-value rule. Use <code>native</code> for an unknown local scale. The
descriptor validator checks consistency within its own frame. Supply <code>expectedFrame</code> to also
compare the producer and consumer declarations. <code>scope</code> defaults to <code>'all'</code> for that comparison.</p>
<p>Use <code>validity</code> for a field whose presence is controlled by an always-defined <code>uint32</code> field in the
same row domain. A zero in that field marks an invalid slot. Use <code>sentinel</code> for an exact missing
value and <code>unspecified</code> for unreadable storage such as a compact tail. Both <code>sentinel.value</code> and
<code>invalidValue</code> are decoded values and apply to every lane. Normalized formats require an exact
float32-decoded storage level, such as <code>Math.fround(128 / 255)</code> for an 8-bit unsigned normalized
field. Floating formats accept exactly representable values, infinities and NaN. Test a NaN
sentinel with a NaN check.</p>
<p>Raster placement uses the existing pixel interpretation and affine. The cell count must fit
uint32, and the affine must remain invertible in float32. Regular volumes use x-fastest order,
positive safe-integer dimensions with a safe-integer cell count, a finite origin and positive
finite spacing. The volume origin is the first sample for lattice points and the minimum corner
for cell centres.</p>
<p>Omit <code>views</code> to validate the declaration alone. Supply a field-keyed view map to also check
format, stride and row byte length. Padded strides are supported when the row contains the
complete declared field. The function returns <code>void</code> on success and throws an ID-prefixed error
on refusal. The converter remains responsible for live values, counts, capacities and
completeness. Snapshot any declaration retained for later graph construction.</p>
<p>In the website example, <code>descriptor.fields.positions.byteStride</code> sets the declared XYZ stride,
and <code>views.positions.rowByteLength</code> sets the row width on the packed output view.</p>
<p>See the <a href="https://github.com/visgl/luma-contributors/blob/master/dev-docs/representation-matrix.md">representation conversion matrix</a>
for existing routes, layout details and composition limits.</p>
<h4 id="gpuindexedmesh"><code>GPUIndexedMesh</code></h4>
<p><a href="/luma-contributors/docs/api/model#gpuindexedmesh">Mesh layout and consumer mappings</a>.</p>
<h4 id="gpurepresentationhandoff"><code>GPURepresentationHandoff</code></h4>
<p><a href="/luma-contributors/docs/api/model#gpurepresentationhandoff">Connecting compatible representations</a>.</p>
<h4 id="validategpurepresentationframecompatibility"><code>validateGPURepresentationFrameCompatibility</code></h4>
<p>Import <code>validateGPURepresentationFrameCompatibility</code> from <code>@luma-contributors/analysis/analysis-core</code>.
Call it with <code>(id, frame, expectedFrame, scope?)</code> to compare coordinate declarations on the host.
Two omitted frames preserve the legacy path. A single frame declaration requires its counterpart.
Both frames must have two or three distinct axes and one unit label per axis. The comparison checks
frame identity, axes in storage order, units, effective origin, CRS and coordinate epoch. Axis and
unit labels compare literally after trimming. Origin coordinates and epochs compare exactly. Each
declared origin, CRS and epoch must have matching effective metadata across the handoff.</p>
<p>The default <code>'all'</code> scope includes every axis and the vertical datum. Vertical datum names compare
case-insensitively after trimming, and recognized registry identifiers use math.gl normalization.
Use <code>'horizontal'</code> for consumers that read only the first two stored axes. Those lanes must be a
recognized pair (<code>x/y</code>, <code>east/north</code>, <code>easting/northing</code>, <code>longitude/latitude</code>, <code>lon/lat</code> or
<code>column/row</code>). Either order is supported when both declarations use the same order. Horizontal
scope omits height and vertical datum from the comparison and still checks CRS and epoch.</p>
<p><code>frame.origin</code> is the world coordinate of stored zero, in storage order and units. A relative
planar context can supply the XY origin and defaults to <code>[0, 0]</code> when it omits the numeric origin.
If both an explicit origin and a relative planar origin are supplied, the horizontal coordinates
must agree in the corresponding storage lanes, including in a full frame with height between
them. A projection centre is compared separately. <code>frame.epoch</code> is a finite decimal year for
the coordinates. When both spatial contexts are supplied, their coordinate interpretations must
be compatible. A horizontal datum supplied by either context must match across the handoff.
Planar frame identities, projection centres, execution signatures and the relevant part of the
metadata axis order must agree. A known CRS unit may fill in a missing planar scale. Unresolved
one-sided scale, axis order or execution signature causes refusal.</p>
<p>CRS identifiers from explicit authority, root WKT, root projection JSON and the planar context
must agree when supplied. Math.gl normalizes registry identifiers. Root WKT <code>AUTHORITY</code> and <code>ID</code>
keywords are matched case-insensitively, and component identifiers are excluded. Across frames,
WKT text compares literally. Projection JSON compares by value with ordered arrays and must form
a JSON tree with finite numbers. Plain CRS records and nested projection JSON from other realms
are accepted. WKT and projection JSON must match when declared even if authority identifiers match.
Supply already aligned coordinates and allow the constructor or validator to refuse a mismatch
before adding GPU work.</p>
<h4 id="gpuregionstatisticsreadback"><code>GPURegionStatisticsReadback</code></h4>
<p>From <code>gpu-spatial-analysis</code>, <code>GPURegionStatisticsReadback</code> owns a staging ring for the packed
region summary. Call <code>encodeRead</code> after encoding the computation; a <code>null</code> ticket means
backpressure, so drop that frame. After submitting, <code>read(ticket)</code> awaits and decodes the summary.
Call <code>destroy()</code> when done. See <a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpuregionstatistics">region summary layout</a>.</p>
<h4 id="analysisgeographicextentaccumulator"><code>AnalysisGeographicExtentAccumulator</code></h4>
<p>From <code>@luma-contributors/analysis/catalog</code>,
<code>AnalysisGeographicExtentAccumulator</code> accepts longitude/latitude with <code>add</code>, or literal edge paths
with <code>addPath(positions, close)</code>. <code>getPlain()</code> returns source bounds and <code>getCovering()</code> returns a
covering longitude arc, possibly with west greater than east across the antimeridian. Both return
<code>undefined</code> without finite positions. Edges retain their written longitude intervals; they are not
implicitly replaced by shortest great-circle edges. The accumulator retains intervals and sorts
them when read; it is a host helper, with no GPU dispatch or implicit readback.</p>
<h4 id="flowfieldviewporttracker"><code>FlowFieldViewportTracker</code></h4>
<p>From <code>raster-analysis</code>, <code>FlowFieldViewportTracker.update(desired, active, timestamp)</code> reports when
a desired field rectangle has settled for 150 ms. It ignores edge changes within 2% of the active
extent to avoid repeatedly reseeding particles during camera jitter. Keep one tracker across
updates and pass timestamps in milliseconds. It tracks viewport changes only; the caller handles
source and filter bound changes separately. It allocates no GPU buffers.</p>
<h3 id="operation-forms-reference">Operation forms reference</h3>
<p>The following shared sections name the concrete exported forms by their owning entry. In each row,
<code>CPU*Operation</code> evaluates CPU arrays for named graph values; <code>GPU*Operation</code> resolves named values
to the corresponding GPU contributor. Both take the domain operation props. The exceptional
location-allocation wrapper is <code>GPULocationAllocationGraphOperation</code>, paired with
<code>CPULocationAllocationOperation</code>; <code>GPULocationAllocationOperation</code> is the existing union type
<code>'p-median' | 'maximum-coverage' | 'set-covering'</code>.
Use the <a href="/luma-contributors/docs/api/operation-forms-and-cpu-twins#choosing-cpu-or-gpu">operation forms guide</a> for the
packed-value, transfer, precision and execution contract; consult each contributor's family
reference for output layouts, supported modes and limits. This index does not assert equal CPU/GPU
implementation ceilings or bit-identical arithmetic.</p>
<h4 id="operation-forms-analysis-core">Operation forms: analysis-core</h4>
<table>
<thead>
<tr>
<th>Entry point</th>
<th>Public operation forms</th>
<th>Reference</th>
<th>Standalone CPU form</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>analysis-core</code></td>
<td><code>CPUEnsembleCMAESBatchOperation</code>, <code>GPUEnsembleCMAESBatchOperation</code></td>
<td><a href="/luma-contributors/docs/api/analysis-core/fitting-kernels#gpuensemblecmaesbatch">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/analysis-core/cma-es/cpu-ensemble-cma-es-batch-operation.ts"><code>computeEnsembleCMAESBatchOnCPU</code></a></td>
</tr>
<tr>
<td><code>analysis-core</code></td>
<td><code>CPUPoseLeastSquaresOperation</code>, <code>GPUPoseLeastSquaresOperation</code></td>
<td><a href="/luma-contributors/docs/api/analysis-core/fitting-kernels#gpuposeleastsquares">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/analysis-core/kernels/pose-least-squares/cpu-pose-least-squares-operation.ts"><code>computePoseLeastSquaresOnCPU</code></a></td>
</tr>
</tbody>
</table>
<h4 id="operation-forms-gpu-spatial-analysis">Operation forms: gpu-spatial-analysis</h4>
<p>Use the <a href="/luma-contributors/docs/api/operation-forms-and-cpu-twins#choosing-cpu-or-gpu">shared lifecycle</a> for transfers and execution. Each qualified row links its domain contract; array links open the exported function’s source signature and precision notes.</p>
<table>
<thead>
<tr>
<th>Entry</th>
<th>Exports</th>
<th>Reference</th>
<th>Pure CPU function</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUPettittTestOperation</code>, <code>GPUPettittTestOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/change-points-and-expectation-based-scan#pettitt-test-gpupettitttest">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/change-points/cpu-pettitt-test-operation.ts"><code>computePettittTestOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPULocationChangePointsOperation</code>, <code>GPULocationChangePointsOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/change-points-and-expectation-based-scan#per-location-change-points-gpulocationchangepoints">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/change-points/cpu-location-change-points-operation.ts"><code>computeLocationChangePointsOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUPointToCellOperation</code>, <code>GPUPointToCellOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-cells#gpupointtocell-and-gpucellgeometry">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/cell-indexing/cpu-point-to-cell-operation.ts"><code>computePointToCellOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUCellMeasuresOperation</code>, <code>GPUCellMeasuresOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-cells#gpucellgridpath-and-gpucellmeasures">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/cell-indexing/cpu-cell-measures-operation.ts"><code>computeCellMeasuresOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUS2CapCoveringOperation</code>, <code>GPUS2CapCoveringOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/global-coordinates#operation-forms-s2-covers-and-intrinsic-arc-overlay">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/cell-topology/cpu-s2-cap-covering-operation.ts"><code>computeS2CapCoveringOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUS2PolygonCoveringOperation</code>, <code>GPUS2PolygonCoveringOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/global-coordinates#adaptive-polygon-covers">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/cell-topology/cpu-s2-polygon-covering-operation.ts"><code>computeS2PolygonCoveringOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUDelaunayTessellationOperation</code>, <code>GPUDelaunayTessellationOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpudelaunaytessellation-and-gpuvoronoidiagram">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/analysis-core/delaunay-tessellation/cpu-delaunay-tessellation-operation.ts"><code>computeDelaunayTessellationOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUTransitionDiagnosticsOperation</code>, <code>GPUTransitionDiagnosticsOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-dynamics#gputransitionmatrix">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/distribution-dynamics/cpu-transition-diagnostics-operation.ts"><code>computeTransitionDiagnosticsOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPURankMarkovOperation</code>, <code>GPURankMarkovOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/coverage-statistics#joint-randomization-and-rank-dynamics">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/distribution-dynamics/cpu-rank-markov-operation.ts"><code>computeRankMarkovOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPULocalFrameProjectionOperation</code>, <code>GPULocalFrameProjectionOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-lines#geodesic_wgsl-creategpulocalframe-and-gpulocalframeprojection">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/geometry-measures/cpu-local-frame-projection-operation.ts"><code>computeLocalFrameProjectionOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUGeodesicPairsOperation</code>, <code>GPUGeodesicPairsOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/geodesic-precision#gpugeodesicpairs">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/geometry-measures/cpu-geodesic-pairs-operation.ts"><code>computeGeodesicPairsOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUHealpixPointToCellOperation</code>, <code>GPUHealpixPointToCellOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/healpix-cells-dggs-json#point-to-cell-gpuhealpixpointtocell">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/healpix-cells/cpu-healpix-point-to-cell-operation.ts"><code>computeHealpixPointToCellOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPULabelPointOperation</code>, <code>GPULabelPointOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpulabelpoint">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/label-point/cpu-label-point-operation.ts"><code>computeLabelPointOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPULineSimplificationOperation</code>, <code>GPULineSimplificationOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-lines#gpulinesimplification">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/line-simplification/cpu-line-simplification-operation.ts"><code>computeLineSimplificationOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPULocationAllocationOperation</code>, <code>GPULocationAllocationGraphOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpulocationallocation">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/location-allocation/cpu-location-allocation-operation.ts"><code>computeLocationAllocationOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUMapColoringOperation</code>, <code>GPUMapColoringOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-weights#gpumapcoloring">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/map-coloring/cpu-map-coloring-operation.ts"><code>computeMapColoringOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUMeshDifferentialOperatorsOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpumeshdifferentialoperators">Domain contract</a></td>
<td>—</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUMeshHelmholtzHodgeOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpumeshhelmholtzhodge">Domain contract</a></td>
<td>—</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUMeshSimplificationOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpumeshsimplification">Domain contract</a></td>
<td>—</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUMinimumBoundsOperation</code>, <code>GPUMinimumBoundsOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpuminimumbounds">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/minimum-bounds/cpu-minimum-bounds-operation.ts"><code>computeMinimumBoundsOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUMultipleTestingAdjustmentOperation</code>, <code>GPUMultipleTestingAdjustmentOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpumultipletestingadjustment">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/multiple-testing/cpu-multiple-testing-adjustment-operation.ts"><code>computeMultipleTestingAdjustmentOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUNeighborhoodSummaryOperation</code>, <code>GPUNeighborhoodSummaryOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpuneighborhoodsummary">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/neighborhood-summary/cpu-neighborhood-summary-operation.ts"><code>computeNeighborhoodSummaryOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUConstrainedDelaunayTriangulationOperation</code>, <code>GPUConstrainedDelaunayTriangulationOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/expansion#operations-and-contracts">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/polygon-triangulation/cpu-constrained-delaunay-triangulation-operation.ts"><code>computeConstrainedDelaunayTriangulationOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUPolygonTriangulationOperation</code>, <code>GPUPolygonTriangulationOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpupolygontriangulation">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/analysis-core/polygon-triangulation/cpu-polygon-triangulation-operation.ts"><code>computePolygonTriangulationOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUEnsembleScoresOperation</code>, <code>GPUEnsembleScoresOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/scoring-rules#gpuensemblescores">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/scoring-rules/cpu-ensemble-scores-operation.ts"><code>computeEnsembleScoresOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUSinkhornDivergenceOperation</code>, <code>GPUSinkhornDivergenceOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/sinkhorn-divergence#gpusinkhorndivergence">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/optimal-transport/cpu-sinkhorn-divergence-operation.ts"><code>computeSinkhornDivergenceOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUSpaceTimeHawkesOperation</code>, <code>GPUSpaceTimeHawkesOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/space-time-hawkes#gpuspacetimehawkes">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/space-time-hawkes/cpu-space-time-hawkes-operation.ts"><code>computeSpaceTimeHawkesOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUShapeDescriptorsOperation</code>, <code>GPUShapeDescriptorsOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpushapedescriptors">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/shape-descriptors/cpu-shape-descriptors-operation.ts"><code>computeShapeDescriptorsOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUMantelTestOperation</code>, <code>GPUMantelTestOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-dynamics#gpuknoxtest-and-gpumanteltest">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/space-time-tests/cpu-mantel-test-operation.ts"><code>computeMantelTestOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUOPTICSOperation</code>, <code>GPUOPTICSOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/point-process#optics-ordering">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-clustering/cpu-optics-operation.ts"><code>computeOPTICSOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUConditionalGaussianSimulationOperation</code>, <code>GPUConditionalGaussianSimulationOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/interpolation-expansion#gpuconditionalgaussiansimulation-conditional-gaussian-simulation">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-interpolation/cpu-conditional-gaussian-simulation-operation.ts"><code>computeConditionalGaussianSimulationOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPULocalKrigingOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/interpolation-expansion#gpulocalkrigingoperation">GPU operation contract</a></td>
<td>—</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUIndicatorKrigingOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-density#gpuindicatorkrigingoperation">GPU operation contract</a></td>
<td>—</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUTINGridOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/interpolation-expansion#gputingridoperation">GPU operation contract</a></td>
<td>—</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUKrigingVarianceReductionOperation</code>, <code>GPUKrigingVarianceReductionOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-density#gpukrigingvariancereduction">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/variance-reduction-design/cpu-kriging-variance-reduction-operation.ts"><code>computeKrigingVarianceReductionOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUKrigingMutualInformationOperation</code>, <code>GPUKrigingMutualInformationOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-density#gpukrigingmutualinformation">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/variance-reduction-design/mutual-information/cpu-kriging-mutual-information-operation.ts"><code>computeKrigingMutualInformationOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUPoissonDiskSampleEliminationOperation</code>, <code>GPUPoissonDiskSampleEliminationOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/point-process#gpupoissondisksampleelimination">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/poisson-disk-sample/sample-elimination/cpu-poisson-disk-sample-elimination-operation.ts"><code>computePoissonDiskSampleEliminationOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUVecchiaFisherScoringOperation</code>, <code>GPUVecchiaFisherScoringOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/vecchia-likelihood#gpuvecchiafisherscoring">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-interpolation/cpu-vecchia-fisher-scoring-operation.ts"><code>computeVecchiaFisherScoringOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUVecchiaLogLikelihoodOperation</code>, <code>GPUVecchiaLogLikelihoodOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/vecchia-likelihood#gpuvecchialoglikelihood">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-interpolation/cpu-vecchia-log-likelihood-operation.ts"><code>computeVecchiaLogLikelihoodOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUVecchiaSpaceTimeLogLikelihoodOperation</code>, <code>GPUVecchiaSpaceTimeLogLikelihoodOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/vecchia-likelihood#gpuvecchiaspacetimeloglikelihood">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-interpolation/cpu-vecchia-space-time-log-likelihood-operation.ts"><code>computeVecchiaSpaceTimeLogLikelihoodOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUWardRegionsOperation</code>, <code>GPUWardRegionsOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpuwardregions">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-regionalization/cpu-ward-regions-operation.ts"><code>computeWardRegionsOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUSkaterRegionsOperation</code>, <code>GPUSkaterRegionsOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpuspatialweightsminimumspanningtree-gpuskaterregions-and-gpuregionpartitionevaluation">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-regionalization/cpu-skater-regions-operation.ts"><code>computeSkaterRegionsOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUAZPRegionsOperation</code>, <code>GPUAZPRegionsOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpuazpregions">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-regionalization/cpu-azp-regions-operation.ts"><code>computeAZPRegionsOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUMaxPRegionsOperation</code>, <code>GPUMaxPRegionsOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpumaxpregions">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-regionalization/cpu-max-p-regions-operation.ts"><code>computeMaxPRegionsOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUOrdinaryLeastSquaresOperation</code>, <code>GPUOrdinaryLeastSquaresOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-regression#gpuordinaryleastsquares">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-regression/cpu-ordinary-least-squares-operation.ts"><code>computeOrdinaryLeastSquaresOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUGlobalPoissonGLMOperation</code>, <code>GPUGlobalPoissonGLMOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-regression#gpuglobalpoissonglm">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-regression/global-glm/cpu-global-poisson-glm-operation.ts"><code>computeGlobalPoissonGLMOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPURestrictedRegimeRegressionOperation</code>, <code>GPURestrictedRegimeRegressionOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/coverage-statistics#regimes-panels-and-sur">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-regression/cpu-restricted-regime-regression-operation.ts"><code>computeRestrictedRegimeRegressionOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUSeeminglyUnrelatedRegressionOperation</code>, <code>GPUSeeminglyUnrelatedRegressionOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/coverage-statistics#regimes-panels-and-sur">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-regression/cpu-seemingly-unrelated-regression-operation.ts"><code>computeSeeminglyUnrelatedRegressionOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUSpatialLagImpactsOperation</code>, <code>GPUSpatialLagImpactsOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-regression#gpuspatiallagimpacts">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-regression/cpu-spatial-lag-impacts-operation.ts"><code>computeSpatialLagImpactsOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUSpatialRegressionDiagnosticsOperation</code>, <code>GPUSpatialRegressionDiagnosticsOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-regression#gpuspatialregressiondiagnostics">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-regression/cpu-spatial-regression-diagnostics-operation.ts"><code>computeSpatialRegressionDiagnosticsOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUSpatialWeightsTracesOperation</code>, <code>GPUSpatialWeightsTracesOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-regression#gpuspatialweightstraces">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-regression/cpu-spatial-weights-traces-operation.ts"><code>computeSpatialWeightsTracesOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUMultiscaleGeographicallyWeightedRegressionOperation</code>, <code>GPUMultiscaleGeographicallyWeightedRegressionOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-regression#mgwr-bandwidth-selection-and-limits">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-regression/cpu-multiscale-geographically-weighted-regression-operation.ts"><code>computeMultiscaleGeographicallyWeightedRegressionOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPULocalRegressionPredictionOperation</code>, <code>GPULocalRegressionPredictionOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-regression#gpulocalregressionprediction">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-regression-capabilities/cpu-local-regression-prediction-operation.ts"><code>computeLocalRegressionPredictionOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUSpatialErrorGMOperation</code>, <code>GPUSpatialErrorGMOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-regression#gpuspatialerrorgm">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-regression/cpu-spatial-error-gm-operation.ts"><code>computeSpatialErrorGMOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUProbitRegressionOperation</code>, <code>GPUProbitRegressionOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/coverage-statistics#probit-and-local-collinearity">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-regression/cpu-probit-regression-operation.ts"><code>computeProbitRegressionOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUSpatialTwoStageLeastSquaresOperation</code>, <code>GPUSpatialTwoStageLeastSquaresOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-regression#gpuspatialtwostageleastsquares">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-regression/cpu-spatial-two-stage-least-squares-operation.ts"><code>computeSpatialTwoStageLeastSquaresOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUSpatialErrorMaximumLikelihoodOperation</code>, <code>GPUSpatialErrorMaximumLikelihoodOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-regression#gpuspatialerrormaximumlikelihood">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-regression/cpu-spatial-error-maximum-likelihood-operation.ts"><code>computeSpatialErrorMaximumLikelihoodOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUSpatialLagMaximumLikelihoodOperation</code>, <code>GPUSpatialLagMaximumLikelihoodOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-regression#gpuspatiallagmaximumlikelihood">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-regression/cpu-spatial-lag-maximum-likelihood-operation.ts"><code>computeSpatialLagMaximumLikelihoodOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUSpatialPanelLagMaximumLikelihoodOperation</code>, <code>GPUSpatialPanelLagMaximumLikelihoodOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/coverage-statistics#random-and-unit-effects-spatial-lag-maximum-likelihood">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-regression/cpu-spatial-panel-lag-maximum-likelihood-operation.ts"><code>computeSpatialPanelLagMaximumLikelihoodOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUSpatialSyntheticControlOperation</code>, <code>GPUSpatialSyntheticControlOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/coverage-statistics#gpuspatialsyntheticcontrol">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/synthetic-control/cpu-spatial-causal-fit.ts"><code>computeSpatialSyntheticControlOnCPU</code></a>, <a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/synthetic-control/cpu-spatial-causal-fit.ts"><code>computeSpatialDifferenceInDifferencesOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUSpatialInterferenceSensitivityOperation</code>, <code>GPUSpatialInterferenceSensitivityOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/coverage-statistics#gpuspatialinterferencesensitivity">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/synthetic-control/interference-sensitivity/cpu-spatial-interference-sensitivity-operation.ts"><code>computeSpatialInterferenceSensitivityOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUContiguityWeightsOperation</code>, <code>GPUContiguityWeightsOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-weights#gpucontiguityweights">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-weights/cpu-contiguity-weights-operation.ts"><code>computeContiguityWeightsOnCPU</code></a>, <a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-weights/prepare-polygon-contiguity-topology.ts"><code>computePolygonContiguityOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUSpatialWeightsValidationOperation</code>, <code>GPUSpatialWeightsValidationOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-weights#gpuspatialweightsvalidation">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-weights/cpu-spatial-weights-validation-operation.ts"><code>computeSpatialWeightsValidationOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUSpatialWeightsAlgebraOperation</code>, <code>GPUSpatialWeightsAlgebraOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-weights#gpuspatialweightsalgebra">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-weights/cpu-spatial-weights-algebra-operation.ts"><code>computeSpatialWeightsAlgebraOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUTrackSimilarityOperation</code>, <code>GPUTrackSimilarityOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-lines#gputracksimilarity">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/track-similarity/cpu-track-similarity-operation.ts"><code>computeTrackSimilarityOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUTrajectorySplitOperation</code>, <code>GPUTrajectorySplitOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/movement-semantics#gputrajectorysplit">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/trajectory-cleaning/cpu-trajectory-split-operation.ts"><code>computeTrajectorySplitOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUTrajectoryThinningOperation</code>, <code>GPUTrajectoryThinningOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/movement-semantics#gputrajectorythinning">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/trajectory-cleaning/cpu-trajectory-thinning-operation.ts"><code>computeTrajectoryThinningOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUBrownianBridgeUtilizationOperation</code>, <code>GPUBrownianBridgeUtilizationOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/home-ranges-and-recursions#gpubrownianbridgeutilization">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/trajectory-home-range/cpu-brownian-bridge-utilization-operation.ts"><code>computeBrownianBridgeUtilizationOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUMobilityIndicatorsOperation</code>, <code>GPUMobilityIndicatorsOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/movement-semantics#gpumobilityindicators">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/trajectory-mobility/cpu-mobility-indicators-operation.ts"><code>computeMobilityIndicatorsOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUModalSplitOperation</code>, <code>GPUModalSplitOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/movement-semantics#gpumodalsplit">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/trajectory-mobility/cpu-modal-split-operation.ts"><code>computeModalSplitOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUTrajectoryRecursionsOperation</code>, <code>GPUTrajectoryRecursionsOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/home-ranges-and-recursions#gputrajectoryrecursions">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/trajectory-recursion/cpu-trajectory-recursions-operation.ts"><code>computeTrajectoryRecursionsOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUTrajectoryStaypointsOperation</code>, <code>GPUTrajectoryStaypointsOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/movement-semantics#gputrajectorystaypoints">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/trajectory-staypoints/cpu-trajectory-staypoints-operation.ts"><code>computeTrajectoryStaypointsOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUTrajectoryLocationsOperation</code>, <code>GPUTrajectoryLocationsOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/movement-semantics#gputrajectorylocations">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/trajectory-staypoints/cpu-trajectory-locations-operation.ts"><code>computeTrajectoryLocationsOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUTrajectorySegmentsOperation</code>, <code>GPUTrajectorySegmentsOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/movement-semantics#gputrajectorysegments">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/trajectory-staypoints/cpu-trajectory-segments-operation.ts"><code>computeTrajectorySegmentsOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUMaximumInscribedCircleOperation</code>, <code>GPUMaximumInscribedCircleOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-geometry-refinement#composition">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/geometry-refinement/cpu-maximum-inscribed-circle-operation.ts"><code>computeMaximumInscribedCircleOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUNormalizeGeometryOperation</code>, <code>GPUNormalizeGeometryOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-geometry-refinement#gpu-geometry-refinement">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/geometry-refinement/cpu-normalize-geometry-operation.ts"><code>computeNormalizeGeometryOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUNormalizePolygonsOperation</code>, <code>GPUNormalizePolygonsOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-geometry-refinement#gpu-geometry-refinement">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/geometry-refinement/cpu-normalize-polygons-operation.ts"><code>computeNormalizePolygonsOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUSegmentSnapOperation</code>, <code>GPUSegmentSnapOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-geometry-refinement#gpu-geometry-refinement">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/geometry-refinement/cpu-segment-snap-operation.ts"><code>computeSegmentSnapOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUConvexStraightSkeletonOperation</code>, <code>GPUConvexStraightSkeletonOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-geometry-refinement#gpu-geometry-refinement">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/geometry-refinement/cpu-convex-straight-skeleton-operation.ts"><code>computeConvexStraightSkeletonOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPULineLoopRemovalOperation</code>, <code>GPULineLoopRemovalOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-geometry-refinement#composition">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/geometry-refinement/cpu-line-loop-removal-operation.ts"><code>computeLineLoopRemovalOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUOffsetCurveComponentsOperation</code>, <code>GPUOffsetCurveComponentsOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-geometry-refinement#composition">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/geometry-refinement/cpu-offset-curve-components-operation.ts"><code>computeOffsetCurveComponentsOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPURatioConcaveHullOperation</code>, <code>GPURatioConcaveHullOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-geometry-refinement#gpu-geometry-refinement">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/geometry-refinement/cpu-ratio-concave-hull-operation.ts"><code>computeRatioConcaveHullOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUVectorStraightSkeletonOperation</code>, <code>GPUVectorStraightSkeletonOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-geometry-refinement#gpu-geometry-refinement">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/geometry-refinement/cpu-vector-straight-skeleton-operation.ts"><code>computeVectorStraightSkeletonOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUPopulationSupportAlignmentOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/landscape-ecology#gpupopulationsupportalignmentoperation">GPU operation contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/landscape-ecology/cpu-population-support-alignment-operation.ts"><code>computePopulationSupportAlignmentOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUPopulationSupportAlignmentOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/landscape-ecology#cpupopulationsupportalignmentoperation">CPU operation contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/landscape-ecology/cpu-population-support-alignment-operation.ts"><code>computePopulationSupportAlignmentOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUPairwiseResistanceOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/landscape-ecology#cpupairwiseresistanceoperation">CPU operation contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/landscape-ecology/resistance-solves/cpu-pairwise-resistance-operation.ts"><code>computePairwiseResistanceOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUResistanceConnectivityOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/landscape-ecology#cpuresistanceconnectivityoperation">CPU operation contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/landscape-ecology/resistance-solves/cpu-resistance-connectivity-operation.ts"><code>computeResistanceConnectivityOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSegregationCounterfactualOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/landscape-ecology#gpusegregationcounterfactualoperation">GPU operation contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/landscape-ecology/segregation-counterfactual-stages/cpu-segregation-counterfactual-operation.ts"><code>computeSegregationCounterfactualOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUSegregationCounterfactualOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/landscape-ecology#cpusegregationcounterfactualoperation">CPU operation contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/landscape-ecology/segregation-counterfactual-stages/cpu-segregation-counterfactual-operation.ts"><code>computeSegregationCounterfactualOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUTwoGroupSegregationChangeOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/landscape-ecology#gputwogroupsegregationchangeoperation">GPU operation contract</a></td>
<td>—</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUContinuousSpatialSampleOperation</code>, <code>GPUContinuousSpatialSampleOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/point-process#continuous-line-and-area-survey-frames">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/point-process/cpu-continuous-spatial-sample-operation.ts"><code>computeContinuousSpatialSampleOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUContinuousSurveyResponseOperation</code>, <code>GPUContinuousSurveyResponseOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/point-process#gpucontinuoussurveyresponse">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/point-process/survey-response/cpu-continuous-survey-response-operation.ts"><code>computeContinuousSurveyResponseOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUSpatialBalancedSampleOperation</code>, <code>GPUSpatialBalancedSampleOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/point-process#spatial-probability-sampling">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/point-process/cpu-spatial-balanced-sample-operation.ts"><code>computeSpatialBalancedSampleOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUSpatialSampleLocalVarianceOperation</code>, <code>GPUSpatialSampleLocalVarianceOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/point-process#gpuspatialsamplelocalvariance">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/point-process/survey-sample/cpu-spatial-sample-local-variance-operation.ts"><code>computeSpatialSampleLocalVarianceOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUPointPatternEnvelopeOperation</code>, <code>GPUPointPatternEnvelopeOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/point-process#simulation-curves-and-global-tests">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/point-process/cpu-point-pattern-envelope-operation.ts"><code>computePointPatternEnvelopeOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUTrajectoryKalmanOperation</code>, <code>GPUTrajectoryKalmanOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/network-movement-coverage#bounded-network-optimization-and-trajectory-analysis">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/trajectory-estimation/cpu-trajectory-kalman-operation.ts"><code>computeTrajectoryKalmanOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUTrajectoryRestrictionOperation</code>, <code>GPUTrajectoryRestrictionOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/network-movement-coverage#bounded-network-optimization-and-trajectory-analysis">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/trajectory-restriction/cpu-trajectory-restriction-operation.ts"><code>computeTrajectoryRestrictionOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUSpatialCrossValidationOperation</code>, <code>GPUSpatialCrossValidationOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/coverage-statistics#weights-and-spatial-evaluation">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-validation/cpu-spatial-cross-validation-operation.ts"><code>computeSpatialCrossValidationOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUMultimodalAnalogueSearchOperation</code>, <code>GPUMultimodalAnalogueSearchOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#graph-and-cpu-forms-of-multimodal-analogue-search">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/analogue-search/cpu-multimodal-analogue-search-operation.ts"><code>computeMultimodalAnalogueSearchOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUNestedInterpolationValidationOperation</code>, <code>GPUNestedInterpolationValidationOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/spatial-validation-advanced#nested-variogram-and-bandwidth-selection">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-validation/cpu-nested-interpolation-validation-operation.ts"><code>computeNestedInterpolationValidationOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUSpatialInteractionOperation</code>, <code>GPUSpatialInteractionOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/coverage-statistics#calibrated-spatial-interaction">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-interaction/cpu-spatial-interaction-operation.ts"><code>computeSpatialInteractionOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUSphericalArcOverlayOperation</code>, <code>GPUSphericalArcOverlayOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/global-coordinates#general-spherical-topology">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/global-coordinates/cpu-spherical-arc-overlay-operation.ts"><code>computeSphericalArcOverlayOnCPU</code></a></td>
</tr>
</tbody>
</table>
<p>| <code>gpu-spatial-analysis</code> | <code>CPUSpatialPanelErrorMaximumLikelihoodOperation</code>, <code>GPUSpatialPanelErrorMaximumLikelihoodOperation</code> | <a href="/luma-contributors/docs/api/gpu-spatial-analysis/coverage-statistics#regimes-panels-and-sur">Domain contract</a> | <a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-regression/cpu-spatial-panel-error-maximum-likelihood-operation.ts"><code>computeSpatialPanelErrorMaximumLikelihoodOnCPU</code></a> |</p>
<h4 id="operation-forms-gpu-network">Operation forms: gpu-network</h4>
<p>Use the <a href="/luma-contributors/docs/api/operation-forms-and-cpu-twins#choosing-cpu-or-gpu">shared lifecycle</a> for transfers and execution. Each qualified row links its domain contract; array links open the exported function’s source signature and precision notes.</p>
<table>
<thead>
<tr>
<th>Entry</th>
<th>Exports</th>
<th>Reference</th>
<th>Pure CPU function</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>gpu-network</code></td>
<td><code>CPUNetworkTimeRoutingOperation</code>, <code>GPUNetworkTimeRoutingOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/network-movement-coverage#bounded-network-optimization-and-trajectory-analysis">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-network/network-optimization/cpu-network-time-routing-operation.ts"><code>computeNetworkTimeRoutingOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>CPUNetworkPointRoutingOperation</code>, <code>GPUNetworkPointRoutingOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/network-movement-coverage#bounded-network-optimization-and-trajectory-analysis">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-network/network-optimization/cpu-network-point-routing-operation.ts"><code>computeNetworkPointRoutingOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>CPUNetworkFlowOperation</code>, <code>GPUNetworkFlowOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/network-movement-coverage#bounded-network-optimization-and-trajectory-analysis">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-network/network-optimization/cpu-network-flow-operation.ts"><code>computeNetworkFlowOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>CPUNetworkCirculationOperation</code>, <code>GPUNetworkCirculationOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/network-movement-coverage#gpunetworkcirculation">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-network/network-optimization/network-circulation/cpu-network-circulation-operation.ts"><code>computeNetworkCirculationOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>CPUTrafficAssignmentOperation</code>, <code>GPUTrafficAssignmentOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/network-movement-coverage#gputrafficassignment">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-network/traffic-assignment/cpu-traffic-assignment-operation.ts"><code>computeTrafficAssignmentOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>CPUNetworkLouvainOperation</code>, <code>GPUNetworkLouvainOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/network-movement-coverage#gpunetworklouvain">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-network/network-optimization/cpu-network-louvain-operation.ts"><code>computeNetworkLouvainOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>CPUNetworkRationalAccessOperation</code>, <code>GPUNetworkRationalAccessOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/network-movement-coverage#bounded-network-optimization-and-trajectory-analysis">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-network/network-optimization/cpu-network-rational-access-operation.ts"><code>computeNetworkRationalAccessOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>CPUAlternativeRoutesOperation</code>, <code>GPUAlternativeRoutesOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/alternative-routes#alternative-routes">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-network/alternative-routes/cpu-alternative-routes-operation.ts"><code>computeAlternativeRoutesOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>CPURadiationFlowModelOperation</code>, <code>GPURadiationFlowModelOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/origin-destination-flow-models#gpuradiationflowmodel">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-network/flow-aggregation/cpu-radiation-flow-model-operation.ts"><code>computeRadiationFlowModelOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>CPUMapMatchingOperation</code>, <code>GPUMapMatchingOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/operators#gpumapmatching">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-network/map-matching/cpu-map-matching-operation.ts"><code>computeMapMatchingOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>CPUNetworkCostMatrixOperation</code>, <code>GPUNetworkCostMatrixOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/operators#gpunetworkcostmatrix">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-network/network-accessibility/cpu-network-cost-matrix-operation.ts"><code>computeNetworkCostMatrixOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>CPUNetworkStopTourOperation</code>, <code>GPUNetworkStopTourOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/operators#gpunetworkstoptour">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-network/stop-tour/cpu-network-stop-tour-operation.ts"><code>computeNetworkStopTourOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>CPUNetworkPathExtractionOperation</code>, <code>GPUNetworkPathExtractionOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/operators#gpunetworkpathextraction">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-network/network-analysis/cpu-network-path-extraction-operation.ts"><code>computeNetworkPathExtractionOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>CPUNetworkServiceAreasOperation</code>, <code>GPUNetworkServiceAreasOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/operators#gpunetworkserviceareas">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-network/network-analysis/cpu-network-service-areas-operation.ts"><code>computeNetworkServiceAreasOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>CPUNetworkCentralityOperation</code>, <code>GPUNetworkCentralityOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/operators#gpunetworkcentrality">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-network/network-centrality/cpu-network-centrality-operation.ts"><code>computeNetworkCentralityOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>CPUNetworkCostTableOperation</code>, <code>GPUNetworkCostTableOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/operators#gpunetworkcosttable">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-network/network-cost-table/cpu-network-cost-table-operation.ts"><code>computeNetworkCostTableOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>CPUNetworkReachabilityOperation</code>, <code>GPUNetworkReachabilityOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/operators#gpunetworkreachability">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-network/network-reachability/cpu-network-reachability-operation.ts"><code>computeNetworkReachabilityOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>CPUNetworkStructureOperation</code>, <code>GPUNetworkStructureOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/expansion#directed-components-and-undirected-resilience">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-network/network-structure/cpu-network-structure-operation.ts"><code>computeNetworkStructureOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>CPUNetworkTravelTimePercentilesOperation</code>, <code>GPUNetworkTravelTimePercentilesOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/network-time-geography#gpunetworktraveltimepercentiles">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-network/network-time-geography/cpu-network-travel-time-percentiles-operation.ts"><code>computeNetworkTravelTimePercentilesOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>GPUKShortestPathsOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/k-shortest-paths#gpukshortestpathsoperation">GPU operation contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-network/k-shortest-paths/cpu-k-shortest-paths-operation.ts"><code>computeKShortestPathsOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-network</code></td>
<td><code>CPUKShortestPathsOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/k-shortest-paths#cpukshortestpathsoperation-and-computekshortestpathsoncpu">CPU operation contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-network/k-shortest-paths/cpu-k-shortest-paths-operation.ts"><code>computeKShortestPathsOnCPU</code></a></td>
</tr>
</tbody>
</table>
<h4 id="operation-forms-gpu-terrain">Operation forms: gpu-terrain</h4>
<p>Use the <a href="/luma-contributors/docs/api/operation-forms-and-cpu-twins#choosing-cpu-or-gpu">shared lifecycle</a> for transfers and execution. Each qualified row links its domain contract; array links open the exported function’s source signature and precision notes.</p>
<table>
<thead>
<tr>
<th>Entry</th>
<th>Exports</th>
<th>Reference</th>
<th>Pure CPU function</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>gpu-terrain</code></td>
<td><code>CPUTerrainBranchingFlowOperation</code>, <code>GPUTerrainBranchingFlowOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-terrain/terrain-processing#branching-consumers">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-terrain/terrain-processing/cpu-terrain-branching-flow-operation.ts"><code>computeTerrainBranchingFlowOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-terrain</code></td>
<td><code>CPUTerrainBreachOperation</code>, <code>GPUTerrainBreachOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-terrain/terrain-processing#breaching-and-explicit-burning">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-terrain/terrain-processing/cpu-terrain-breach-operation.ts"><code>computeTerrainBreachOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-terrain</code></td>
<td><code>CPUTerrainCatchmentSummaryOperation</code>, <code>GPUTerrainCatchmentSummaryOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-terrain/terrain-processing#basin-summaries-and-profiles">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-terrain/terrain-processing/cpu-terrain-catchment-summary-operation.ts"><code>computeTerrainCatchmentSummaryOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-terrain</code></td>
<td><code>CPUTerrainDepressionHierarchyOperation</code>, <code>GPUTerrainDepressionHierarchyOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-terrain/terrain-processing#depression-hierarchy-and-stage-curves">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-terrain/terrain-processing/cpu-terrain-depression-hierarchy-operation.ts"><code>computeTerrainDepressionHierarchyOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-terrain</code></td>
<td><code>CPUTerrainFlowDistanceOperation</code>, <code>GPUTerrainFlowDistanceOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-terrain/terrain-processing#hydrology-path-classes">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-terrain/hydrology/cpu-terrain-flow-distance-operation.ts"><code>computeTerrainFlowDistanceOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-terrain</code></td>
<td><code>CPUTerrainStreamOrderOperation</code>, <code>GPUTerrainStreamOrderOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-terrain/operators#gputerrainstreamorder">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-terrain/hydrology/cpu-terrain-stream-order-operation.ts"><code>computeTerrainStreamOrderOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-terrain</code></td>
<td><code>CPUTerrainWatershedsOperation</code>, <code>GPUTerrainWatershedsOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-terrain/operators#gputerrainwatersheds">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-terrain/hydrology/cpu-terrain-watersheds-operation.ts"><code>computeTerrainWatershedsOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-terrain</code></td>
<td><code>CPUTerrainFlowOperation</code>, <code>GPUTerrainFlowOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-terrain/operators#gputerrainflow">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-terrain/hydrology/cpu-terrain-flow-operation.ts"><code>computeTerrainFlowOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-terrain</code></td>
<td><code>CPUProfilePeaksOperation</code>, <code>GPUProfilePeaksOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-terrain/operators#gpuprofilepeaks">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-terrain/terrain-features/cpu-profile-peaks-operation.ts"><code>computeProfilePeaksOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-terrain</code></td>
<td><code>CPUTerrainPeakProminenceOperation</code>, <code>GPUTerrainPeakProminenceOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-terrain/operators#gputerrainpeakprominence">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-terrain/terrain-features/cpu-terrain-peak-prominence-operation.ts"><code>computeTerrainPeakProminenceOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-terrain</code></td>
<td><code>CPUSolarPositionOperation</code>, <code>GPUSolarPositionOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-terrain/operators#gpusolarposition">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-terrain/terrain-illumination/cpu-solar-position-operation.ts"><code>computeSolarPositionOnCPU</code></a></td>
</tr>
</tbody>
</table>
<h4 id="operation-forms-dataframe-analysis">Operation forms: dataframe-analysis</h4>
<p>Use the <a href="/luma-contributors/docs/api/operation-forms-and-cpu-twins#choosing-cpu-or-gpu">shared lifecycle</a> for transfers and execution. Each qualified row links its domain contract; array links open the exported function’s source signature and precision notes.</p>
<table>
<thead>
<tr>
<th>Entry</th>
<th>Exports</th>
<th>Reference</th>
<th>Pure CPU function</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>dataframe-analysis</code></td>
<td><code>CPUClassBreaksOperation</code>, <code>GPUClassBreaksOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-dataframe-analysis#gpuclassbreaks">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/dataframe-analysis/column-classification/cpu-class-breaks-operation.ts"><code>computeClassBreaksOnCPU</code></a></td>
</tr>
<tr>
<td><code>dataframe-analysis</code></td>
<td><code>CPUColumnQuantilesOperation</code>, <code>GPUColumnQuantilesOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-dataframe-analysis#gpucolumnquantiles">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/dataframe-analysis/column-classification/cpu-column-quantiles-operation.ts"><code>computeColumnQuantilesOnCPU</code></a></td>
</tr>
<tr>
<td><code>dataframe-analysis</code></td>
<td><code>CPUInequalityOperation</code>, <code>GPUInequalityOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-dataframe-analysis#gpuinequality">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/dataframe-analysis/composite-indicators/cpu-inequality-operation.ts"><code>computeInequalityOnCPU</code></a></td>
</tr>
<tr>
<td><code>dataframe-analysis</code></td>
<td><code>CPUParetoRankingOperation</code>, <code>GPUParetoRankingOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-dataframe-analysis#gpuparetoranking">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/dataframe-analysis/pareto-ranking/cpu-pareto-ranking-operation.ts"><code>computeParetoRankingOnCPU</code></a></td>
</tr>
<tr>
<td><code>dataframe-analysis</code></td>
<td><code>CPUVariogramModelFitOperation</code>, <code>GPUVariogramModelFitOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-dataframe-analysis#gpuvariogrammodelfit">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/dataframe-analysis/pair-statistics/cpu-variogram-model-fit-operation.ts"><code>computeVariogramModelFitOnCPU</code></a></td>
</tr>
<tr>
<td><code>dataframe-analysis</code></td>
<td><code>CPURipleyEnvelopeOperation</code>, <code>GPURipleyEnvelopeOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-dataframe-analysis#gpuripleyenvelope">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/dataframe-analysis/pair-statistics/cpu-ripley-envelope-operation.ts"><code>computeRipleyEnvelopeOnCPU</code></a></td>
</tr>
<tr>
<td><code>dataframe-analysis</code></td>
<td><code>CPUSpaceTimeDiggleTestOperation</code>, <code>GPUSpaceTimeDiggleTestOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/space-time-density-and-k-function#diggle-test-of-space-time-interaction-gpuspacetimediggletest">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/dataframe-analysis/pair-statistics/cpu-space-time-diggle-test-operation.ts"><code>computeSpaceTimeDiggleTestOnCPU</code></a></td>
</tr>
<tr>
<td><code>dataframe-analysis</code></td>
<td><code>GPUCoregionalizationFitOperation</code></td>
<td><a href="/luma-contributors/docs/api/dataframe-analysis/coregionalization-fit#gpucoregionalizationfitoperation">GPU operation contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/dataframe-analysis/pair-statistics/cpu-coregionalization-fit-operation.ts"><code>computeCoregionalizationFitOnCPU</code></a></td>
</tr>
<tr>
<td><code>dataframe-analysis</code></td>
<td><code>CPUCoregionalizationFitOperation</code></td>
<td><a href="/luma-contributors/docs/api/dataframe-analysis/coregionalization-fit#cpucoregionalizationfitoperation-and-supplied-kriging-model">CPU operation contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/dataframe-analysis/pair-statistics/cpu-coregionalization-fit-operation.ts"><code>computeCoregionalizationFitOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUSpatialPanelErrorRandomEffectsMaximumLikelihoodOperation</code>, <code>GPUSpatialPanelErrorRandomEffectsMaximumLikelihoodOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-regression#gpuspatialpanelerrorrandomeffectsmaximumlikelihood">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-panel-error/cpu-spatial-panel-error-random-effects-maximum-likelihood-operation.ts"><code>computeSpatialPanelErrorRandomEffectsMaximumLikelihoodOnCPU</code></a></td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>CPUDynamicSpatialPanelRegressionOperation</code>, <code>GPUDynamicSpatialPanelRegressionOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-regression#gpudynamicspatialpanelregression">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/gpu-spatial-analysis/spatial-regression/dynamic-panel/cpu-dynamic-spatial-panel-regression-operation.ts"><code>computeDynamicSpatialPanelRegressionOnCPU</code></a></td>
</tr>
</tbody>
</table>
<h4 id="operation-forms-raster-analysis">Operation forms: raster-analysis</h4>
<p>Use the <a href="/luma-contributors/docs/api/operation-forms-and-cpu-twins#choosing-cpu-or-gpu">shared lifecycle</a> for transfers and execution. Each qualified row links its domain contract; array links open the exported function’s source signature and precision notes.</p>
<table>
<thead>
<tr>
<th>Entry</th>
<th>Exports</th>
<th>Reference</th>
<th>Pure CPU function</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>raster-analysis</code></td>
<td><code>CPUCostDistancePathOperation</code>, <code>GPUCostDistancePathOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpucostdistancepath">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/raster-analysis/cost-distance/cpu-cost-distance-path-operation.ts"><code>computeCostDistancePathOnCPU</code></a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>CPURasterWalkingCostOperation</code>, <code>GPURasterWalkingCostOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/expansion#gpurasterwalkingcost-georeference">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/raster-analysis/cost-distance/cpu-raster-walking-cost-operation.ts"><code>computeRasterWalkingCostOnCPU</code></a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>CPUCostDistanceOperation</code>, <code>GPUCostDistanceOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpucostdistance">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/raster-analysis/cost-distance/cpu-cost-distance-operation.ts"><code>computeCostDistanceOnCPU</code></a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPUMPPIControllerOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpumppicontrolleroperation">GPU operation contract</a></td>
<td>—</td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>CPUStreamlinesOperation</code>, <code>GPUStreamlinesOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpustreamlines">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/raster-analysis/flow-texture/cpu-streamlines-operation.ts"><code>computeStreamlinesOnCPU</code></a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>CPUIsolinesOperation</code>, <code>GPUIsolinesOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpuisolines">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/raster-analysis/isolines/cpu-isolines-operation.ts"><code>computeIsolinesOnCPU</code></a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>CPURasterFractionalZonalDistributionOperation</code>, <code>GPURasterFractionalZonalDistributionOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/fractional-zonal-distribution#gpurasterfractionalzonaldistribution">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/raster-analysis/raster-zonal-statistics/cpu-raster-fractional-zonal-distribution-operation.ts"><code>computeRasterFractionalZonalDistributionOnCPU</code></a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>CPURasterFractionalZonalStatisticsOperation</code>, <code>GPURasterFractionalZonalStatisticsOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/expansion#operations-and-contracts">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/raster-analysis/raster-zonal-statistics/cpu-raster-fractional-zonal-statistics-operation.ts"><code>computeRasterFractionalZonalStatisticsOnCPU</code></a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>CPURasterRegionGraphOperation</code>, <code>GPURasterRegionGraphOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/remote-sensing#region-adjacency-and-merging-rs08">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/raster-analysis/remote-sensing/cpu-raster-region-graph-operation.ts"><code>computeRasterRegionGraphOnCPU</code></a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>CPURPCGeographicToPixelOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/remote-sensing#cpurpcgeographictopixeloperation">CPU operation contract</a></td>
<td>—</td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>CPURPCPixelToGeographicOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/remote-sensing#cpurpcpixeltogeographicoperation">CPU operation contract</a></td>
<td>—</td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>CPUInstanceDeduplicationOperation</code>, <code>GPUInstanceDeduplicationOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/raster-patches#gpuinstancededuplication">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/raster-analysis/instance-deduplication/cpu-instance-deduplication-operation.ts"><code>computeBoxInstanceDeduplicationOnCPU</code></a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>CPURasterGeometricMedianCompositeOperation</code>, <code>GPURasterGeometricMedianCompositeOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/raster-time-series#gpurastergeometricmediancomposite">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/raster-analysis/raster-time-series/cpu-raster-geometric-median-composite-operation.ts"><code>computeRasterGeometricMedianCompositeOnCPU</code></a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>CPURasterMedoidCompositeOperation</code>, <code>GPURasterMedoidCompositeOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/raster-time-series#gpurastermedoidcomposite">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/raster-analysis/raster-time-series/cpu-raster-medoid-composite-operation.ts"><code>computeRasterMedoidCompositeOnCPU</code></a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>CPURasterWatershedSegmentationOperation</code>, <code>GPURasterWatershedSegmentationOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/expansion#watershed-methods">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/raster-analysis/raster-watershed/cpu-raster-watershed-segmentation-operation.ts"><code>computeRasterWatershedSegmentationOnCPU</code></a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterReconstructionOperation</code>, <code>CPURasterReconstructionOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/expansion#operations-and-contracts">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/raster-analysis/raster-morphology/cpu-raster-reconstruction-operation.ts"><code>computeRasterReconstructionOnCPU</code></a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterFillHolesOperation</code>, <code>CPURasterFillHolesOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/expansion#operations-and-contracts">Domain contract</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/raster-analysis/raster-morphology/cpu-raster-fill-holes-operation.ts"><code>computeRasterFillHolesOnCPU</code></a></td>
</tr>
<tr>
<td><code>raster-analysis</code></td>
<td><code>GPURasterEmbeddingChangeClassifierOperation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/raster-embeddings#gpurasterembeddingchangeclassifieroperation">Domain contract</a></td>
<td></td>
</tr>
</tbody>
</table>
<h4 id="operation-forms-pointcloud-analysis">Operation forms: pointcloud-analysis</h4>
<table>
<thead>
<tr>
<th>Entry</th>
<th>Exports</th>
<th>Reference</th>
<th>Pure CPU function</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>pointcloud-analysis</code></td>
<td><code>GPUPointCloudPlaneSegmentationOperation</code></td>
<td><a href="/luma-contributors/docs/api/pointcloud-analysis#gpupointcloudplanesegmentationoperation">GPU operation contract</a></td>
<td>—</td>
</tr>
<tr>
<td><code>pointcloud-analysis</code></td>
<td><code>GPUPointCloudSurfacesOperation</code></td>
<td><a href="/luma-contributors/docs/api/pointcloud-analysis#gpupointcloudsurfacesoperation">Domain contract</a></td>
<td></td>
</tr>
</tbody>
</table>
<h4 id="operation-forms-geospatial-analysis">Operation forms: geospatial-analysis</h4>
<table>
<thead>
<tr>
<th>Entry</th>
<th>Exports</th>
<th>Reference</th>
<th>Pure CPU function</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>geospatial-analysis</code></td>
<td><code>CPUS2CoveringMinimizationOperation</code></td>
<td><a href="/luma-contributors/docs/api/geospatial#cpus2coveringminimizationoperation">CPU inputs, outputs and limits</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/geospatial-analysis/s2-adaptive/cpu-s2-covering-minimization-operation.ts"><code>computeS2CoveringMinimizationOnCPU</code></a></td>
</tr>
<tr>
<td><code>geospatial-analysis</code></td>
<td><code>GPUS2CoveringMinimizationOperation</code></td>
<td><a href="/luma-contributors/docs/api/geospatial#gpus2coveringminimizationoperation">Named graph values</a></td>
<td><a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/src/geospatial-analysis/s2-adaptive/cpu-s2-covering-minimization-operation.ts"><code>computeS2CoveringMinimizationOnCPU</code></a></td>
</tr>
</tbody>
</table>
<h2 id="find-an-operation">Find an operation</h2>
<p>Start with <a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators">Selected spatial operator families</a> for a short
overview, the <a href="/luma-contributors/docs/api/gpu-spatial-analysis-cross-reference">tool cross-reference</a> for GIS names,
or the complete <a href="#spatial-export-index">spatial export index by domain</a>.
The selected family table is not the complete export inventory.</p>
<h3 id="choose-by-question">Choose by question</h3>
<p>Every spatial identity below is imported from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>.
Other owners are printed explicitly. Choose the row matching your inputs and desired result.</p>
<table>
<thead>
<tr>
<th>Question</th>
<th>Qualified export and decision</th>
<th>Contract</th>
</tr>
</thead>
<tbody>
<tr>
<td>Which points fall in which polygon?</td>
<td><code>GPUPointInPolygonJoin</code> chooses one owning polygon per point; <code>GPUSpatialPredicateJoin</code> with <code>predicate: 'coveredBy'</code> returns every boundary-inclusive pair.</td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis-cross-reference#all-matches-or-one-coverage-zone">Read contract</a></td>
</tr>
<tr>
<td>Drive-time areas?</td>
<td><code>@luma-contributors/analysis/gpu-network</code>: <code>GPUNetworkIsochrones</code> starts from road travel costs; independent point snapping is a separate input step.</td>
<td><a href="/luma-contributors/docs/api/gpu-network/operators#gpunetworkisochrones">Read contract</a></td>
</tr>
<tr>
<td>Hot spots over time?</td>
<td><code>GPUEmergingHotSpots</code> consumes an existing time cube; <code>addSpaceTimeHotSpotsRecipe</code> constructs the cube first.</td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpuemerginghotspots">Read contract</a></td>
</tr>
<tr>
<td>Smooth rates for small populations?</td>
<td><code>GPUEmpiricalBayesRates({clampPriorVariance: false})</code> pools all rows for PySAL parity; read <code>output.smoothedRates</code>. <code>GPUSpatialEmpiricalBayesRates</code> uses neighborhoods; the spatial form always clamps its local prior variance and has no such option.</td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpuempiricalbayesrates">Read contract</a></td>
</tr>
<tr>
<td>Viewshed?</td>
<td><code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUTerrainViewshed</code> handles one observer; cumulative visibility combines observers.</td>
<td><a href="/luma-contributors/docs/api/gpu-terrain/operators#gputerrainviewshed">Read contract</a></td>
</tr>
<tr>
<td>Fill holes in a raster?</td>
<td><code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterFillHoles</code> fills enclosed binary background; <code>GPURasterFillNoData</code> interpolates missing measurements.</td>
<td><a href="/luma-contributors/docs/api/gpu-raster/expansion#operations-and-contracts">Read contract</a></td>
</tr>
<tr>
<td>Analyze a Gaussian splat scene?</td>
<td><code>@luma-contributors/analysis/splat-analysis</code> measures depth, elevation, visibility and Gaussian shape and extracts geometry from decoded 3D splats.</td>
<td><a href="/luma-contributors/docs/api/splat-analysis">Read contract</a></td>
</tr>
<tr>
<td>Extract point-cloud ground?</td>
<td><code>@luma-contributors/analysis/pointcloud-analysis</code>: compare <code>GPUPointCloudGround</code> with morphological <code>GPUPointCloudSMRF</code>; retain neighborhood loss status.</td>
<td><a href="/luma-contributors/docs/api/pointcloud-analysis">Read contract</a></td>
</tr>
<tr>
<td>Filter outliers across point-cloud partitions?</td>
<td><code>@luma-contributors/analysis/pointcloud-analysis</code> pools owned-row moments once and broadcasts the same cutoff and support certificate to every <code>GPUPointCloudStatisticalFilter</code>.</td>
<td><a href="/luma-contributors/docs/api/pointcloud-analysis#partitioned-statistical-outlier-filtering">Read contract</a></td>
</tr>
<tr>
<td>Snap GPS traces to roads?</td>
<td><code>@luma-contributors/analysis/gpu-network</code>: <code>GPUMapMatching</code> uses ordered tracks; <code>GPUNetworkSnapping</code> locates independent points.</td>
<td><a href="/luma-contributors/docs/api/gpu-network/operators#gpumapmatching">Read contract</a></td>
</tr>
<tr>
<td>Where has vegetation declined?</td>
<td><code>@luma.gl/graph/gpu-raster</code>: <code>GPURasterNDVI</code> is an upstream image index. Use temporal change monitoring for a trend; one index image does not establish decline.</td>
<td><a href="/luma-contributors/docs/api/gpu-raster/raster-change-monitoring">Read contract</a></td>
</tr>
<tr>
<td>How high above drainage?</td>
<td><code>@luma-contributors/analysis/gpu-terrain</code>: <code>GPUTerrainHeightAboveDrainage</code> follows downstream flow, rather than Euclidean nearest-stream distance.</td>
<td><a href="/luma-contributors/docs/api/gpu-terrain/height-above-drainage">Read contract</a></td>
</tr>
<tr>
<td>Find an alternative route?</td>
<td><code>@luma-contributors/analysis/gpu-network</code>: <code>GPUAlternativeRoutes</code> returns edge-distinct simple paths; inspect <code>complete</code> and distinguish explicit budgets from omitted CPU budgets.</td>
<td><a href="/luma-contributors/docs/api/gpu-network/alternative-routes">Read contract</a></td>
</tr>
<tr>
<td>Compare two tracks?</td>
<td><code>GPUTrackSimilarity</code> measures supplied pairs; <code>GPUTrackSimilaritySearch</code> searches candidate tracks with pruning.</td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/track-similarity-measures#lower-bounds-and-pruned-search">Read contract</a></td>
</tr>
<tr>
<td>Find a change point?</td>
<td><code>GPUPettittTest</code> tests a single change; <code>GPULocationChangePoints</code> partitions each location series into multiple segments.</td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/change-points-and-expectation-based-scan#pettitt-test-gpupettitttest">Read contract</a></td>
</tr>
<tr>
<td>Summarize land cover by polygon?</td>
<td><code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterFractionalCategoricalStatistics</code> distinguishes observed class area from missing area.</td>
<td><a href="/luma-contributors/docs/api/gpu-raster/fractional-categorical-statistics">Read contract</a></td>
</tr>
<tr>
<td>Find similar pixels?</td>
<td><code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterEmbeddingNearestPixels</code> searches embedding vectors and reports missing matches.</td>
<td><a href="/luma-contributors/docs/api/gpu-raster/raster-embeddings">Read contract</a></td>
</tr>
</tbody>
</table>
<h3 id="spatial-export-index">Spatial export index</h3>
<p>Browse spatial contributors and recipes by the domain of their primary catalog capability.
Each row gives the entry point, contract and input or calculation that distinguishes the export.
The tables are checked against the public spatial barrel. Graph operation wrappers appear in
the operation forms reference above.</p>
<h4 id="density-and-interpolation">Density and interpolation</h4>
<table>
<thead>
<tr>
<th>Entry</th>
<th>Exports</th>
<th>Reference</th>
<th>Input or calculation</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUAdaptiveBandwidthKernelDensity</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/colocation-category-dependence-adaptive-density#gpuadaptivebandwidthkerneldensity">Contract</a></td>
<td>Adaptive-bandwidth (variable-kernel) density estimate on a raster: the bandwidth of each point is wider where the data are sparse and narrower where they are dense.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUAreaOfApplicability</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/spatial-validation-advanced#area-of-applicability">Contract</a></td>
<td>Dissimilarity index and area of applicability (Meyer and Pebesma 2021, "Predicting into unknown space? Estimating the area of applicability of spatial prediction models", Methods in Ecology and Evolution 12(9); definition of the R package CAST 1.2.0).</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUConditionalGaussianSimulation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/interpolation-expansion#gpuconditionalgaussiansimulation-conditional-gaussian-simulation">Contract</a></td>
<td>Exact dense conditioning for at most 4096 observation and query rows combined.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUConformalPredictionIntervals</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/spatial-validation-advanced#gpuconformalpredictionintervals">Contract</a></td>
<td>Split-conformal and CV+ prediction intervals (Vovk et al.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUEnsembleScores</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/scoring-rules#gpuensemblescores">Contract</a></td>
<td>Proper scoring rules of an ensemble forecast (for example conditional simulations) against an observed field: the continuous ranked probability score per site, the energy score and the variogram score of the whole field.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUFocalStatistics</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpufocalstatistics">Contract</a></td>
<td>Computes moving-window statistics over a float32 raster: mean, sum, min, max, range, population standard deviation, and the count of valid cells.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUGaussianPredictiveScores</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/scoring-rules#gpugaussianpredictivescores">Contract</a></td>
<td>Gaussian predictive scores with required CRPS and optional negative log density, threshold-event Brier score and central prediction-interval score.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUGaussianRandomField</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/gaussian-random-field#gpugaussianrandomfield">Contract</a></td>
<td>Stationary isotropic Gaussian fields in a native planar frame, without CPU readback.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUGeoConformalPredictionIntervals</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/spatial-validation-advanced#gpugeoconformalpredictionintervals">Contract</a></td>
<td>Spatially weighted (localized) split-conformal intervals, the GeoConformal prediction of Lou, Luo and Meng (2024) built on weighted conformal prediction (Tibshirani, Barber, Candes and Ramdas 2019).</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUIndicatorKriging</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-density#gpuindicatorkriging">Contract</a></td>
<td>Ordinary local indicator kriging for declared planar thresholds, with raw and bounded isotonic cumulative estimates and per-lane validity.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUInverseDistanceWeighting</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-density#gpuinversedistanceweighting">Contract</a></td>
<td>Interpolates scattered samples onto a raster with inverse distance weighting, <code>w = 1 / d^p</code> (Shepard 1968), or with the optional <code>'modified-shepard'</code> taper <code>w = ((R - d)+ / (R d))^p</code> (Franke and Nielson 1980), where <code>R</code> is the search radius.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUKernelDensity</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-density#gpukerneldensity">Contract</a></td>
<td>Planar kernel density estimate on a raster, with the bandwidth in ground units.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUKriging</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-density#gpukriging">Contract</a></td>
<td>Local ordinary kriging on a raster: for every output cell the <code>k</code> nearest samples within the search radius form a <code>(k + 1) x (k + 1)</code> ordinary kriging system under a fitted variogram model, solved in the invocation by Gaussian elimination with partial pivoting (Cressie 1993, eq. 3.2.12 to 3.2.16).</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUKrigingMutualInformation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-density#gpukrigingmutualinformation">Contract</a></td>
<td>Scores prospective measurements in nats and greedily selects sites by conditional Gaussian mutual information with latent prediction targets.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUKrigingVarianceReduction</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-density#gpukrigingvariancereduction">Contract</a></td>
<td>Scores prospective measurement sites by the reduction in summed latent simple-kriging variance and greedily selects a budgeted sequence.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPULineDensity</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-density#gpulinedensity">Contract</a></td>
<td>Line length per grid cell, and that length divided by the cell area (QGIS "Sum line lengths" per grid cell, PostGIS <code>ST_Length(ST_Intersection(line, cell))</code> summed). This is not the QGIS or ArcGIS "Line density" tool, which spreads each line over a circular search radius.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPULineLengthPerPolygon</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpulinelengthperpolygon">Contract</a></td>
<td>Total line length inside each polygon (QGIS "Sum line lengths", PostGIS <code>sum(ST_Length(ST_Intersection(line, polygon)))</code> per polygon), optionally weighted by a per-line value, plus the number of segments that contribute.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPULocalKriging</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-density#gpulocalkriging">Contract</a></td>
<td>Local covariance kriging with equilibrated partial-pivot bounded solves.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPULocalRBF</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/interpolation-expansion#gpulocalrbf-local-radial-basis-interpolation">Contract</a></td>
<td>One GPU augmented kernel/polynomial solve per query.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUGlobalRBF</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/interpolation-expansion#gpuglobalrbf-global-radial-basis-interpolation">Contract</a></td>
<td>1024 allocated samples and 128 PCG iterations. Iteration-limited fits publish the last iterate.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUGlobalKriging</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/interpolation-expansion#gpuglobalkriging-indexed-global-covariance-kriging">Contract</a></td>
<td>Indexed planar spherical covariance with a supplied or fitted constant mean, up to 2,048 sample rows, 4,096 query rows, 131,072 directed candidates per relation and 128 PCG iterations per solve.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUNaturalNeighbor</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/interpolation-expansion#gpunaturalneighbor-natural-neighbors">Contract</a></td>
<td>Computes true stolen-Voronoi-area coordinates, independently of triangulation implementation.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUTINGrid</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/interpolation-expansion#gputingrid">Contract</a></td>
<td>Samples a resident planar Delaunay TIN into a row-major raster band with a hull validity mask and scalar loss status.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUPointDensity</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-density#gpupointdensity">Contract</a></td>
<td>Bins points into a square or hexagonal grid and writes per-cell count, sum, mean, a heatmap field, its extent and histogram, and an optional <code>r32float</code> texture, all on the GPU.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUProgressiveDensity</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-density#gpuprogressivedensity">Contract</a></td>
<td>Refines cellwise census bounds for rectangular counts and bounded integer sums using the declared unseen rows and per-row cap.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSinkhornDivergence</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/sinkhorn-divergence#gpusinkhorndivergence">Contract</a></td>
<td>Sinkhorn divergence between two spatial distributions on the same grid (Genevay et al.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpaceTimeKernelDensity</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/space-time-density-and-k-function#space-time-kernel-density-gpuspacetimekerneldensity">Contract</a></td>
<td>Space-time kernel density on a voxel cube with a fixed product kernel (sparr 2.3-16 <code>spattemp.density</code>, Fernando and Hazelton 2014; fixed bandwidths).</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpaceTimeKriging</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-density#gpuspacetimekriging">Contract</a></td>
<td>Local space-time kriging with one neighbor search per query, over a per-frame covariance from <code>SpaceTimeVariogramModel</code> (the gstat definitions, plus Gneiting).</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpaceTimeRelativeRisk</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/space-time-density-and-k-function#space-time-relative-risk-gpuspacetimerelativerisk">Contract</a></td>
<td>Compares case and control space-time kernel densities on shared windows, bandwidths and grid support. Probability normalization compares relative distributions; intensity normalization retains population mass.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUStudyWindowPreparation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-density#gpustudywindowpreparation">Contract</a></td>
<td>Prepares one polygon or multipolygon study window: oriented edges with the interior on the left, area, perimeter, finite-vertex bounds, edge slabs and a compact row-major sampling grid. Consumers accept this handle as <code>studyWindow</code>; add it to their graph first.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUVecchiaFisherScoring</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/vecchia-likelihood#gpuvecchiafisherscoring">Contract</a></td>
<td>One Fisher scoring evaluation of a Vecchia likelihood (Guinness 2019): the log-likelihood, its score with respect to <code>theta = (log sill, log effective range, log nugget)</code> and the expected information.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUVecchiaLogLikelihood</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/vecchia-likelihood#gpuvecchialoglikelihood">Contract</a></td>
<td>Log-likelihood of a zero-mean Gaussian process under the Vecchia approximation (Vecchia 1988; Datta et al. 2016): <code>log L = sum_i -1/2 [log 2 pi + log d_i + r_i^2 / d_i]</code>, where <code>d_i</code> and the mean of <code>r_i = y_i - mean_i</code> are the kriging conditional variance and mean of site <code>i</code> given its earlier conditioning set.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUVecchiaSpaceTimeLogLikelihood</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/vecchia-likelihood#gpuvecchiaspacetimeloglikelihood">Contract</a></td>
<td>Space-time Vecchia log-likelihood over caller-ordered conditioning sets, with the per-frame <code>SpaceTimeVariogramModel</code> covariance of <code>GPUSpaceTimeKriging</code>.</td>
</tr>
</tbody>
</table>
<h4 id="discrete-global-grids">Discrete global grids</h4>
<table>
<thead>
<tr>
<th>Entry</th>
<th>Exports</th>
<th>Reference</th>
<th>Input or calculation</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUCellAggregation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-cells#gpucellaggregation-gpucellrollup-gpucellpyramid-and-gpucelllevelselection">Contract</a></td>
<td>Bins rows into discrete global grid cells and aggregates them per cell into a compact, sorted, capacity-bounded cell table.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUCellCompaction</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-cells#gpucelltopology-and-gpucellcompaction">Contract</a></td>
<td>Compacts a cell set into its minimal mixed-resolution cover, or expands a mixed-resolution set to one resolution (Quadbin, H3 and S2).</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUCellCover</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-cells#gpucellcover">Contract</a></td>
<td>Polyfills polygon features with Quadbin, H3 or S2 cells.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUCellGeometry</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-cells#gpupointtocell-and-gpucellgeometry">Contract</a></td>
<td>Decodes 64-bit cell keys to centers and boundary polygons in longitude/latitude degrees.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUCellGridPath</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-cells#gpucellgridpath-and-gpucellmeasures">Contract</a></td>
<td>Grid distances and paths for H3, Quadbin and S2 cell pairs.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUCellLevelSelection</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-cells#gpucellaggregation-gpucellrollup-gpucellpyramid-and-gpucelllevelselection">Contract</a></td>
<td>Publishes the active pyramid level's count, first row and indirect draw arguments from a per-frame level index, so a layer switches levels by rewriting one <code>uint32</code> without rebuilding or re-running the pyramid. Put it in a small per-frame graph next to the draw.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUCellMeasures</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-cells#gpucellgridpath-and-gpucellmeasures">Contract</a></td>
<td>Spherical area, perimeter, edge lengths and pentagon flag of H3, S2 and Quadbin cells.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUCellPyramid</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-cells#gpucellaggregation-gpucellrollup-gpucellpyramid-and-gpucelllevelselection">Contract</a></td>
<td>Builds a zoom pyramid of cell tables: aggregates rows once at the finest level, then rolls each level up into the next coarser one without re-reading the rows. Accepts chunked input rows with matching chunk boundaries, as documented by ; level tables remain single packed outputs.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUCellRollup</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-cells#gpucellaggregation-gpucellrollup-gpucellpyramid-and-gpucelllevelselection">Contract</a></td>
<td>Rolls a sorted cell table up to a coarser resolution without re-reading the source rows.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUCellSetOutline</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-cells#gpucellsetoutline">Contract</a></td>
<td>Boundary edges of a set of H3, S2 or Quadbin cells, the <code>cellsToMultiPolygon</code> outline without ring assembly.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUCellTableCompare</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-cells#gpucelltablecompare">Contract</a></td>
<td>Outer-join diff of two sorted cell tables (period-over-period or A-versus-B compare maps).</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUCellTopology</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-cells#gpucelltopology-and-gpucellcompaction">Contract</a></td>
<td>Per-cell fixed fan-out topology of Quadbin, H3 and S2 cells: <code>gridDisk</code>, <code>gridDiskDistances</code>, <code>gridRing</code>, <code>cellToParent</code> and <code>cellToChildren</code>.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUCellWeights</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-weights#gpucellweights">Contract</a></td>
<td>Builds induced H3 disk adjacency with shared CSR for spatial weights and unit-hop routing.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUH3CellIdentities</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-cells#cell-system-support">Contract</a></td>
<td>Exact integer H3 directed edge and canonical vertex identities, including pentagons and faces.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUH3ToRaster</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-cells#gpuh3toraster">Contract</a></td>
<td>Burns intensive values and original H3 row ownership at target pixel centers in a shared projected CRS.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUHealpixCellAggregation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/healpix-cells-dggs-json#aggregation-gpuhealpixcellaggregation">Contract</a></td>
<td>Aggregates points that <code>GPUHealpixPointToCell</code> keyed into HEALPix cells: the distinct cells in key order with <code>rowCount</code> and optional <code>sum</code>, <code>minimum</code> and <code>maximum</code> of <code>values</code> per cell.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUHealpixPointToCell</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/healpix-cells-dggs-json#point-to-cell-gpuhealpixpointtocell">Contract</a></td>
<td>Converts longitude/latitude points to HEALPix nested cell keys (RTS-08), one row per row, with the same output layout as <code>GPUPointToCell</code> (little-endian <code>(low, high)</code> words and an optional validity flag; masked and non-finite rows get the zero key).</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUPointToCell</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-cells#gpupointtocell-and-gpucellgeometry">Contract</a></td>
<td>Converts longitude/latitude points to 64-bit discrete global grid cell keys, one row per row.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPURasterToH3</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-cells#gpurastertoh3">Contract</a></td>
<td>Publishes projected fractional means and support areas or designated center samples in original H3 row order.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUS2CapCovering</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/global-coordinates#s2-identity-measurement-and-covers">Contract</a></td>
<td>Bounded uniform-level spherical-cap covering. The <code>'uniform'</code> enumeration is the reference tier for levels up to 8; <code>refinement: 'level-synchronous'</code> refines from the six face cells and is parallel over frontier cells. No host readback or hidden refinement scheduler.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUS2CellHierarchy</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/global-coordinates#s2-identity-measurement-and-covers">Contract</a></td>
<td>Exact S2 integer hierarchy at all 31 levels, including mixed-level input batches.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUS2CellMeasures</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/global-coordinates#s2-identity-measurement-and-covers">Contract</a></td>
<td>S2 spherical cell measurements at levels 0–30 using cancellation-free local increments. Per-frame: cells contents. Compile-time: precision, row count and view layouts. With precision 'double-single', uses the published double-single module for projection and local increments.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUS2PolygonCovering</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/global-coordinates#adaptive-polygon-covers">Contract</a></td>
<td>Adaptive mixed-level S2 interior/exterior cover of one polygon, in a bounded GPU traversal.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSphericalArcOverlay</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/global-coordinates#general-spherical-topology">Contract</a></td>
<td>Bounded reference spherical arc arrangement and ring assembly, including non-hemisphere regions.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSphericalConvexContains</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/global-coordinates#convex-spherical-geometry-and-overlap-weights">Contract</a></td>
<td>Convex spherical containment with explicit boundary and complement semantics.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSphericalConvexIntersection</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/global-coordinates#convex-spherical-geometry-and-overlap-weights">Contract</a></td>
<td>Intersection of paired convex spherical polygons contained strictly in an open hemisphere.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSphericalPolygonContains</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/global-coordinates#general-spherical-topology">Contract</a></td>
<td>Nonconvex spherical winding containment with holes and explicit complementary-region semantics.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSphericalPolygonOverlay</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/global-coordinates#general-spherical-topology">Contract</a></td>
<td>General nonconvex shell/hole Boolean overlay in a supplied spherical hemisphere chart.</td>
</tr>
</tbody>
</table>
<h4 id="geometry">Geometry</h4>
<table>
<thead>
<tr>
<th>Entry</th>
<th>Exports</th>
<th>Reference</th>
<th>Input or calculation</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUAbsolutePoseConsensus</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpuabsoluteposeconsensus">Contract</a></td>
<td>Fits a world-to-camera pose or a rigid transform from paired observations with outliers.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUAffineTransform</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpuaffinetransform-gpugeometryorientation-and-gpugeometrycleanup">Contract</a></td>
<td>Applies 2D affine transforms to many features at once on the GPU (<code>shapely.affinity.affine_transform</code>, <code>translate</code>, <code>scale</code>, <code>rotate</code>, <code>skew</code>; PostGIS <code>ST_Affine</code>, <code>ST_Translate</code>, <code>ST_Scale</code>, <code>ST_Rotate</code>).</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUAntimeridianLineCut</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-lines#gpuantimeridianlinecut">Contract</a></td>
<td>Cuts packed longitude/latitude lines at the antimeridian and preserves input line rows.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUBinaryExtentAgreement</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpubinaryextentagreement">Contract</a></td>
<td>Computes critical success index and frequency bias for a selected class from four certified binary confusion cells.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUCanonicalGeometryEquality</code></td>
<td><a href="/luma-contributors/docs/api/gpu-geometry-refinement#gpu-geometry-refinement">Contract</a></td>
<td>Structural equality of normalized geometry trees, including nested empty collections.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUCanonicalPolygonEquality</code></td>
<td><a href="/luma-contributors/docs/api/gpu-geometry-refinement#gpu-geometry-refinement">Contract</a></td>
<td>Structural coordinate equality for GPUNormalizePolygons outputs, without hashing.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUCartogramQualityReport</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/gpu-cartogram-quality-report#gpucartogramqualityreport">Contract</a></td>
<td>Reports area, shape and position errors and transverse crossings for paired planar regions.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUConcaveHull</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/expansion#operations-and-contracts">Contract</a></td>
<td>Planar alpha-complex hull: retain triangles whose circumradius does not exceed the requested radius, then expose their oriented boundary.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUConstrainedDelaunayTriangulation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/expansion#operations-and-contracts">Contract</a></td>
<td>Triangulates polygon shells/holes, then performs bounded Lawson flips of shared interior edges.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUConvexStraightSkeleton</code></td>
<td><a href="/luma-contributors/docs/api/gpu-geometry-refinement#gpu-geometry-refinement">Contract</a></td>
<td>Vector wavefront prototype for independent strictly convex polygons.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUDelaunayTessellation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpudelaunaytessellation-and-gpuvoronoidiagram">Contract</a></td>
<td>Builds a planar Delaunay triangulation on the GPU by parallel insertion and flipping.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUDorlingCartogram</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/gpu-dorling-cartogram#gpudorlingcartogram">Contract</a></td>
<td>Planar Dorling circle relaxation, indexed by default above the named cut-over.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUFeatureConflation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpufeatureconflation">Contract</a></td>
<td>Scores planar polygon candidates, selects mutual-best matches, and reports changes and overlap components on both sides.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUFeatureDisplacement</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpufeaturedisplacement">Contract</a></td>
<td>Separates conflicting planar point symbols within a per-feature movement cap and reports unresolved pairs.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUFiniteSizeLyapunovExponent</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/finite-size-lyapunov#gpufinitesizelyapunovexponent">Contract</a></td>
<td>Measures first-passage separation rates at a prescribed scale for planar seeds.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUFlowCartogram</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/gpu-flow-cartogram#gpuflowcartogram">Contract</a></td>
<td>Shared planar flow that deforms polygon areas toward target weights and publishes raster displacement.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUFootprintRegularization</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpufootprintregularization">Contract</a></td>
<td>Squares near-orthogonal planar footprints within caller tolerances and keeps rejected geometry and source IDs.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUTransportMorph</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/sinkhorn-divergence#gputransportmorph">Contract</a></td>
<td>Displaces weighted points or raster mass along a transport coupling and publishes barycentric maps and mass diagnostics.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUDotDensity</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-density#gpudotdensity-and-gpurandompointsinpolygon">Contract</a></td>
<td>Dasymetric dot-density map: places <code>value * dotsPerUnit</code> random dots inside each polygon, per category, without flicker when the dot value changes with zoom.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUGeodesicDestination</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/geodesic-precision#gpugeodesicdestination">Contract</a></td>
<td>Destination points from origins, bearings and distances (turf <code>destination</code>, PostGIS <code>ST_Project</code>), for example range rings, sector wedges or projected vessel positions.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUGeodesicPairs</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/geodesic-precision#gpugeodesicpairs">Contract</a></td>
<td>Geodesic distance, initial and final bearing, and midpoint between many origin/target pairs (turf <code>distance</code>, <code>bearing</code>, <code>midpoint</code>; PostGIS <code>ST_Distance(geography)</code>, <code>ST_Azimuth</code>).</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUGeographicDistribution</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpugeographicdistribution">Contract</a></td>
<td>Geographic distribution statistics (the ArcGIS "Measuring Geographic Distributions" family) for planar points, per group or per masked selection, deterministic on the GPU.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUGeometryCleanup</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpuaffinetransform-gpugeometryorientation-and-gpugeometrycleanup">Contract</a></td>
<td>Snaps coordinates to a grid and removes repeated line or polygon vertices on the GPU (<code>shapely.set_precision(mode='pointwise')</code>, <code>shapely.remove_repeated_points</code>, PostGIS <code>ST_SnapToGrid</code>, <code>ST_RemoveRepeatedPoints</code>).</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUGeometryMeasures</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-lines#gpugeometrymeasures-gpugeodesicpairs-and-gpugeodesicdestination">Contract</a></td>
<td>Measures each line or polygon feature, optionally grouped: length or perimeter, area, centroid, bounds and vertex count. Choose the spatial context and coordinate model before interpreting units.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUGeometryOrientation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpuaffinetransform-gpugeometryorientation-and-gpugeometrycleanup">Contract</a></td>
<td>Reverses rings or orients polygons on the GPU (<code>shapely.reverse</code>, <code>shapely.orient_polygons</code>, PostGIS <code>ST_Reverse</code>, <code>ST_ForcePolygonCW</code>, <code>ST_ForcePolygonCCW</code>).</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUGeometryQuantization</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpugeometryquantization">Contract</a></td>
<td>Compresses and decodes planar geometry at multiple levels and measures boundary, area and length error.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUGreatCircleArcs</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-lines#gpulinesegmentize-gpugreatcirclearcs-gpulinesmooth-and-gpulinechunk">Contract</a></td>
<td>Tessellates great-circle arcs between many origin/destination pairs on the GPU (turf <code>greatCircle</code>, the CPU step behind flow maps drawn with <code>PathLayer</code>).</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUGridGenerator</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpugridgenerator">Contract</a></td>
<td>Generates square, hexagon, triangle and point grids from an origin and a cell size (turf <code>squareGrid</code>, <code>hexGrid</code>, <code>triangleGrid</code>, <code>pointGrid</code>; QGIS "Create grid"; GeoPandas <code>make_grid</code>), the "fishnet then join" half of areal aggregation.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUGroupConcaveHull</code></td>
<td><a href="/luma-contributors/docs/api/gpu-raster/expansion#group-outlines-and-recipes">Contract</a></td>
<td>Independent alpha complexes for GPU-resident labels.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPULabelConflictGraph</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpulabelconflictgraph">Contract</a></td>
<td>Finds strictly overlapping label boxes from different features and publishes bounded pairs, degrees and symmetric adjacency.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPULabelPoint</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpulabelpoint">Contract</a></td>
<td>Pole of inaccessibility (the point of a polygon farthest from its boundary) for many polygons at once, the label anchor of Mapbox <code>polylabel</code> and <code>turf pointOnFeature</code>-style labeling.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPULinearReferencing</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-lines#gpulinearreferencing-and-gpulinelocate">Contract</a></td>
<td>Snaps point queries to polylines and returns the selected line, segment, fraction, foot point, distance and measure. Use GPULineLocate for a position already specified by line and measure.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPULinearNetworkConflation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-lines#gpulinearnetworkconflation">Contract</a></td>
<td>Matches target roads to source roads by covered length and optionally transfers one source attribute.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPULineChunk</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-lines#gpulinesegmentize-gpugreatcirclearcs-gpulinesmooth-and-gpulinechunk">Contract</a></td>
<td>Splits lines into fixed-length chunks, or extracts a measure range from every line, on the GPU.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPULineClipByPolygon</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-lines#gpulineclipbypolygon-and-gpusharedpaths">Contract</a></td>
<td>Clips linestrings to polygons: GeoPandas <code>clip(lines, polygons)</code> and Shapely <code>intersection(line, polygon)</code>, or with <code>mode: 'outside'</code> Shapely <code>difference(line, polygon)</code>.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPULineLocate</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-lines#gpulinearreferencing-and-gpulinelocate">Contract</a></td>
<td>Places events along lines by measure (turf <code>along</code>, PostGIS <code>ST_LineInterpolatePoint</code> and <code>ST_LocateAlong</code> with offset): route events, mile markers, vehicles moving along routes.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPULineLoopRemoval</code></td>
<td><a href="/luma-contributors/docs/api/gpu-geometry-refinement#composition">Contract</a></td>
<td>Chronological loop erasure of noded open curves.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPULineMerge</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-lines#gpulinesplit-and-gpulinemerge">Contract</a></td>
<td>Merges linestrings that share endpoints into maximal chains, like Shapely <code>linemerge</code> and turf <code>lineMerge</code> (undirected, no direction constraint).</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPULinePrecisionReduction</code></td>
<td><a href="/luma-contributors/docs/api/gpu-geometry-refinement#gpu-geometry-refinement">Contract</a></td>
<td>Grid-rounded lines with explicit collapse policy and per-source line status.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPULineSegmentize</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-lines#gpulinesegmentize-gpugreatcirclearcs-gpulinesmooth-and-gpulinechunk">Contract</a></td>
<td>Densifies many lines so that no output segment is longer than a per-frame maximum length (turf-style densify, PostGIS <code>ST_Segmentize</code>, the CPU tessellation step of arc and line layers).</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPULineSimplification</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-lines#gpulinesimplification">Contract</a></td>
<td>Per-vertex importance and per-frame tolerance selection for lines and tracks. TD-TR accepts relative float32 or signed Int64 word timestamps.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPULineSmooth</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-lines#gpulinesegmentize-gpugreatcirclearcs-gpulinesmooth-and-gpulinechunk">Contract</a></td>
<td>Chaikin corner-cutting smoothing of many lines or rings at once (turf <code>polygonSmooth</code>, QGIS Smooth, the usual way to soften generalized boundaries or GPS tracks).</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPULineSplit</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-lines#gpulinesplit-and-gpulinemerge">Contract</a></td>
<td>Splits linestrings at every point where they cross, touch or overlap each other or themselves (turf <code>lineSplit</code> against the union of the lines, and the noding step of <code>lineIntersect</code>).</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPULocalFrameProjection</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-lines#geodesic_wgsl-creategpulocalframe-and-gpulocalframeprojection">Contract</a></td>
<td>Projects GPU-resident longitude/latitude positions into a <code>createGPULocalFrame</code> frame on the GPU, so planar operators can consume them without a CPU readback ("project first").</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPULonLatPolygonPreparation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpulonlatpolygonpreparation">Contract</a></td>
<td>Prepares short-way longitude/latitude polygons entirely on the GPU: densify, classify, cap, normalize and clip.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUMapBufferClosing</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpumapbufferclosing">Contract</a></td>
<td>Closes narrow gaps and notches in bounded planar footprints and pairs closed polygons with original features that share interior area.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUMapGeneralization</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpumapgeneralization">Contract</a></td>
<td>Selects representative footprints, aggregates nearby groups with convex hulls, or collapses small and narrow footprints.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUMaximumInscribedCircle</code></td>
<td><a href="/luma-contributors/docs/api/gpu-geometry-refinement#composition">Contract</a></td>
<td>Best-first branch-and-bound over all rings of each feature under even-odd fill.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUMeshDifferentialOperators</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpumeshdifferentialoperators">Contract</a></td>
<td>Assembles cotangent stiffness and lumped mass and optionally computes gradient, divergence and heat-method distance on a triangle mesh.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUMeshHelmholtzHodge</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpumeshhelmholtzhodge">Contract</a></td>
<td>Projects triangle flow onto vertex-potential gradients and publishes a residual field, measured weak residual norm and solve status.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUMeshMeasures</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpumeshmeasures">Contract</a></td>
<td>Measures indexed mesh area, referenced bounds, oriented volume and edge incidence from live mesh counts.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUMeshSampling</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpumeshsampling">Contract</a></td>
<td>Samples live indexed triangles in proportion to their 3D area and publishes packed XYZ, sample IDs, source triangle rows and barycentric coordinates.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUMeshSignedDistanceField</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpumeshsigneddistancefield">Contract</a></td>
<td>Samples an indexed mesh on a 3D grid and reports signed and unsigned distances, winding and sign validity.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUMeshSimplification</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpumeshsimplification">Contract</a></td>
<td>Runs one bounded quadric edge collapse round and publishes a compact mesh, provenance, a vertex remap and a conservative displacement bound.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUMinimumBounds</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpuminimumbounds">Contract</a></td>
<td>Computes bounding rectangles, circles, diameters and axis-aligned envelopes per feature or label group. Select the required shapes rather than treating a rectangle and a circle as the same extent.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUMinimumClearance</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-validity#gpuminimumclearance">Contract</a></td>
<td>Computes the minimum clearance of every feature: the GPU analog of <code>shapely.minimum_clearance</code> and <code>shapely.minimum_clearance_line</code> (GEOS <code>MinimumClearance</code>).</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUNormalizeGeometry</code></td>
<td><a href="/luma-contributors/docs/api/gpu-geometry-refinement#gpu-geometry-refinement">Contract</a></td>
<td>Canonicalizes a mixed geometry collection while preserving its structural hierarchy. Use GPUNormalizePolygons for polygon-only inputs and canonical equality when the desired result is a comparison.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUNormalizePolygons</code></td>
<td><a href="/luma-contributors/docs/api/gpu-geometry-refinement#gpu-geometry-refinement">Contract</a></td>
<td>Canonical planar polygon serialization, entirely on the GPU.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUObjectAgreement</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpuobjectagreement">Contract</a></td>
<td>Scores supplied single-class matches at an exclusive IoU threshold and publishes counts, summed IoU and panoptic quality.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUObjectLineage</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpuobjectlineage">Contract</a></td>
<td>Chains adjacent polygon surveys into stable object IDs, directed change events and per-object geometry histories.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUOffsetCurve</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpuoffsetcurve-and-gpuvertexsnap">Contract</a></td>
<td>One-sided offset of lines and rings (<code>shapely.offset_curve</code>, GeoPandas <code>offset_curve</code>, geo <code>OffsetCurve</code>-style raw offset).</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUOffsetCurveComponents</code></td>
<td><a href="/luma-contributors/docs/api/gpu-geometry-refinement#composition">Contract</a></td>
<td>Node raw offsets, remove portions inside the source-distance band, select the requested side and compact multipart components.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUOutlineGeometry</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpuoutlinegeometry">Contract</a></td>
<td>Builds render-only buffer geometry for points, lines and rings: for each input vertex a round join disc and a rectangle toward the next vertex, as non-indexed triangles ready to draw (turf <code>buffer</code> and <code>lineOffset</code> for the picture only).</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUPointCloudSinkhorn</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/sinkhorn-divergence#gpupointcloudsinkhorn">Contract</a></td>
<td>Balanced planar point-cloud coupling with streamed pair costs, factorized output and both marginal sums.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUPointCloudSection</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpupointcloudsection">Contract</a></td>
<td>Selects points within a planar alignment corridor and publishes chainage, elevation, signed offset and source row.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUPointLabelPlacement</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpupointlabelplacement">Contract</a></td>
<td>Places caller-measured label boxes around planar points in priority order with optional obstacles and refinement.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUPolygonPrecisionReduction</code></td>
<td><a href="/luma-contributors/docs/api/gpu-geometry-refinement#gpu-geometry-refinement">Contract</a></td>
<td>Hot-pixel noding plus even-odd polygon reconstruction.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUPolygonTriangulation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpupolygontriangulation">Contract</a></td>
<td>Triangulates polygons with holes on the GPU: the Earcut algorithm behind deck.gl's polygon tessellation, comparable to <code>geo</code> <code>TriangulateEarcut</code> and Sedona <code>ST_TriangulatePolygon</code>.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUPredictionReconciliation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpupredictionreconciliation">Contract</a></td>
<td>Compares predicted and reference footprints, reports omissions and changes, and measures object-level and footprint-level agreement.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPURandomPointsInPolygon</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-density#gpudotdensity-and-gpurandompointsinpolygon">Contract</a></td>
<td>Places <code>counts[feature]</code> uniformly random points inside each polygon feature (holes excluded), optionally thinned by a weight raster. Empty polygons and degenerate rings are skipped on the GPU; zero-area features produce zero points and report requests in <code>output.status.failedCount</code>.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPURandomPointsOnLine</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-density#gpudotdensity-and-gpurandompointsinpolygon">Contract</a></td>
<td>Places <code>counts[line]</code> uniformly random points along each linestring, like GeoPandas <code>GeoSeries.sample_points(size)</code> on lines (uniform in arc length) and the line counterpart of .</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPURasterMaskPolygonSimplification</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpurastermaskpolygonsimplification">Contract</a></td>
<td>Simplifies raster polygon boundaries with identical vertex decisions on shared arcs, retaining class and source rows.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPURatioConcaveHull</code></td>
<td><a href="/luma-contributors/docs/api/gpu-geometry-refinement#gpu-geometry-refinement">Contract</a></td>
<td>Edge-length-ratio hull from Delaunay border erosion.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPURectangleClip</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpurectangleclip">Contract</a></td>
<td>Clips lines and polygon rings to an axis-aligned rectangle (turf <code>bboxClip</code>, Shapely <code>clip_by_rect</code>, PostGIS <code>ST_ClipByBox2D</code>), with the rectangle read per frame, so a viewport clip runs without recompiling.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSegmentSnap</code></td>
<td><a href="/luma-contributors/docs/api/gpu-geometry-refinement#gpu-geometry-refinement">Contract</a></td>
<td>Snap endpoints to nearest reference vertices, then insert all reference vertices within tolerance of each snapped segment in projection order.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUShapeDescriptors</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpushapedescriptors">Contract</a></td>
<td>Per-polygon shape descriptors: Polsby-Popper and Schwartzberg compactness, convexity, elongation and orientation, plus clockwise and sliver flags (momepy and PySAL <code>esda</code> compactness, turf <code>polygonSmooth</code> diagnostics, PostGIS <code>ST_IsPolygonCW</code>, QGIS "Polygon compactness").</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUShapeGenerator</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpushapegenerator">Contract</a></td>
<td>Generates circle, sector and ellipse rings around per-feature centers (turf <code>circle</code>, <code>sector</code>, <code>ellipse</code>; the "buffer a point" workload), one invocation per output vertex.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUTemporalLabelPlacement</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gputemporallabelplacement">Contract</a></td>
<td>Places screen labels across ordered frames using caller-owned history, priority tiers and appearance and disappearance budgets.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSharedPaths</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-lines#gpulineclipbypolygon-and-gpusharedpaths">Contract</a></td>
<td>Finds the paths that two sets of linestrings share (Shapely <code>shared_paths</code>, GeoPandas has no direct name), with the direction of the right line relative to the left line.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSubdividePolygons</code></td>
<td><a href="/luma-contributors/docs/api/gpu-geometry-refinement#gpu-geometry-refinement">Contract</a></td>
<td>Bounded convex subdivision: triangulate polygon interiors (including holes), then merge edge-adjacent triangles while the union remains convex and within the vertex limit.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUTileFeatureMerge</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gputilefeaturemerge">Contract</a></td>
<td>Dissolves clipped tile fragments for one planned feature group and publishes polygon geometry, selected boundaries and overlay status.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUVectorStraightSkeleton</code></td>
<td><a href="/luma-contributors/docs/api/gpu-geometry-refinement#gpu-geometry-refinement">Contract</a></td>
<td>Event-driven planar wavefront with explicit linked half-edge topology, reflex splits and hole merges.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUVertexSnap</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpuoffsetcurve-and-gpuvertexsnap">Contract</a></td>
<td>Vertex-to-vertex snapping (<code>shapely.snap</code>, <code>shapely.ops.snap</code>, geo <code>snap</code>/Sedona <code>ST_Snap</code> subset): every vertex with a reference vertex strictly closer than <code>tolerance</code> moves onto the nearest such reference vertex, the lowest reference row winning ties; other vertices are kept bit-for-bit.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUVoronoiDiagram</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpudelaunaytessellation-and-gpuvoronoidiagram">Contract</a></td>
<td>Derives clipped planar Voronoi edges and optional source-tagged polygons. Polygon clipping uses float32, with up to 64 neighbors and 69 vertices per closed ring, subject to device binding limits.</td>
</tr>
</tbody>
</table>
<h4 id="movement">Movement</h4>
<table>
<thead>
<tr>
<th>Entry</th>
<th>Exports</th>
<th>Reference</th>
<th>Input or calculation</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addStopValueCubeRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/movement-semantics#stops-to-a-cell-period-cube">Contract</a></td>
<td>Bins live stops against a stable dictionary. Empty observed bins are zero. Loss suppresses the cube.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUBrownianBridgeUtilization</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/home-ranges-and-recursions#gpubrownianbridgeutilization">Contract</a></td>
<td>Brownian bridge utilization density on a grid. Use <a href="/luma-contributors/docs/api/gpu-spatial-analysis/home-ranges-and-recursions#dynamic-brownian-motion-variance">dynamic Brownian motion variance</a> to fit per-segment variances with sliding-window BIC change points on the CPU.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUMobilityIndicators</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/movement-semantics#gpumobilityindicators">Contract</a></td>
<td>Per-user mobility indicators on staypoints, following the definitions of scikit-mobility 1.3.1 (<code>individual</code> measures) and trackintel (<code>freq_method</code>, <code>temporal_tracking_quality</code>):</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUModalSplit</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/movement-semantics#gpumodalsplit">Contract</a></td>
<td>Modal split of triplegs (trackintel <code>calculate_modal_split</code>): one thread per track accumulates count, summed haversine or Euclidean length, or summed duration per (track, mode). With <code>modeSpeedUpperBoundsFloat32</code>, the mode comes from trackintel's <code>simple-coarse</code> speed classes.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUScalableRadiationFlowModel</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/movement-semantics#gpuscalableradiationflowmodel">Contract</a></td>
<td>Expected flows between zones from tiled distance sorting and intervening-population prefixes, up to 4,096 zones.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUTrackSimilarity</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-lines#gputracksimilarity">Contract</a></td>
<td>Computes Hausdorff, discrete Frechet and maximum vertex distance between pairs of lines or polygon boundaries (rings given as closed vertex sequences).</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUTrackSimilaritySearch</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/track-similarity-measures#lower-bounds-and-pruned-search">Contract</a></td>
<td>Batched planar threshold search composing the existing tiled dynamic programs.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUTrajectoryClosestApproach</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-lines#gputrajectoryclosestapproach">Contract</a></td>
<td>Finds continuous-time encounters between linearly moving planar tracks with float32 or signed Int64 timestamps, using exact Int64 duration comparisons against the stored float32 gap limit.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUTrajectoryConvoys</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-lines#gputrajectoryconvoys">Contract</a></td>
<td>Finds maximal density-connected groups across consecutive encounter buckets, with bounded output and source coverage status.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUTrajectoryEncounters</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-lines#gputrajectoryencounters">Contract</a></td>
<td>Finds pairs of tracks that come within a distance of each other in the same time bucket, the MobilityDB <code>tdwithin</code> question for resampled trajectories.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUTrajectoryHampel</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/movement-semantics#gputrajectoryhampel">Contract</a></td>
<td>Hampel filter per track (the <code>hampel</code> package used by PTRAIL).</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUTrajectoryKalman</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/network-movement-coverage#bounded-network-optimization-and-trajectory-analysis">Contract</a></td>
<td>Constant-velocity Kalman filter and optional Rauch–Tung–Striebel smoother, parallel across tracks.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUTrajectoryLocations</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/movement-semantics#gputrajectorylocations">Contract</a></td>
<td>Staypoint locations per track with trackintel's <code>generate_locations</code> (DBSCAN, <code>num_samples=1</code>, <code>agg_level='user'</code>) semantics: connected components of the graph joining staypoints of one track within <code>epsilon</code> (inclusive, haversine in meters for a great-circle context).</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUTrajectoryMetrics</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-lines#gputrajectorymetrics">Contract</a></td>
<td>Computes per-track movement metrics and stop (dwell) detection for GPS-style tracks.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUTrajectoryOutlierFlags</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/movement-semantics#gputrajectoryoutlierflags">Contract</a></td>
<td>Point-centred speed and acceleration outliers (review finding FX-08).</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUTrajectoryPlayhead</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-lines#gputrajectoryplayhead-and-gputrajectoryresample">Contract</a></td>
<td>Interpolates every track at a per-frame playhead time: the "current positions" of a trips map.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUTrajectoryRecursions</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/home-ranges-and-recursions#gputrajectoryrecursions">Contract</a></td>
<td>Recursion analysis of trajectories after Bracis, Bildstein and Mueller (Ecography 2018, <code>recurse::getRecursions</code>), and a forward first passage time: for the circle of radius <code>r</code> around each fix, how often the track returns, how long it stays, and how long it takes to leave.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUTrajectoryResample</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-lines#gputrajectoryplayhead-and-gputrajectoryresample">Contract</a></td>
<td>Resamples every track to a fixed number of samples, the dense input for trajectory similarity, k-means, and smooth fixed-vertex trails.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUTrajectoryRestriction</code></td>
<td><a href="/luma-contributors/docs/api/gpu-network/network-movement-coverage#bounded-network-optimization-and-trajectory-analysis">Contract</a></td>
<td>Time/geometry restriction of planar linearly interpolated tracks, with explicit endpoint policy, polygon rings, optional interval union and continuous pairwise within-distance predicates. Positive-duration gaps above a nonzero maximumGap are unknown support, never straight-line bridges.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUTrajectorySegments</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/movement-semantics#gputrajectorysegments">Contract</a></td>
<td>Triplegs and trips from positionfixes and staypoints, with trackintel's <code>between_staypoints</code> tripleg rule and <code>generate_trips</code> state machine.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUTrajectorySplit</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/movement-semantics#gputrajectorysplit">Contract</a></td>
<td>Splits tracks into segments and rewrites the offsets. <code>'gap'</code> and <code>'value-change'</code> follow MovingPandas 0.23 (pinned by a committed fixture); <code>'stop'</code> is the trackintel tripleg rule:</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUTrajectoryStaypoints</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/movement-semantics#gputrajectorystaypoints">Contract</a></td>
<td>Staypoint detection with trackintel's <code>sliding</code> semantics (Li et al. 2008), computed in a bounded number of GPU passes.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUTrajectoryThinning</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/movement-semantics#gputrajectorythinning">Contract</a></td>
<td>Minimum-distance and minimum-time generalization with MovingPandas' sequential semantics in a bounded number of passes: the first and last rows of a track are always kept, and each kept row is followed by the first later row at or beyond the tolerance.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUTrajectoryTrackRelativeTimes</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/movement-semantics#gputrajectorytrackrelativetimes">Contract</a></td>
<td>Int64 word timestamps to <code>float32</code> ticks after each track's own first row.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUUtilizationVolumeIsopleths</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/home-ranges-and-recursions#gpuutilizationvolumeisopleths">Contract</a></td>
<td>Volume isopleths of a utilization distribution: the cumulative probability volume of every cell when cells are taken from the densest down, each cell's own mass included, and the mask of the <code>level</code> isopleth (the home range at that level).</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUZoneEvents</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-lines#gpuzoneevents">Contract</a></td>
<td>Detects when trajectories enter and leave polygon zones, with interpolated times.</td>
</tr>
</tbody>
</table>
<h4 id="proximity">Proximity</h4>
<table>
<thead>
<tr>
<th>Entry</th>
<th>Exports</th>
<th>Reference</th>
<th>Input or calculation</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUBoundsFilter</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-joins#gpupairgather-gpuoffsetexpansion-and-gpuboundsfilter">Contract</a></td>
<td>Selects features whose bounding boxes relate to a per-frame box: a GPU <code>GeoDataFrame.cx[...]</code> (bounds level) and <code>gdf.bounds</code> comparison.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUBufferSelection</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-joins#gpubufferselection">Contract</a></td>
<td>Selects the points within a per-frame planar distance of point or polyline features.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUHilbertKeys</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpuhilbertkeys">Contract</a></td>
<td>Computes 2D Hilbert curve indices for points or feature-box centers within bounds ("Hilbert keys next to <code>GPUBVH</code>") and, optionally, the curve-ordered permutation through the gpgpu radix sort.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUNearestFeatureJoin</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/concepts#precision-of-longitudelatitude-positions">Contract</a></td>
<td>Joins queries to their nearest features by planar or great-circle distance.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUOffsetExpansion</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-joins#gpupairgather-gpuoffsetexpansion-and-gpuboundsfilter">Contract</a></td>
<td>Expands an offsets view into one owner index (and local index) per child row: the GPU equivalent of Shapely <code>get_coordinates(..., return_index=True)</code>, <code>get_parts(..., return_index=True)</code> and GeoPandas <code>explode(index_parts=True)</code> index maps.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUPairGather</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-joins#gpupairgather-gpuoffsetexpansion-and-gpuboundsfilter">Contract</a></td>
<td>Merges join output with attribute columns: the dataframe half of GeoPandas <code>sjoin</code> and <code>sjoin_nearest</code> (<code>how='inner'</code> and <code>how='left'</code>, <code>distance_col</code>).</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUPointInPolygonJoin</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-joins#spatial-sort-default">Contract</a></td>
<td>Joins planar points to the polygon features that contain them.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialJoinCandidates</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-joins#gpuspatialjoincandidates">Contract</a></td>
<td>The bounding-box candidate stage of a spatial join on its own: every <code>(left, right)</code> feature pair whose bounding boxes overlap (after expanding the left box by <code>distance</code>), sorted by left row and then right row.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialJoinPrepared</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-joins#gpuspatialjoinprepared">Contract</a></td>
<td>A prepared static right-hand side whose geometry snapshot changes only when invalidated.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialPredicateJoin</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-joins#spatial-context-of-gpuspatialpredicatejoin">Contract</a></td>
<td>Returns matching feature pairs for the selected spatial predicate. Choose boundary-inclusive coveredBy for every containing polygon; use GPUPointInPolygonJoin when each point needs one owning polygon.</td>
</tr>
</tbody>
</table>
<h4 id="regional-analysis">Regional analysis</h4>
<table>
<thead>
<tr>
<th>Entry</th>
<th>Exports</th>
<th>Reference</th>
<th>Input or calculation</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addBuildingAdjacencyRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/urban-morphology#addbuildingadjacencyrecipe--ur03">Contract</a></td>
<td>Shared-wall adjacency and axial alignment from the existing shared-path topology contributor.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addBuildingTessellationRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/urban-morphology#addbuildingtessellationrecipe--ur01">Contract</a></td>
<td>Bounded local route, selected by candidateRadius, or the explicit reference overlay route.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addBuildingTessellationReferenceRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/urban-morphology#addbuildingtessellationreferencerecipe">Contract</a></td>
<td>Boundary-sampled reference Voronoi fragments dissolved per building, with an optional simple enclosure clip.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addIsovistsRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/urban-morphology#addisovistsrecipe-and-addvisibilitygraphrecipe--ur05">Contract</a></td>
<td>Angularly sampled obstacle isovist polygons, counterclockwise from +X, with an explicit circular range boundary.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addLandscapeMetricsRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/landscape-ecology#addlandscapemetricsrecipe--ec01">Contract</a></td>
<td>Named class/landscape metrics from a complete, already labelled categorical raster.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addLocalBuildingTessellationRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/urban-morphology#addlocalbuildingtessellationrecipe">Contract</a></td>
<td>Bounded, building-parallel sampled Voronoi tessellation for planar coordinates and convex or simple (possibly holed) enclosures.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addPatchProximityRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/landscape-ecology#addpatchproximityrecipe--ec02">Contract</a></td>
<td>Sparse boundary mode omits dense matrices/fields; calls without mode retain the reference layout.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addPopulationSupportAlignmentRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/landscape-ecology#explicit-support-alignment-and-counterfactual-generation">Contract</a></td>
<td>Exact ID alignment. Prefer the CPU operation when support data is already on the host.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addRasterResistanceConnectivityRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/landscape-ecology#addrasterresistanceconnectivityrecipe--ec03-r">Contract</a></td>
<td>Circuit connectivity across a resistance raster, for one source and one sink.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addResistanceConnectivityRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/landscape-ecology#addresistanceconnectivityrecipe--ec03-deprecated">Contract</a></td>
<td>Bounded small-network grounded-Laplacian CG solve, with independently recomputed current residual.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addSegregationCounterfactualRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/landscape-ecology#segregation-counterfactual-generation">Contract</a></td>
<td>Generates both replacement orders before the existing Shapley decomposition, without host readback.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addSegregationDecompositionRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/landscape-ecology#addsegregationdecompositionrecipe--ec04">Contract</a></td>
<td>Two-factor Shapley decomposition of the dissimilarity-index change, without randomization inference.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addSparseResistanceConnectivityRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/landscape-ecology#addsparseresistanceconnectivityrecipe--ec03">Contract</a></td>
<td>Sparse grounded-Laplacian Jacobi-PCG resistance solve with unit current injection, component masking, an independent current-conservation residual and per-edge and per-vertex currents.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addStreetProfilesRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/urban-morphology#addstreetprofilesrecipe--ur02">Contract</a></td>
<td>Side-aware first-building profiles; missing sides remain range-censored and never become observed walls.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addVisibilityGraphRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/urban-morphology#addisovistsrecipe-and-addvisibilitygraphrecipe--ur05">Contract</a></td>
<td>Spatial CSR mode returns obstacle-blocked adjacency and degree. The same recipe name from <code>@luma-contributors/analysis/gpu-network</code> adds network metrics; qualify the import before choosing the result.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUAZPRegions</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpuazpregions">Contract</a></td>
<td>Bounded deterministic greedy AZP with batched moves.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUBoundedFacilityAllocation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpuboundedfacilityallocation">Contract</a></td>
<td>Enumerates all facility subsets (at most 65536), evaluating subsets independently on the GPU.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUCapacityConstrainedAllocation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpucapacityconstrainedallocation">Contract</a></td>
<td>Assigns weighted planar demand to fixed facilities using a power diagram that targets their capacities.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUConstrainedSingleLinkageRegions</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/geographical-detector-redcap-entropy#constrained-single-linkage-regions-gpuconstrainedsinglelinkageregions">Contract</a></td>
<td>Cuts the heaviest edges of the contiguity-constrained single-linkage tree to reach a per-frame region count. Compose the minimum spanning tree with SKATER for the SSD-based REDCAP partition.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUGroupConvexHull</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpugroupconvexhull">Contract</a></td>
<td>Convex hull of every label group by Andrew's monotone chain, with an exact orientation predicate. It outlines clusters, hot regions and trajectory footprints.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUGroupGeometry</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpugroupgeometry">Contract</a></td>
<td>Per-label geometry summaries over a <code>uint32</code> label column: bounds, mean and weighted center, medoid, standard deviational ellipse, count. It is the "cluster, then describe it" step after <code>GPUDBSCAN</code> or any classifier.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUHDBSCAN</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpuhdbscan">Contract</a></td>
<td>HDBSCAN density clustering of planar points, fully on the GPU, matching scikit-learn's <code>HDBSCAN</code> with its defaults (<code>cluster_selection_method='eom'</code>, <code>allow_single_cluster=False</code>, <code>cluster_selection_epsilon=0</code>, Euclidean metric) up to a relabeling of the clusters.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPULocalOutlierFactor</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpulocaloutlierfactor">Contract</a></td>
<td>Local Outlier Factor (Breunig et al. 2000) over a kNN table: the geo crate's <code>OutlierDetection</code> and scikit-learn's <code>LocalOutlierFactor</code>, whose <code>-negative_outlier_factor_</code> the <code>lof</code> output matches.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPULocationAllocation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpulocationallocation">Contract</a></td>
<td>Deterministic bounded location-allocation over a caller-owned cost matrix.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSparseFacilityLocation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpusparsefacilitylocation">Contract</a></td>
<td>Fixed-cardinality maximum coverage and cutoff p-median over a GPU-built radius CSR.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUMaxPRegions</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpumaxpregions">Contract</a></td>
<td>Parallel multi-seed Max-P regionalization.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUPickRegionMask</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpuregionstatistics">Contract</a></td>
<td>Converts a capacity-bounded index-picking region result into a deduplicated source-aligned 0/1 mask. The application adds <code>GPUIndexPickingTarget.addRegionPass</code> before this contributor; the graph orders the two through the hazard on <code>picks</code>.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUPointMinimumSpanningForest</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpupointminimumspanningforest">Contract</a></td>
<td>Computes a minimum spanning forest, single-linkage labels and finite H0 pairs over planar kNN candidates or a weighted edge list.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUPopulationSupportAlignment</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/landscape-ecology#gpupopulationsupportalignment">Contract</a></td>
<td>Exact support-ID alignment using two sort/index joins and parallel status reductions.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPURedcapSSDForestCut</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/geographical-detector-redcap-entropy#gpuredcapssdforestcut">Contract</a></td>
<td>Scores zero, one or two removed edges of a supplied preorder forest under a float32 SSD rule and a row floor on every resulting region. The two-edge search needs an explicit budget of up to 1,048,576 unordered pairs.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPURedcapSSDRegions</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/geographical-detector-redcap-entropy#gpuredcapssdregions">Contract</a></td>
<td>Searches feasible cut masks through 16 rows. Above 16 rows, first-order single linkage scores the uncut minimum spanning forest or one removed edge.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPURegionMask</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpuregionstatistics">Contract</a></td>
<td>Writes a 0/1 source-aligned mask of points inside a per-frame rectangle or even-odd lasso polygon, in world space or in screen pixels through a view-projection transform.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPURegionPartitionEvaluation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpuspatialweightsminimumspanningtree-gpuskaterregions-and-gpuregionpartitionevaluation">Contract</a></td>
<td>Evaluates a region partition on any label column: within-region and between-region sum of squares, the pseudo-F (Calinski-Harabasz) statistic, region sizes and a contiguity-graph boundary measure.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPURegionStatistics</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpuregionstatistics">Contract</a></td>
<td>Selects points inside a per-frame rectangle, circle, lasso, or pick region and reduces them into counts, value statistics, a histogram, and stable selected IDs.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPURobustFacilityChoice</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpurobustfacilitychoice">Contract</a></td>
<td>Selects the lowest-scoring supplied decision for minimax regret, upper-tail cost CVaR and expected cost over equally probable scenarios.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUFacilityScenarioEvaluation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpufacilityscenarioevaluation">Contract</a></td>
<td>Evaluates bounded, uncapacitated facility plans with equally probable demand or cost scenarios and returns the original IDs of the winners.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSimilarLocations</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpusimilarlocations">Contract</a></td>
<td>Feature-space nearest neighbors: ranks every row by its weighted Euclidean distance in standardized attribute space to a reference row, or to the mean of several reference rows (the CARTO <code>FIND_SIMILAR_LOCATIONS</code> and ArcGIS Similarity Search model).</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSkaterRegions</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpuspatialweightsminimumspanningtree-gpuskaterregions-and-gpuregionpartitionevaluation">Contract</a></td>
<td>SKATER regionalization: greedy cuts of a minimum spanning forest into spatially contiguous regions that minimise within-region sum of squares (Assunção et al. 2006; PySAL <code>spopt</code> Skater).</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUDBSCAN</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpudbscan">Contract</a></td>
<td>GPU DBSCAN density clustering of two-dimensional planar points.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialKMeans</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpuspatialkmeans">Contract</a></td>
<td>Deterministic k-means (Lloyd's algorithm) of planar points.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialWeightsMinimumSpanningTree</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpuspatialweightsminimumspanningtree-gpuskaterregions-and-gpuregionpartitionevaluation">Contract</a></td>
<td>Minimum spanning forest over a graph, with edge cost the squared Euclidean distance between the attribute rows of the two neighbors (the metric of SKATER).</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUWardRegions</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpuwardregions">Contract</a></td>
<td>Spatially constrained Ward agglomeration with an explicit merge budget.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUZonalStatistics</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpuzonalstatistics">Contract</a></td>
<td>Choropleth aggregation: joins points to features and reduces optional per-point values and weights into per-feature statistics, all on the GPU.</td>
</tr>
</tbody>
</table>
<h4 id="spatial-models">Spatial models</h4>
<p>The <code>advanced-spatial-models</code> opportunity links to the <code>spatial-inference-and-validation</code> family
for the available SUR and probit operators. Remaining work includes small-sample SUR inference
and constrained spatial maximum-likelihood probit.</p>
<table>
<thead>
<tr>
<th>Entry</th>
<th>Exports</th>
<th>Reference</th>
<th>Input or calculation</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUArealInterpolation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-accessibility#gpuarealinterpolation">Contract</a></td>
<td>Area-weighted transfer between two zone systems (the tobler <code>area_interpolate</code> and CARTO <code>ENRICH_POLYGONS</code> workload) on a common fine raster.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUAccessibilityInverse</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-accessibility#gpuaccessibilityinverse">Contract</a></td>
<td>Fits continuous planar facility coordinates to sampled distances with a smooth nearest-facility model and bounded Adam updates.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUCatchmentAccessibility</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-accessibility#gpucatchmentaccessibility">Contract</a></td>
<td>Two-step and three-step floating catchment area accessibility on any (Euclidean kernel, network-cost kernel, binary band). This is the library's one floating catchment kernel.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUDynamicSpatialPanelRegression</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-regression#gpudynamicspatialpanelregression">Contract</a></td>
<td>Bounded first-difference 2SLS for temporal and spatial lag coefficients in a balanced panel with caller-supplied instruments.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUFuzzyContiguity</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/coverage-statistics#weights-and-spatial-evaluation">Contract</a></td>
<td>Distance-based fuzzy polygon contiguity, including multipart geometry and holes.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUGeneralizedGeographicallyWeightedRegression</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/statistical-expansion#generalized-geographically-weighted-regression">Contract</a></td>
<td>Local Poisson log-link or Bernoulli logit regression with a fixed distance or adaptive neighbor bandwidth.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUGeographicallyTemporallyWeightedRegression</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-regression#gpugeographicallytemporallyweightedregression">Contract</a></td>
<td>Fits a local weighted regression at each observation using spatial and temporal distance. Choose fixed or adaptive bandwidth and a time-distance scale; this differs from spatial-only GWR.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUGeographicallyWeightedRegression</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-regression#gpugeographicallyweightedregression">Contract</a></td>
<td>Geographically weighted regression (Brunsdon, Fotheringham and Charlton 1996; Fotheringham, Brunsdon and Charlton 2002) with automatic bandwidth selection by AICc, as in mgwr and ArcGIS "Geographically Weighted Regression", local inference, and optional great-circle distances.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUGeographicallyWeightedRegressionNonstationarityTest</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-regression#gpugeographicallyweightedregressionnonstationaritytest">Contract</a></td>
<td>Monte Carlo test of the spatial non-stationarity of GWR coefficients (Brunsdon, Fotheringham and Charlton 1999; the permutation test of GWR4 and mgwr <code>GWRResults.spatial_variability</code>).</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUGlobalPoissonGLM</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-regression#gpuglobalpoissonglm">Contract</a></td>
<td>Global log-link Poisson fit with fixed log exposure, fitted means and rank and iteration status. The GPU supports up to 1,048,576 rows, eight predictors and 128 updates.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUHuffTradeAreas</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-accessibility#gpuhufftradeareas">Contract</a></td>
<td>Huff gravity-model trade areas on any : the probability that demand location <code>i</code> patronises facility <code>j</code>, <code>p_ij = A_j^alpha w_ij / sum_k A_k^alpha w_ik</code>, the modal facility per demand location (its trade area), and the expected demand captured by each facility.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUInstrumentalVariablesCovariance</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/coverage-statistics#iv-covariance-and-robust-spatial-2sls">Contract</a></td>
<td>Centered and scaled IV sandwich covariance: A H' diag(u) K diag(u) H A', where A = (Z'P_H Z)^-1 Z'H(H'H)^-1.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUIslandAttachment</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/coverage-statistics#weights-and-spatial-evaluation">Contract</a></td>
<td>Attaches original empty CSR rows to the nearest usable representative by planar or great-circle distance, retaining original weights and adding binary edges.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPULocalCollinearity</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/coverage-statistics#probit-and-local-collinearity">Contract</a></td>
<td>Weighted, centered local predictor VIF surfaces.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPULocalRegressionPrediction</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-regression#gpulocalregressionprediction">Contract</a></td>
<td>Predicts at separate locations using fitted GWR or MGWR bandwidths, or at planar locations and relative times using fixed or adaptive GTWR. The dense GPU route allows 4,096 training rows, 65,536 query rows and 8,388,608 pairs, subject to storage-binding limits.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUMultiscaleGeographicallyTemporallyWeightedRegression</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-regression#gpumultiscalegeographicallytemporallyweightedregression">Contract</a></td>
<td>Multiscale GTWR by backfitting (the algorithm of mgtwr <code>multi_bws</code>, Wu et al.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUMultiscaleGeographicallyWeightedRegression</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-regression#mgwr-bandwidth-selection-and-limits">Contract</a></td>
<td>Gaussian-response multiscale GWR with per-variable distance bandwidths and optional AICc-weight intervals.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUMultivariateLocalGearyPermutationTest</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpumultivariatelocalgearypermutationtest">Contract</a></td>
<td>Per-frame: values, mask, weights and parameter contents (seed and significance). Compile-time: view shapes, variableCount, maximumPermutations, strategy, tile sizes, maximumNeighbors, tail/correction choices and which optional outputs are present.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUNestedInterpolationValidation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/spatial-validation-advanced#nested-variogram-and-bandwidth-selection">Contract</a></td>
<td>Resident exact nested search with tiled row scores/metrics and a bounded exhaustive neighbor search. Outer test outcomes never affect inner fits or selection. Fold/split indices are runtime parameters; all folds share the same fixed set of shader sources and pipelines.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUOrdinaryLeastSquares</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-regression#gpuordinaryleastsquares">Contract</a></td>
<td>Fits a global regression with an intercept and publishes coefficient inference, model diagnostics and optional row outputs. Predictions cover finite predictor rows; residuals and fitted values cover valid training rows.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUProbitRegression</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/coverage-statistics#probit-and-local-collinearity">Contract</a></td>
<td>Nonspatial binary probit with bounded Fisher scoring and monotone likelihood backtracking. Complete cases, centered/scaled predictors, implicit intercept. The log likelihood and score are row-tile sums merged in a fixed pairwise order, and the line search tolerates likelihood noise relative to /loglik/ and sqrt(rows).</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUPycnophylacticInterpolation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-accessibility#gpupycnophylacticinterpolation">Contract</a></td>
<td>Tobler's pycnophylactic (volume-preserving) interpolation on a raster: a smooth density surface whose mass in every zone equals the zone total. Reference: Tobler, W. R. (1979), "Smooth pycnophylactic interpolation for geographical regions", JASA 74(367), 519-530.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPURankMarkov</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/coverage-statistics#joint-randomization-and-rank-dynamics">Contract</a></td>
<td>Ordinal full-rank and geographic-rank transitions follow giddy 2.3.6 by default. Full-rank transitions also support average ties, and either mode can interpolate interior panel gaps.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPURestrictedRegimeRegression</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/coverage-statistics#regimes-panels-and-sur">Contract</a></td>
<td>Restricted OLS with any common/varying intercept and slopes, plus the joint nested-model Chow F statistic against fully varying regimes on exactly the same complete observations.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSeeminglyUnrelatedRegression</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/coverage-statistics#regimes-panels-and-sur">Contract</a></td>
<td>Nonspatial one-step feasible SUR: equation OLS -> JOINT residual covariance -> system GLS.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSegregation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-accessibility#gpusegregation">Contract</a></td>
<td>Residential segregation indices over population groups per unit (the PySAL <code>segregation</code> package), aspatial or spatial, global or local, and as a multiscale profile.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSegregationChange</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/landscape-ecology#gpusegregationchange">Contract</a></td>
<td>Uses four population tables on the same support to attribute changes in global or local segregation to population composition and spatial redistribution, with optional permutation inference.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSegregationCounterfactualTables</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/landscape-ecology#gpusegregationcounterfactualtables">Contract</a></td>
<td>Maps empirical ranks between aligned two-group population tables. Two serial quadratic dispatches support up to 2,048 units.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSparseRankMarkov</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/coverage-statistics#gpusparserankmarkov">Contract</a></td>
<td>Observed rank transition counts in CSR with exact required-entry and overflow status. Supports up to 65,535 states with linear panel scratch, subject to device limits.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialCrossValidatedOLS</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/coverage-statistics#weights-and-spatial-evaluation">Contract</a></td>
<td>Repeated resident OLS fits over spatially buffered block folds.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialCrossValidation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/coverage-statistics#weights-and-spatial-evaluation">Contract</a></td>
<td>Seeded spatial block holdouts with exact all-pairs planar buffer exclusion. Every valid row appears in exactly one test fold. Invalid rows appear in neither set. This bounded baseline costs O(folds * rows²); it makes no claim to blockCV's balancing or polygon generation.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialDurbinImpacts</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-regression#gpuspatialdurbinimpacts">Contract</a></td>
<td>Average direct, indirect and total effects from a Durbin ML fit and the normalized moments of its spatial weights.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialErrorGM</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-regression#gpuspatialerrorgm">Contract</a></td>
<td>Generalized-moments estimator of the spatial error model <code>y = X b + u</code>, <code>u = lambda W u + e</code>.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialErrorMaximumLikelihood</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-regression#gpuspatialerrormaximumlikelihood">Contract</a></td>
<td>Maximum-likelihood estimator of the spatial error model <code>y = X b + u</code>, <code>u = lambda W u + e</code>, <code>e ~ N(0, s2 I)</code> (Anselin 1988; spreg <code>ML_Error</code> with <code>method='full'</code>, whose exact log-determinant is replaced here by a truncated trace series). Nothing is read back.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialInteraction</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/coverage-statistics#calibrated-spatial-interaction">Contract</a></td>
<td>Calibrated one-covariate Poisson gravity models over a grid or bounded continuous coefficient interval.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialInterferenceSensitivity</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/coverage-statistics#gpuspatialinterferencesensitivity">Contract</a></td>
<td>Spillover difference-in-differences for up to 16 supplied GPU exposure mappings, with effects, CR1 errors and treatment-by-exposure support.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialLagImpacts</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-regression#gpuspatiallagimpacts">Contract</a></td>
<td>Average direct, indirect and total impacts of the predictors of a spatial lag model <code>y = rho W y + X beta + e</code> (LeSage and Pace 2009), from a fit table and the power traces of <code>W</code>.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialLagMaximumLikelihood</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-regression#gpuspatiallagmaximumlikelihood">Contract</a></td>
<td>Maximum-likelihood estimator of the spatial lag model <code>y = rho W y + X b + e</code>, <code>e ~ N(0, s2 I)</code> (Anselin 1988; spreg <code>ML_Lag</code> with <code>method='full'</code>, whose exact log-determinant is replaced here by a truncated trace series). Nothing is read back.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialLaggedRegression</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-regression#gpuspatiallaggedregression">Contract</a></td>
<td>Appends selected spatially lagged predictors to the design and fits an SLX, spatial Durbin or spatial Durbin error model.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialPanelErrorMaximumLikelihood</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/coverage-statistics#regimes-panels-and-sur">Contract</a></td>
<td>Fixed-effects spatial-error Gaussian ML: y_it = alpha_i + X_it beta + u_it, u_t = lambda W u_t + epsilon_t.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialPanelErrorRandomEffectsMaximumLikelihood</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-regression#gpuspatialpanelerrorrandomeffectsmaximumlikelihood">Contract</a></td>
<td>Fits a balanced spatial-error panel with independent unit random intercepts using a bounded likelihood grid search and optional entity- or time-clustered covariance.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialPanelLagMaximumLikelihood</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/coverage-statistics#random-and-unit-effects-spatial-lag-maximum-likelihood">Contract</a></td>
<td>Balanced spatial lag ML, random or unit effects.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialPanelRegression</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/statistical-expansion#pooled-spatial-panels-and-regimes">Contract</a></td>
<td>Pooled spatial-lag panel 2SLS: y_t = rho W y_t + X_t beta + intercept + e_t.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialRegimeRegression</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/statistical-expansion#pooled-spatial-panels-and-regimes">Contract</a></td>
<td>Fully varying spatial-regime OLS: separate intercept and slopes for each supplied region.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialRegressionDiagnostics</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-regression#gpuspatialregressiondiagnostics">Contract</a></td>
<td>Spatial diagnostics for an ordinary least squares fit (spreg <code>diagnostics_sp</code>: <code>LMtests</code> and <code>MoranRes</code>): LM-lag, LM-error, robust LM-lag, robust LM-error, LM-SARMA, and Moran's I of the residuals with its regression-residual mean, variance, normal z and p-value. This is the GeoDa "fit OLS, then which spatial model?" panel.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialSyntheticControl</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/coverage-statistics#gpuspatialsyntheticcontrol">Contract</a></td>
<td>Small-panel synthetic control with in-space placebos, or spillover difference-in-differences with clustered standard errors.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialTwoStageLeastSquares</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-regression#gpuspatialtwostageleastsquares">Contract</a></td>
<td>Spatial two-stage least squares for the lag model <code>y = rho W y + X b + e</code> (spreg <code>GM_Lag</code> with <code>w_lags = 1</code>). The endogenous regressor <code>W y</code> is instrumented with <code>[1, X, W X]</code> (the lag of every predictor, never of the intercept).</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialWeightsTraces</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-regression#gpuspatialweightstraces">Contract</a></td>
<td>Powers of a spatial weights matrix: the traces <code>tr(W^q)</code> and the sums <code>1' W^q 1</code> for <code>q = 1..Q</code>, the inputs of spatial-lag log-determinants and of direct/indirect/total impacts (see and <code>GPUSpatialLagImpacts</code>).</td>
</tr>
</tbody>
</table>
<h4 id="spatial-statistics">Spatial statistics</h4>
<table>
<thead>
<tr>
<th>Entry</th>
<th>Exports</th>
<th>Reference</th>
<th>Input or calculation</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addContiguityOrderCorrelogramRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/geographical-detector-redcap-entropy#correlogram-over-contiguity-orders-addcontiguityordercorrelogramrecipe">Contract</a></td>
<td>Spatial correlogram over contiguity orders: global Moran's I with analytic inference for the neighbors at exactly 1, 2, ..., <code>maximumOrder</code> steps, each with row-standardised weights (<code>libpysal</code> <code>higher_order</code> rings and <code>esda.Moran</code>).</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUAnalysisContiguityStatistics</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/analysis-experience#gpuanalysiscontiguitystatistics">Contract</a></td>
<td>Composes GPUContiguityWeights, GPUSpatialWeightsSummary and GPUColumnQuantiles for AX profiles.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUAnalysisSpacing</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/analysis-experience#gpuanalysisspacing">Contract</a></td>
<td>Full-population spacing through graph-owned sort, scan, reduction and indexed neighbour search. GPUNeighborSearch composes the published GPUGridIndex; no CPU position or status readback occurs. Distinct locations get a second indexed k=1 search, so duplicate-heavy data retains its spacing.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUAssuncaoReisStandardization</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpuassuncaoreisstandardization">Contract</a></td>
<td>Empirical-Bayes standardized rates of Assuncao and Reis (1999), the transformation behind <code>esda.Moran_Rate</code> and <code>esda.Moran_Local_Rate</code>.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUBayesianChangeAccumulation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/change-points-and-expectation-based-scan#gpubayesianchangeaccumulation">Contract</a></td>
<td>Publishes per-epoch disappearance, modification and combined change probabilities from caller-supplied evidence.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUBYM2ConditionalMode</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpubym2conditionalmode">Contract</a></td>
<td>Conditional Poisson posterior mode on a connected weighted graph of 2–16 areas, with fixed BYM2 mixing and precision.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUCategoryPairCounts</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/geographical-detector-redcap-entropy#spatial-entropy-gpuspatialentropy-and-gpucategorypaircounts">Contract</a></td>
<td>Counts, over the links of a weights graph, how often a row of category <code>a</code> is linked to a row of category <code>b</code>, and the rows per category. It is the join-count table of a categorical map and the common input of the spatial entropy and the colocation quotient.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUChunkedSpatialWeightsAlgebra</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-weights#gpuchunkedspatialweightsalgebra">Contract</a></td>
<td>The row-local operations of over chunked weights: <code>union</code>, <code>intersection</code>, <code>difference</code>, <code>symmetricDifference</code>, <code>selfWeight</code> and <code>subgraph</code>.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUChunkedSpatialWeightsTransform</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-weights#gpuchunkedspatialweightstransform">Contract</a></td>
<td>of chunked weights. <code>row</code>, <code>binary</code> and <code>kernel</code> are row-local and run the whole-CSR transform once per chunk.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUChunkedSpatialWeightsTranspose</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-weights#gpuchunkedspatialweightstranspose">Contract</a></td>
<td>Transposes chunked spatial weights into packed or chunked CSR.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUChunkedSpatialWeightsValidation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-weights#gpuchunkedspatialweightsvalidation">Contract</a></td>
<td>over a chunked CSR. The validation is one implementation that accepts whole or chunked weights (whole weights are a single chunk); this class is the chunked-typed form kept for existing callers, and <code>new GPUSpatialWeightsValidation({weights})</code> with chunked weights is equivalent.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUClassAssignment</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-dynamics#gpuclassassignment">Contract</a></td>
<td>Assigns each row of a column the class of the shared breaks, clamped to <code>0..k-1</code> (infinities clamp to the end classes). NaN and masked rows get . When <code>k</code> is 0 every row gets that value.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUClassificationFit</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-dynamics#gpuclassificationfit">Contract</a></td>
<td>Goodness of fit of a classification, matching mapclassify 2.11 <code>Classifier.adcm</code> / <code>get_adcm()</code>, <code>get_gadf()</code> and <code>get_tss()</code>:</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUColocationQuotient</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/colocation-category-dependence-adaptive-density#gpucolocationquotient">Contract</a></td>
<td>Colocation quotient of a categorical point (or area) set over a weights graph, after Leslie and Kronenfeld (2011), "The colocation quotient: a new measure of spatial association between categorical subsets of points", Geographical Analysis 43(3).</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUColocationQuotientInference</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/colocation-category-dependence-adaptive-density#gpucolocationquotientinference">Contract</a></td>
<td>Tests weighted global and local colocation quotients by fixed-frequency random labeling.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUContiguityWeights</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-weights#gpucontiguityweights">Contract</a></td>
<td>Polygon contiguity weights (the PySAL <code>Queen</code> / <code>Rook</code> equivalent) written as a CSR whose rows are the polygon FEATURES.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUContinuousSpatialSample</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/point-process#continuous-line-and-area-survey-frames">Contract</a></td>
<td>Continuous random-shift probability sampling.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUContinuousSurveyResponse</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/point-process#gpucontinuoussurveyresponse">Contract</a></td>
<td>Fills primary survey response shortfalls with ordered same-stratum reserves and carries source rows and supplied finite inclusion probabilities.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUEmergingHotSpots</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpuemerginghotspots">Contract</a></td>
<td>ArcGIS-style emerging hot spot analysis over a dense space-time cube with lattice or CSR neighborhoods.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUEmpiricalBayesRates</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpuempiricalbayesrates">Contract</a></td>
<td>Global empirical-Bayes rate standardization and smoothing for rate variables, matching PySAL esda <code>smoothing.assuncao_rate</code> (used by <code>Moran_Rate</code> and <code>Moran_Local_Rate</code> with <code>adjusted=True</code>) and <code>smoothing.Empirical_Bayes</code>.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUExpectationBasedSpaceTimeScan</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/change-points-and-expectation-based-scan#expectation-based-scan-gpuexpectationbasedspacetimescan">Contract</a></td>
<td>Expectation-based space-time scan with Fast Subset Scan (Neill 2012), in the prospective form of surveillance: every time window ends at the last bucket.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUGammaStatistic</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpuspatialpearson-and-gpugammastatistic">Contract</a></td>
<td>A Gamma-type statistic over directed weighted edges.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUGeographicalDetector</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/geographical-detector-redcap-entropy#geographical-detector-gpugeographicaldetector">Contract</a></td>
<td>Factor detector of the geographical detector (Wang, Li, Christakos et al. 2010; Wang, Zhang and Fu 2016): the q statistic of a stratification of one response variable, with its non-central F statistic and non-centrality parameter.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUGlobalPermutationTest</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpulocalpermutationtest-and-gpuglobalpermutationtest">Contract</a></td>
<td>Global permutation inference (esda <code>p_sim</code>, <code>z_sim</code>) for Moran's I, Geary's C, Getis-Ord General G, bivariate Moran's I and Lee's L, with the reference distribution and its histogram.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUGlobalSpatialStatistics</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpuglobalspatialstatistics">Contract</a></td>
<td>Global spatial autocorrelation from a CSR and a value column: Moran's I, Geary's C, Getis-Ord General G, bivariate Moran's I and join counts, each with its analytic expectation, variance, z-score and normal p-value (<code>alternative</code>, default two-sided).</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUHotSpotAnalysis</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpuhotspotanalysis-and-gpulocalmoran">Contract</a></td>
<td>Getis-Ord Gi* local hot spot analysis on caller-supplied spatial weights.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUInhomogeneousPointPattern</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/point-process#intensity-and-polygon-corrections">Contract</a></td>
<td>Polygon-window intensity, inhomogeneous K and pair correlation with border, translation or isotropic correction.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUJacquezTest</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-dynamics#gpunearrepeatknox-gpulocalknox-and-gpujacqueztest">Contract</a></td>
<td>Jacquez k-nearest-neighbor test for space-time interaction (pointpats <code>jacquez</code>): the number <code>J</code> of (event, neighbor) pairs where the neighbor is among the <code>k</code> nearest events of the event in space (the <code>neighbors</code> list) and among its <code>k</code> nearest events in time.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUKnoxTest</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-dynamics#gpuknoxtest-and-gpumanteltest">Contract</a></td>
<td>Knox space-time interaction test (pointpats <code>Knox</code>): the number <code>X</code> of event pairs that are close in space (the <code>pairs</code> list) and also close in time (<code>/t_i - t_j/ &#x3C;= timeThreshold</code>), with the classic expectation and a Monte Carlo reference distribution.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPULatticeWeights</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-weights#gpulatticeweights">Contract</a></td>
<td>Regular-grid contiguity weights (the PySAL <code>lat2W</code> equivalent) written as a CSR.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPULISAMarkov</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-dynamics#gpuspatialmarkov-and-gpulisamarkov">Contract</a></td>
<td>LISA Markov (Rey 2001, giddy <code>LISA_Markov</code>): transition counts between local Moran quadrants of consecutive periods. Each period runs <code>GPULocalMoran</code> on its slice of <code>values</code> (moments and significance per period, as esda would per year), and a <code>GPUTransitionMatrix</code> counts moves between the states.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPULocalCategoryConfiguration</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/colocation-category-dependence-adaptive-density#gpulocalcategoryconfiguration">Contract</a></td>
<td>Tests undirected join counts and the Pearson discrepancy within a neighborhood at fixed local category frequencies.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPULocalCategoryDependence</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/colocation-category-dependence-adaptive-density#gpulocalcategorydependence">Contract</a></td>
<td>Local indicators for categorical data (LICD), local composition part: for each row, how many of its neighbours share its category, and how unusual that is against the category's global share.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPULocalGeary</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpulocalgeary">Contract</a></td>
<td>Local Geary <code>c_i = sum_j w_ij (z_i - z_j)^2</code>, where <code>z</code> is standardized by the population variance of the analysis rows.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPULocalKnox</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-dynamics#gpunearrepeatknox-gpulocalknox-and-gpujacqueztest">Contract</a></td>
<td>Local Knox statistic (pointpats <code>KnoxLocal</code>): for every event, the number of its spatial neighbors (the row of the <code>pairs</code> list) that are also close in time, <code>/t_i - t_j/ &#x3C;= timeThreshold</code>, with conditional permutation inference per event.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPULocalMoran</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpuhotspotanalysis-and-gpulocalmoran">Contract</a></td>
<td>Local Moran's I (LISA) on caller-supplied spatial weights, with an analytic z-score and HH/LL/HL/LH quadrants.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPULocalPermutationTest</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpulocalpermutationtest-and-gpuglobalpermutationtest">Contract</a></td>
<td>Conditional-permutation (pseudo p-value) inference for local Moran's I, local Geary (with the optional <code>classes</code> output), local Getis-Ord G / G*, local bivariate Moran, Lee's local L and the univariate and bivariate local join counts, all with the same conditional-randomization scheme.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPULocalSpatialHeteroscedasticity</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpulocalspatialheteroscedasticity">Contract</a></td>
<td>LOSH H_i = weightedMean_j(/y_j - weightedMean_k(y_k)/^a) / mean(residual^a).</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPULocationChangePoints</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/change-points-and-expectation-based-scan#per-location-change-points-gpulocationchangepoints">Contract</a></td>
<td>Per-location change points by unpruned optimal partitioning (Jackson et al.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPULOSHResidualPermutationTest</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/losh-residual-permutation#conditional-losh-residual-inference">Contract</a></td>
<td>Computes descriptive LOSH and tests its fixed normalized residual field by conditional sampling without replacement.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUMantelTest</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-dynamics#gpuknoxtest-and-gpumanteltest">Contract</a></td>
<td>Mantel test of space-time interaction (pointpats <code>Mantel</code>): the Pearson correlation <code>r</code> between spatial distances <code>d_ij</code> and absolute time differences <code>/t_i - t_j/</code> over the listed pairs <code>i &#x3C; j</code>, with a Monte Carlo reference from <code>P</code> swap-or-not permutations of the times.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUMapColoring</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-weights#gpumapcoloring">Contract</a></td>
<td>Greedy parallel graph coloring of polygon contiguity (Jones-Plassmann, largest degree first), so adjacent polygons never share a color: the classic "map coloring" for choropleth-free categorical maps.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUMultimodalAnalogueSearch</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpumultimodalanaloguesearch">Contract</a></td>
<td>Ranks geographic analogues by feature-block distance, with optional spatial filtering and a per-block explanation.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUMultipleTestingAdjustment</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpumultipletestingadjustment">Contract</a></td>
<td>Multiple-testing adjustment of per-row p-values on the GPU: Bonferroni, Holm, Benjamini-Hochberg and Benjamini-Yekutieli (see for the exact formulas, which match statsmodels <code>multipletests</code>).</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUMultivariateLocalGeary</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/statistical-expansion#local-variability">Contract</a></td>
<td>Mean across variables of row-standardized local Geary.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUNearestFeatureWeights</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-joins#gpunearestfeatureweights">Contract</a></td>
<td>Adapter from the k-nearest output of to a CSR: libpysal 4.15 <code>KNN</code> / <code>Graph.build_knn</code> for features of any kind (points, lines, polygons), with the join's exact geometry distances.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUNearRepeatKnox</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-dynamics#gpunearrepeatknox-gpulocalknox-and-gpujacqueztest">Contract</a></td>
<td>Near-repeat Knox table: for every cell of distance band by time band, the number of event pairs in the cell and a Monte Carlo p-value per cell. The pair counts are exact integers.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUNeighborhoodSummary</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpuneighborhoodsummary">Contract</a></td>
<td>Per-row summaries of a neighborhood over a CSR: the generalized spatial lag family (momepy <code>describe</code>, libpysal <code>lag_categorical</code>).</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUNeighborSearch</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-weights#gpuneighborsearch">Contract</a></td>
<td>Builds CSR neighborhoods from planar or longitude/latitude points. Choose k-nearest neighbors for fixed neighbor counts or radius mode for distance support; the spatial context defines distance units.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUObjectLineageChange</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/change-points-and-expectation-based-scan#gpuobjectlineagechange">Contract</a></td>
<td>Joins live lineage history to selected object IDs and publishes per-epoch observations and Bayesian change posteriors.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUOPTICS</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/point-process#optics-ordering">Contract</a></td>
<td>Exact bounded OPTICS with deterministic (reachability, input-row) frontier ties.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUPettittTest</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/change-points-and-expectation-based-scan#pettitt-test-gpupettitttest">Contract</a></td>
<td>Pettitt (1979) non-parametric single change point test per location. <code>U_t = sum_{i&#x3C;=t} sum_{j>t} sign(x_i - x_j)</code> runs in exact integers over the finite series (ties contribute 0; NaN is skipped), one invocation and <code>sliceCount^2</code> comparisons per cell. The p-value is the usual asymptotic approximation; it is two-sided.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUPoissonDiskSample</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/point-process#gpupoissondisksample">Contract</a></td>
<td>Seeded planar point sampling with minimum spacing and bounded coverage.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUPoissonDiskSampleElimination</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/point-process#gpupoissondisksampleelimination">Contract</a></td>
<td>Weighted elimination over supplied planar candidates, with exact-count status and retained source IDs.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUPointPatternEnvelope</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/point-process#simulation-curves-and-global-tests">Contract</a></td>
<td>Pointwise envelopes and global deviation or extreme-rank tests, with optional extreme-rank-length tie breaking.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUQuantileLISA</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/quantile-lisa#gpuquantilelisa">Contract</a></td>
<td>Univariate or multivariate selected-quantile conditional local join counts.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPURasterFalseDiscoveryRateMask</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpurasterfalsediscoveryratemask">Contract</a></td>
<td>Field significance of a p-value raster: the multiple-testing adjustment of every tested cell (<code>GPUMultipleTestingAdjustment</code>: Bonferroni, Holm, Benjamini-Hochberg, Benjamini-Yekutieli) and a significance mask <code>adjusted &#x3C;= alpha</code>, which is statsmodels' <code>reject</code>.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPURoseStatistic</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#additional-spatial-statistics-and-bounded-optimization">Contract</a></td>
<td>Directional or axial Rose statistic for planar line segments.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpaceTimeCrossCorrelation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/space-time-statistics#cross-correlation-per-location-gpuspacetimecrosscorrelation">Contract</a></td>
<td>Time-series cross-correlation per location over a set of lags (STX-02), with false discovery control across locations and lags.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpaceTimeHawkes</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/space-time-hawkes#gpuspacetimehawkes">Contract</a></td>
<td>Space-time Hawkes process fitted by expectation-maximization with bounded parent windows (Veen and Schoenberg 2008 for the EM; the exponential-Gaussian kernel is the fixed-kernel special case of the ETAS family, without magnitudes, which are later work).</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpaceTimeLocalMoran</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/space-time-statistics#lagged-and-differential-local-moran-gpuspacetimelocalmoran">Contract</a></td>
<td>Lagged and differential local Moran of one period of a space-time cube (STX-02).</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialBalancedSample</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/point-process#spatial-probability-sampling">Contract</a></td>
<td>Finite-point stratified spatially ordered probability sampling.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialEmpiricalBayesRates</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpuspatialempiricalbayesrates">Contract</a></td>
<td>Spatial (neighborhood-pooled) rate smoothing, matching PySAL esda 2.10 <code>smoothing.Spatial_Rate</code> and <code>smoothing.Spatial_Empirical_Bayes</code>.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialEntropy</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/geographical-detector-redcap-entropy#spatial-entropy-gpuspatialentropy-and-gpucategorypaircounts">Contract</a></td>
<td>Global spatial entropy of a categorical map over a weights graph: the Shannon entropy of the categories, the co-occurrence entropy of the category pairs at the links (Leibovici 2009) and the mutual information between a link's two category labels.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialLag</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-weights#gpuspatiallag">Contract</a></td>
<td>Spatial lag <code>lag_i = sum_j w_ij y_j</code> (PySAL <code>lag_spatial</code>) for a .</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialMarkov</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-dynamics#gpuspatialmarkov-and-gpulisamarkov">Contract</a></td>
<td>Spatial Markov (Rey 2001, giddy <code>Spatial_Markov</code>): transition counts of a variable's classes conditioned on the class of the spatial lag at the start of each transition.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialPearson</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpuspatialpearson-and-gpugammastatistic">Contract</a></td>
<td>Weighted Pearson correlation across directed spatial edges <code>(i,j)</code>: the weighted covariance of <code>x_i</code> and <code>y_j</code>, divided by their weighted edge standard deviations. This definition is bounded to <code>[-1, 1]</code>, is valid for asymmetric weights, and returns NaN for zero edge weight or variance.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialSampleLocalVariance</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/point-process#gpuspatialsamplelocalvariance">Contract</a></td>
<td>Local-neighborhood design variance of a Horvitz–Thompson total for one finite stratum.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialScanStatistic</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/change-points-and-expectation-based-scan#prospective-mode-of-gpuspatialscanstatistic">Contract</a></td>
<td>Kulldorff's spatial and space-time scan statistic (SaTScan; CARTO <code>DETECT_SPACETIME_ANOMALIES</code>) over zones, which are cells or points, with the Poisson, Bernoulli (Kulldorff 1997) or space-time permutation (Kulldorff et al. 2005) model.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialWeightsAlgebra</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-weights#gpuspatialweightsalgebra">Contract</a></td>
<td>Algebra on : set operations, higher orders, self weights, subgraphs and block weights, producing a new CSR on the GPU with a bounded output and an overflow flag.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialWeightsSummary</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-weights#gpuspatialweightssummary">Contract</a></td>
<td>Per-frame: weights and symmetryTolerance. Compile-time: view shapes and chunk layout.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialWeightsTransform</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-weights#gpuspatialweightstransform">Contract</a></td>
<td>Transforms spatial weights on the GPU: row standardization, binarization, distance kernels and symmetrization of a (the PySAL <code>transform</code> and <code>Kernel</code> equivalents).</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialWeightsTranspose</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-weights#gpuspatialweightstranspose">Contract</a></td>
<td>Per-frame: CSR contents and symmetryTolerance. Compile-time: view shapes, columnCount and which optional outputs are present. Numeric tolerances use the same GPUParameterBuffer layout as getGPUSpatialWeightsTransposeParameterValues.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSpatialWeightsValidation</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-weights#gpuspatialweightsvalidation">Contract</a></td>
<td>Checks the invariants on the GPU, for CSR that was built elsewhere and uploaded (producers in this package already guarantee them).</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUTransitionDiagnostics</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-dynamics#gputransitionmatrix">Contract</a></td>
<td>Diagnostics of a transition-count tensor: homogeneity of the conditional matrices, steady states of the pooled and conditional chains, and a minimum-cell-count count.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUTransitionMatrix</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-dynamics#gputransitionmatrix">Contract</a></td>
<td>Exact class transition counts across periods (giddy <code>Markov</code>): how many locations moved from class <code>a</code> at period <code>t</code> to class <code>b</code> at period <code>t + periodLag</code>, summed over all <code>t</code>, with row-normalized probabilities.</td>
</tr>
</tbody>
</table>
<h4 id="topology">Topology</h4>
<table>
<thead>
<tr>
<th>Entry</th>
<th>Exports</th>
<th>Reference</th>
<th>Input or calculation</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUBufferSurface</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpupolygonoverlay-and-gpubuffersurface">Contract</a></td>
<td>Builds polygon buffer surfaces for lines and polygons.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUBufferSurfaceWithMembership</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpubuffersurfacewithmembership">Contract</a></td>
<td>Builds bounded planar buffers with optional per-feature distances and dissolve, and pairs output polygons with original features that share interior area or length.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUCoverageDissolve</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-lines#gpucoveragedissolve">Contract</a></td>
<td>Dissolves a polygon coverage by label: GeoPandas <code>dissolve(by=..., method='coverage')</code> and Shapely <code>coverage_union_all</code> per label.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUCoverageSimplification</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-lines#gpucoveragesimplification">Contract</a></td>
<td>Gap-free polygon-coverage simplification (the Shapely <code>simplify_coverage</code> and PostGIS <code>ST_CoverageSimplify</code> idea): every arc shared by two polygons is simplified once, so both neighbours keep identical vertices along it.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUCoverageValidity</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-validity#gpucoveragevalidity">Contract</a></td>
<td>Validates a polygon coverage: Shapely <code>coverage_is_valid</code> and <code>coverage_invalid_edges</code> (GEOS <code>CoverageValidator</code>), reported per ring segment.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUGeometryPredicates</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-validity#gpugeometrypredicates">Contract</a></td>
<td>Returns source-aligned geometry predicates and structural counts. Use aligned geometry pairs for exact-coordinate equality; use a spatial predicate join to discover matching feature pairs.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUGeometryValidity</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-validity#gpugeometryvalidity">Contract</a></td>
<td>Computes a per-feature validity bitmask for polygons, multipolygons, linestrings and points: the GPU analog of the checks behind PostGIS <code>ST_IsValidDetail</code>, Shapely <code>explain_validity</code> and turf <code>kinks</code>. <code>issueCode</code> is diagnostic; optional <code>validity</code> can be used as the next operation's mask.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPULineNoding</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-cells#gpulinenoding-gpupolygonize-and-gpumakevalid">Contract</a></td>
<td>Nodes arbitrary finite planar linework and emits one atomic row for every segment between consecutive distinct noded vertices (a repeated vertex yields no zero-length row). Crossings, touches and both ends of collinear overlaps reuse the exact-or-uncertain predicates of <code>GPUSegmentIntersection</code> through <code>GPULineSplit</code>.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUMakeValid</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-cells#gpulinenoding-gpupolygonize-and-gpumakevalid">Contract</a></td>
<td>Topology repair that rebuilds valid polygons from arbitrary, possibly invalid polygon boundaries, independently for each source feature.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUPolygonize</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-cells#gpulinenoding-gpupolygonize-and-gpumakevalid">Contract</a></td>
<td>General bounded polygonization of planar linework.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUPolygonOverlay</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpupolygonoverlay-and-gpubuffersurface">Contract</a></td>
<td>General polygon Boolean overlay over a snap-rounded planar arrangement.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUPolygonOverlayWithMembership</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpupolygonoverlaywithmembership">Contract</a></td>
<td>Computes planar polygon overlay and pairs assembled polygons with original features that share interior area.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUProbabilisticGeometry</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpuprobabilisticgeometry">Contract</a></td>
<td>Evaluates distance, half-plane, segment-buffer and polygon probabilities for aligned planar pairs with isotropic Gaussian point error.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSegmentIntersection</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-validity#gpusegmentintersection">Contract</a></td>
<td>Finds every intersecting pair of line segments between two geometries, or within one.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUSegmentRingAssembly</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-cells#gpusegmentringassembly">Contract</a></td>
<td>Chains directed boundary segments into closed rings on the GPU.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>GPUWindingNumber</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/winding-number#gpuwindingnumber">Contract</a></td>
<td>Measures signed winding and thresholded containment against planar rings or oriented triangle meshes.</td>
</tr>
</tbody>
</table>
<h4 id="workflow">Workflow</h4>
<table>
<thead>
<tr>
<th>Entry</th>
<th>Exports</th>
<th>Reference</th>
<th>Input or calculation</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addCellFlowTopologyRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/expansion-recipes#cell-flow-topology">Contract</a></td>
<td>R11: preserves the original OD table and separately aggregates actual neighboring-cell flows.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addChangeOfSupportRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/recipes#addchangeofsupportrecipe">Contract</a></td>
<td>Change of support recipe: transfer values between two polygon zone systems by area.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addClusterAndOutlineRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/recipes#addclusterandoutlinerecipe">Contract</a></td>
<td>Cluster and outline recipe: DBSCAN clusters, per-cluster summaries, convex hulls and their area, perimeter and centroid.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addDasymetricRedistributionRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/recipes#recipe-settings-and-stage-props">Contract</a></td>
<td>Fractional source support -> ancillary eligibility -> weighted areal interpolation -> mass ledger.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addDrainageNetworkRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/expansion-recipes#drainage-network-analysis">Contract</a></td>
<td>One complete planar D8 domain; graph-owned outputs can feed rendering or explicit readback copies.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addExcessRiskRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/rate-mapping#rate-mapping-recipes">Contract</a></td>
<td>Appends observed/expected excess risk E_i / (P_i * sum(E) / sum(P)).</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addExposureByZoneRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/expansion-recipes#exposure-by-administrative-area">Contract</a></td>
<td>Denominators retain population with missing hazards; observed coverage is returned separately.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addFleetDwellRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/recipes#addfleetdwellrecipe">Contract</a></td>
<td>Fleet dwell recipe (stops variant): where do vehicles stop and for how long, per zone.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addFleetDwellZoneEventsRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-lines#gpuzoneevents">Contract</a></td>
<td>Fleet dwell recipe (zone events variant): enter and exit events of tracks against zones, dwell per (track, zone) and a per-zone roll-up.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addHotSpotAnalysisRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/recipes#addhotspotanalysisrecipe">Contract</a></td>
<td>Hot spot analysis recipe: points on a study area, or a raster, to Getis-Ord Gi* hot and cold spots, optionally confirmed by conditional permutation and colored by class breaks.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addInterpolationDiagnosticsRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/expansion-recipes#interpolation-diagnostics">Contract</a></td>
<td>Ordinary kriging and leave-one-out diagnostics, with no hidden fitting or readback.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addLocalFrameRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-lines#addlocalframerecipe">Contract</a></td>
<td>Select a bounded mean-sphere AEQD or WGS84 LAEA frame from a wrapped extent and run a row-preserving planar operation with inverse projection.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addLocalVariabilityRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/expansion-recipes#local-variability-comparison">Contract</a></td>
<td>Compare local mean association with local dispersion on the same explicit graph and complete input mask.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addPeriodComparisonRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/recipes#addperiodcomparisonrecipe">Contract</a></td>
<td>Period comparison recipe: two periods of events to a classified, colored change map.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addPointsInPolygonsChoroplethRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/recipes#addpointsinpolygonschoroplethrecipe">Contract</a></td>
<td>Points-in-polygons choropleth recipe: points to a per-polygon statistic to class breaks to colors.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addRasterZonalDistributionRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/expansion-recipes#zonal-distributions">Contract</a></td>
<td>Whole-cell, unweighted distributions, with native-band validity and calibration applied first.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addRateClusterMapRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/recipes#addrateclustermaprecipe">Contract</a></td>
<td>Rate cluster map recipe: counts and populations to significant local Moran clusters of empirical-Bayes rates, colored by quadrant (esda <code>Moran_Local_Rate</code>).</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addRegionalRasterChangeRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/expansion-recipes#regional-raster-change">Contract</a></td>
<td>Two-period raster differences over common support, with independently reported coverage.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addRegressionKrigingRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/interpolation-expansion#addregressionkrigingrecipe">Contract</a></td>
<td>OLS point trend plus local simple kriging of residuals, with conditional residual variance.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addShorelineChangeRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/recipes#addshorelinechangerecipe">Contract</a></td>
<td>Casts directed planar transects, selects the most seaward crossing on each acquisition, and estimates signed endpoint and ordinary regression rates for up to 64 dates.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addSpaceTimeHotSpotsRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#addspacetimehotspotsrecipe">Contract</a></td>
<td>Space-time hot spot recipe: timestamped events to an ArcGIS-style emerging hot spot map.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addSpatialRateRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/rate-mapping#rate-mapping-recipes">Contract</a></td>
<td>Appends scale * (E_i + sum neighbors E) / (P_i + sum neighbors P), never an average of rates.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addSpatialRegressionRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/recipes#addspatialregressionrecipe">Contract</a></td>
<td>Spatial regression recipe: OLS, spatial dependence diagnostics on its residuals, a GPU-written specification decision, a residual local Moran map, and optionally geographically weighted local fits.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addStraightLineCatchmentsRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/recipes#addstraightlinecatchmentsrecipe">Contract</a></td>
<td>Straight-line catchments recipe: nearest-facility zones on a raster and what falls in each.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addSurfacePreparationRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/expansion-recipes#surface-preparation-with-provenance">Contract</a></td>
<td>Continuous-surface repair with original validity and independent fill/filter provenance.</td>
</tr>
<tr>
<td><code>gpu-spatial-analysis</code></td>
<td><code>addZonalDistributionRecipe</code></td>
<td><a href="/luma-contributors/docs/api/gpu-spatial-analysis/expansion-recipes#zonal-distributions">Contract</a></td>
<td>Assigns each point to one feature (the join's deterministic ownership rule), then computes unweighted zone distributions.</td>
</tr>
</tbody>
</table>
<h2 id="browse-by-data-and-task">Browse by data and task</h2>
<p>These chooser links mirror the sidebar and point to the task guides. Coverage and recordings stay
with their related task groups.</p>
<h3 id="start-and-choose">Start and choose</h3>
<ul>
<li><a href="/luma-contributors/docs/api/model">Analysis model</a></li>
</ul>
<h3 id="analysis-core-chooser">Analysis core chooser</h3>
<ul>
<li><a href="/luma-contributors/docs/api/analysis-core/fitting-kernels">Shared fitting kernels</a></li>
<li><a href="/luma-contributors/docs/api/analysis-core/dirty-region-invalidation">Dirty-region invalidation</a></li>
<li><a href="/luma-contributors/docs/api/analysis-core/ensemble-kalman-filter">Ensemble Kalman filter</a></li>
<li><a href="/luma-contributors/docs/api/analysis-core/ensemble-kalman-filter#gpuparticlefilterlocalization">Particle-filter localization</a></li>
<li><a href="/luma-contributors/docs/api/analysis-core/neural-kernels">Neural compute kernels</a></li>
<li><a href="/luma-contributors/docs/api/analysis-core/active-sets">GPU active sets</a></li>
<li><a href="/luma-contributors/docs/api/analysis-core/certified-decision">Certified float32 decisions</a></li>
</ul>
<h3 id="spatial-analysis-chooser">Spatial analysis chooser</h3>
<h4 id="spatial-analysis-start-and-choose">Spatial analysis: Start and choose</h4>
<ul>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis">GPU Spatial Analysis</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/concepts">"GPU Spatial Analysis concepts"</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/analysis-experience">Analysis experience vocabulary</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators">Selected spatial operator families</a></li>
</ul>
<h4 id="spatial-analysis-join-and-select">Spatial analysis: Join and select</h4>
<ul>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-joins">"GPU Spatial Analysis: Spatial joins"</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-validity">"GPU Spatial Analysis: Geometry validity &#x26; intersections"</a></li>
</ul>
<h4 id="spatial-analysis-measure-and-construct-geometry">Spatial analysis: Measure and construct geometry</h4>
<ul>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry">"GPU Spatial Analysis: Geometry utilities"</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/winding-number">Winding number</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-lines">"GPU Spatial Analysis: Lines &#x26; trajectories"</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/geodesic-precision">Geodesic precision (CR01)</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/global-coordinates">Global coordinates, spherical geometry and S2 analysis</a></li>
<li><a href="/luma-contributors/docs/api/gpu-geometry-refinement">GPU geometry refinement</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/geometry-refinement-lenses">Geometry refinement computation lenses</a></li>
</ul>
<h4 id="spatial-analysis-build-neighborhoods-and-cells">Spatial analysis: Build neighborhoods and cells</h4>
<ul>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-weights">"GPU Spatial Analysis: Spatial weights"</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/gpu-analysis-contiguity-statistics">GPUAnalysisContiguityStatistics</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/chunked-spatial-weights-transpose">GPUChunkedSpatialWeightsTranspose</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/spatial-weights-audit">Spatial weights helper conventions</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-cells">"GPU Spatial Analysis: Cells (DGGS)"</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/healpix-cells-dggs-json">HEALPix cells and DGGS-JSON zone data</a></li>
</ul>
<h4 id="spatial-analysis-test-spatial-patterns">Spatial analysis: Test spatial patterns</h4>
<ul>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics">"GPU Spatial Analysis: Spatial statistics"</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/quantile-lisa">GPUQuantileLISA</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/geographical-detector-redcap-entropy">Geographical detector, constrained single linkage, spatial entropy and the contiguity-order correlogram</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/colocation-category-dependence-adaptive-density">Colocation quotient, local category dependence and adaptive-bandwidth density</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/losh-residual-permutation">Conditional LOSH residual inference</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/gpu-dorling-cartogram">GPUDorlingCartogram</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/gpu-flow-cartogram">GPUFlowCartogram</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/gpu-cartogram-quality-report">GPUCartogramQualityReport</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/rate-mapping">Rate mapping recipes</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/point-process">Point process contributors</a></li>
</ul>
<h4 id="spatial-analysis-estimate-and-validate">Spatial analysis: Estimate and validate</h4>
<ul>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-density">"GPU Spatial Analysis: Density &#x26; interpolation"</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-regression">"GPU Spatial Analysis: Regression"</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/adaptive-generalized-gwr">Adaptive generalized geographically weighted regression</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/panel-fixed-effects">Spatial panel unit fixed effects</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/instrumental-variables-covariance">Instrumental-variable robust covariance</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/scoring-rules">Proper scoring rules</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/sinkhorn-divergence">Sinkhorn divergence between spatial distributions (STM-09)</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/sinkhorn-divergence#gpupointcloudsinkhorn">Point-cloud Sinkhorn transport</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/interpolation-expansion">Bounded GPU interpolation and simulation</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/vecchia-likelihood">Vecchia likelihood (STM-07)</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/gaussian-random-field">Gaussian random fields</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/coverage-statistics">Bounded statistical estimation and validation</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/spatial-validation-advanced">Spatial fold designs and nested interpolation validation</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/interpolation-lenses">Executable interpolation lenses</a></li>
</ul>
<h4 id="spatial-analysis-analyze-change-over-time">Spatial analysis: Analyze change over time</h4>
<ul>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/temporal-context">Temporal context</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/coverage-statistics#gpuspatialsyntheticcontrol">Synthetic control and spillover difference-in-differences</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/space-time-statistics">Space-time weights, lagged and differential local Moran, cross-correlation</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/space-time-clustering">Space-time clustering</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/space-time-density-and-k-function">Space-time kernel density, relative risk, K function and Diggle test</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/change-points-and-expectation-based-scan">Change points and the expectation-based scan</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/space-time-hawkes">Space-time Hawkes process (STM-08)</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-dynamics">"GPU Spatial Analysis: Distribution dynamics &#x26; space-time tests"</a></li>
</ul>
<h4 id="spatial-analysis-analyze-tracks-and-accessibility">Spatial analysis: Analyze tracks and accessibility</h4>
<ul>
<li>
<p><a href="/luma-contributors/docs/api/gpu-spatial-analysis/home-ranges-and-recursions">Home ranges and trajectory recursions</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-spatial-analysis/movement-semantics">Movement semantics</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-spatial-analysis/finite-size-lyapunov">Finite-size Lyapunov exponent</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-spatial-analysis/track-similarity-measures">Track similarity: EDR, ERP, SSPD and bounded search</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-spatial-analysis/movement-coverage">Trajectory estimation, restriction and search</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-accessibility">"GPU Spatial Analysis: Accessibility &#x26; change of support"</a></p>
</li>
</ul>
<h4 id="spatial-analysis-compose-urban-and-landscape-workflows">Spatial analysis: Compose urban and landscape workflows</h4>
<ul>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/recipes">"GPU Spatial Analysis: Recipes"</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/expansion-recipes">Geospatial workflow recipes</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/dasymetric-redistribution">Dasymetric redistribution</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/urban-morphology">Urban morphology recipes</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/landscape-ecology">Landscape ecology recipes</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/urban-ecology-lenses">Urban morphology and landscape ecology computation lenses</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/expansion-lenses">Geospatial expansion computation lenses</a></li>
</ul>
<h4 id="spatial-analysis-coordinate-and-capability-coverage">Spatial analysis: Coordinate and capability coverage</h4>
<ul>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/spatial-frames">Spatial frames</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/coverage-expansion">Geospatial coverage expansion</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/statistical-expansion">Local variability, point patterns and spatial regression extensions</a></li>
</ul>
<h3 id="network-chooser">Network chooser</h3>
<h4 id="network-start-and-choose">Network: Start and choose</h4>
<ul>
<li><a href="/luma-contributors/docs/api/gpu-network">GPU Network</a></li>
<li><a href="/luma-contributors/docs/api/gpu-network/concepts">"GPU Network concepts"</a></li>
<li><a href="/luma-contributors/docs/api/gpu-network/operators">"GPU Network operators"</a></li>
</ul>
<h4 id="network-route-and-measure-access">Network: Route and measure access</h4>
<ul>
<li>
<p><a href="/luma-contributors/docs/api/gpu-network/network-time-geography">Network time geography</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-network/alternative-routes">Alternative routes</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-network/overture-transportation-extract">Overture transportation extracts</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-network/k-shortest-paths">K-shortest simple paths</a></p>
</li>
</ul>
<h4 id="network-analyze-topology-and-spatial-patterns">Network: Analyze topology and spatial patterns</h4>
<ul>
<li><a href="/luma-contributors/docs/api/gpu-network/louvain">GPUNetworkLouvain</a></li>
<li><a href="/luma-contributors/docs/api/gpu-network/visibility-graph">Visibility graph and network centrality</a></li>
<li><a href="/luma-contributors/docs/api/gpu-network/expansion">Network structure, routes and spatial topology extensions</a></li>
<li><a href="/luma-contributors/docs/api/gpu-network/point-process">Network point processes</a></li>
</ul>
<h4 id="network-analyze-movement-and-flows">Network: Analyze movement and flows</h4>
<ul>
<li>
<p><a href="/luma-contributors/docs/api/gpu-network/origin-destination-flow-models">Origin-destination flow models</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-network/map-matched-edge-volumes">Map-matched edge volumes</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-network/network-movement-coverage">Bounded network optimization and trajectory analysis</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-network/network-movement-benchmarks">Network and movement measurements</a></p>
</li>
</ul>
<h4 id="network-inspect-recorded-outputs-and-status">Network: Inspect recorded outputs and status</h4>
<ul>
<li><a href="/luma-contributors/docs/api/gpu-network/status-oracles">"Network status and count checks"</a></li>
</ul>
<h3 id="terrain-chooser">Terrain chooser</h3>
<h4 id="terrain-start-and-choose">Terrain: Start and choose</h4>
<ul>
<li><a href="/luma-contributors/docs/api/gpu-terrain">GPU Terrain</a></li>
<li><a href="/luma-contributors/docs/api/gpu-terrain/concepts">"GPU Terrain concepts"</a></li>
<li><a href="/luma-contributors/docs/api/gpu-terrain/operators">"GPU Terrain operators"</a></li>
</ul>
<h4 id="terrain-route-water-and-compare-surfaces">Terrain: Route water and compare surfaces</h4>
<ul>
<li><a href="/luma-contributors/docs/api/gpu-terrain/height-above-drainage">Height above drainage over D-infinity flow</a></li>
<li><a href="/luma-contributors/docs/api/gpu-terrain/terrain-processing">Terrain processing</a></li>
<li><a href="/luma-contributors/docs/api/gpu-terrain/expansion-lenses">Terrain hydrology recordings</a></li>
</ul>
<h4 id="terrain-inspect-recorded-outputs-and-status">Terrain: Inspect recorded outputs and status</h4>
<ul>
<li><a href="/luma-contributors/docs/api/gpu-terrain/output-oracles">Terrain output oracles</a></li>
<li><a href="/luma-contributors/docs/api/gpu-terrain/status-and-count-evidence">Terrain status and count evidence</a></li>
</ul>
<h3 id="raster-analysis-chooser">Raster analysis chooser</h3>
<h4 id="raster-analysis-start-and-choose">Raster analysis: Start and choose</h4>
<ul>
<li><a href="/luma-contributors/docs/api/gpu-raster">Raster analysis</a></li>
<li><a href="/luma-contributors/docs/api/gpu-raster/operations">Raster analysis operations</a></li>
<li><a href="/luma-contributors/docs/api/gpu-raster/operations-analysis">GPURaster analysis contributors</a></li>
<li><a href="/luma-contributors/docs/api/gpu-raster/training-samples">Spatially blocked raster training samples</a></li>
</ul>
<h4 id="raster-analysis-prepare-surfaces-and-geometry">Raster analysis: Prepare surfaces and geometry</h4>
<ul>
<li><a href="/luma-contributors/docs/api/gpu-raster/expansion">Raster, terrain and geometry expansion</a></li>
<li><a href="/luma-contributors/docs/api/gpu-raster/contrast-equalization">Raster contrast equalization</a></li>
<li><a href="/luma-contributors/docs/api/gpu-raster/fill-nodata">Nodata filling</a></li>
<li><a href="/luma-contributors/docs/api/gpu-raster/tile-reprojection">GPURasterTileReprojection</a></li>
<li><a href="/luma-contributors/docs/api/gpu-raster/label-surface-nets">Label surface nets</a></li>
<li><a href="/luma-contributors/docs/api/gpu-raster/expansion-lenses">Raster operation recordings</a></li>
</ul>
<h4 id="raster-analysis-summarize-zones-and-local-structure">Raster analysis: Summarize zones and local structure</h4>
<ul>
<li><a href="/luma-contributors/docs/api/gpu-raster/fractional-zonal-distribution">GPURasterFractionalZonalDistribution</a></li>
<li><a href="/luma-contributors/docs/api/gpu-raster/fractional-categorical-statistics">GPURasterFractionalCategoricalStatistics</a></li>
<li><a href="/luma-contributors/docs/api/gpu-raster/focal-pairs">Focal cross-band statistics</a></li>
<li><a href="/luma-contributors/docs/api/gpu-raster/raster-patches">Raster patch metrics and sieving</a></li>
<li><a href="/luma-contributors/docs/api/gpu-raster/isolines-tiles">GPUIsolines: seam-safe tiles and vector overlays</a></li>
<li><a href="/luma-contributors/docs/api/gpu-raster/spectral-filter">Spectral raster filtering</a></li>
</ul>
<h4 id="raster-analysis-compare-spectra-and-embeddings">Raster analysis: Compare spectra and embeddings</h4>
<ul>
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
<p><a href="/luma-contributors/docs/api/gpu-raster/segment-anything#gpuvideosegmentanything">Promptable video segmentation</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/segment-anything#addinstancesegmentationrecipe">Tiled instance segmentation</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/image-feature-match">Sparse image feature matching</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/image-geometry">Monocular metric image geometry</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/depth-odometry">Depth-assisted frame odometry</a></p>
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
<p><a href="/luma-contributors/docs/api/gpu-raster/neural-field">Raster neural fields</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/representation-error">Raster reconstruction error</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/remote-sensing">Bounded remote-sensing contributors</a></p>
</li>
</ul>
<h4 id="raster-analysis-analyze-time-and-transport">Raster analysis: Analyze time and transport</h4>
<ul>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/raster-diffusion">Raster diffusion</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/acoustic-wave-field">Acoustic wave propagation</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/wave-refraction">Wave refraction and breaking</a></p>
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
<p><a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpureactiondiffusion">Gray–Scott reaction–diffusion</a></p>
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
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/raster-time-series">Raster time series</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/raster-change-monitoring">Raster change monitoring</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-raster/raster-eof-analysis">Raster EOF analysis and lagged correlation</a></p>
</li>
</ul>
<h3 id="dataframe-analysis-chooser">Dataframe analysis chooser</h3>
<ul>
<li>
<p><a href="/luma-contributors/docs/api/gpu-dataframe-analysis">GPU Dataframe analysis contributors</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-dataframe-analysis#gpustreamingwindowaggregation">Streaming window aggregation</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/dataframe-analysis/coregionalization-fit">GPUCoregionalizationFit</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-regression#gpuspatialpanelerrorrandomeffectsmaximumlikelihood">Random-effects spatial panel error</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/forest-inference">Forest inference</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/gpu-dataframe-analysis#gpupermutationimportance">Permutation feature importance</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/variable-standardization">GPUVariableStandardization</a></p>
</li>
</ul>
<h3 id="geospatial-chooser">Geospatial chooser</h3>
<ul>
<li><a href="/luma-contributors/docs/api/geospatial">Geospatial analysis</a></li>
<li><a href="/luma-contributors/docs/api/geospatial#gpuadaptives2predicatefilter">Adaptive S2 predicates</a></li>
<li><a href="/luma-contributors/docs/api/geospatial#cpus2coveringminimizationoperation">Budgeted S2 covering minimization</a></li>
<li><a href="/luma-contributors/docs/api/geospatial#gpugeoparquettable">GeoParquet ingestion</a></li>
</ul>
<h3 id="point-cloud-analysis-chooser">Point cloud analysis chooser</h3>
<ul>
<li><a href="/luma-contributors/docs/api/pointcloud-analysis">Point cloud analysis</a></li>
</ul>
<h3 id="gaussian-splat-analysis-chooser">Gaussian splat analysis chooser</h3>
<ul>
<li><a href="/luma-contributors/docs/api/splat-analysis">Gaussian splat analysis</a></li>
<li><a href="/luma-contributors/docs/api/splat-analysis#gpusplatwalkablesurface">Walkable floors and capsule clearance</a></li>
<li><a href="/luma-contributors/docs/api/splat-analysis#gpusplattransportmorph">Gaussian splat transport morphing</a></li>
<li><a href="/luma-contributors/docs/api/splat-analysis#gpusplatblockedtransportmorph">Gaussian splat transport within compatibility blocks</a></li>
<li><a href="/luma-contributors/docs/api/splat-analysis#gpusplatmeasurement">Splat surface area, geometric distances and signed distance fields</a></li>
<li><a href="/luma-contributors/docs/api/splat-analysis#gpudepthterrainanchor">Calibrate monocular depth against terrain and lift foreground splats</a></li>
</ul>
<h3 id="computation-records-and-views-chooser">Computation records and views chooser</h3>
<ul>
<li>
<p><a href="/luma-contributors/docs/api/computation-record">Computation record</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/computation-views">Computation views authoring guide</a></p>
</li>
<li>
<p><a href="/luma-contributors/docs/api/computation-views#resident-selection-masks">GPU resident selection masks</a></p>
</li>
</ul>
<h3 id="shared-guides">Shared guides</h3>
<ul>
<li><a href="/luma-contributors/docs/api">Analysis modules</a></li>
<li><a href="/luma-contributors/docs/api/operation-forms-and-cpu-twins">Operation forms and CPU twins</a></li>
<li><a href="/luma-contributors/docs/api/reused-analysis-preparation">Source topology and wide numeric profiling</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis-cross-reference">GPU spatial analysis cross-reference</a></li>
</ul>
<h3 id="recordings-index">Recordings index</h3>
<p>Browse <a href="/luma-contributors/explore/">all recorded computations</a> or open task-specific collections below. Each
recording sits beside the corresponding operation contract; absence of a recording is not absence
of an export.</p>
<ul>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/expansion-lenses">Geospatial expansion computation lenses</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/geometry-refinement-lenses">Geometry refinement computation lenses</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/interpolation-lenses">Executable interpolation lenses</a></li>
<li><a href="/luma-contributors/docs/api/gpu-spatial-analysis/urban-ecology-lenses">Urban morphology and landscape ecology computation lenses</a></li>
<li><a href="/luma-contributors/docs/api/gpu-network/status-oracles">"Network status and count checks"</a></li>
<li><a href="/luma-contributors/docs/api/gpu-terrain/expansion-lenses">Terrain hydrology recordings</a></li>
<li><a href="/luma-contributors/docs/api/gpu-terrain/output-oracles">Terrain output oracles</a></li>
<li><a href="/luma-contributors/docs/api/gpu-raster/expansion-lenses">Raster operation recordings</a></li>
</ul>`};export{e as default};