var e={slug:`api/model`,title:`Analysis model`,html:`<h1 id="analysis-model">Analysis model</h1>
<p>Find an analysis, then choose how to run it. Start with the <a href="/luma-contributors/docs/api#find-an-operation">task chooser</a>
or look up a known method in the <a href="/luma-contributors/docs/api/analysis-catalog">analysis catalog</a>. Check the operator's
reference for its available forms, input formats, output layout and limits.</p>
<h2 id="choose-how-to-run-it">Choose how to run it</h2>
<table>
<thead>
<tr>
<th>Form</th>
<th>When to use it</th>
</tr>
</thead>
<tbody>
<tr>
<td>GPU contributor</td>
<td>Use a class whose <code>getCommandNodes(graph)</code> declares work on a <code>GPUCommandGraph</code> when you have GPU views and want to control allocation and submission. <a href="/luma-contributors/docs/api/gpu-spatial-analysis/concepts#running-contributors">Running contributors</a></td>
</tr>
<tr>
<td>GPU operation</td>
<td>Use a <code>GPU…Operation</code> when a <code>GPUGraph</code> should resolve named values and plan intermediate storage for the same GPU algorithm. <a href="/luma-contributors/docs/api/operation-forms-and-cpu-twins#the-same-fit-inside-a-graph">Graph walkthrough</a></td>
</tr>
<tr>
<td>CPU operation</td>
<td>Use a <code>CPU…Operation</code> for a named-value CPU stage when its workload and the cost of transfers at CPU/GPU boundaries suit CPU execution. <a href="/luma-contributors/docs/api/operation-forms-and-cpu-twins#choosing-cpu-or-gpu">Choosing CPU or GPU</a></td>
</tr>
<tr>
<td>CPU function</td>
<td>Call <code>compute…OnCPU</code> directly when your inputs are host arrays and you want a host result. <a href="/luma-contributors/docs/api/operation-forms-and-cpu-twins#variogram-fitting-without-a-graph">CPU walkthrough</a></td>
</tr>
<tr>
<td>Recipe</td>
<td>Use an <code>add…Recipe</code> when you want a predefined workflow on your command graph. Check its return type for outputs and diagnostics. <a href="/luma-contributors/docs/api/gpu-spatial-analysis/recipes">Recipe examples</a></td>
</tr>
</tbody>
</table>
<h2 id="own-the-resources-and-submission">Own the resources and submission</h2>
<p>For the direct GPU path, your application creates the <code>GPUCommandGraph</code> on a WebGPU device it
creates or borrows. It imports input and output buffers, whose owners retain them, and the compiled
graph manages its transient storage. The application compiles the graph, encodes its commands and
submits them on the device. Read results after submission. Destroy the compiled graph first, then
any contributor-owned resources and the buffers you allocated. The owner of a borrowed device
keeps responsibility for that device. <a href="/luma-contributors/docs/api/operation-forms-and-cpu-twins#point-density-from-device-to-readback">Device-to-readback walkthrough</a>
· <a href="/luma-contributors/docs/api/gpu-spatial-analysis/concepts#running-contributors">Contributor cleanup</a>
· <a href="/luma-contributors/docs/api#using-a-deck-owned-device">Borrowing Deck's device</a></p>
<p>For a mixed logical graph, the application supplies the device and binds inputs. <code>compiled.run()</code>
submits GPU stages as needed, and returned output vectors belong to the caller.
<a href="/luma-contributors/docs/api/operation-forms-and-cpu-twins#the-same-fit-inside-a-graph">Mixed graph walkthrough</a></p>
<p>A <code>GraphDataView</code> identifies a range of a graph buffer with a byte offset, a format and a length
in rows. A <code>float32x2</code> row has two float components. A port groups or names the views used for a
particular input or output. <a href="/luma-contributors/docs/api/operation-forms-and-cpu-twins#point-density-from-device-to-readback">View setup</a>
· <a href="/luma-contributors/docs/api/gpu-spatial-analysis/concepts#shared-ports-status-and-planning">Shared ports</a></p>
<h2 id="bind-inputs-and-read-results">Bind inputs and read results</h2>
<p>Pass input views, settings and writable destinations as constructor props. Check the reference for
the views you must allocate and for any output the producer publishes as a readable port. After
<code>graph.add(contiguity)</code>, pass <code>contiguity.outputWeights</code> to the consumer, where <code>contiguity</code> is your
<code>GPUContiguityWeights</code> instance. It carries the views, weights metadata and loss evidence together.
<a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-weights#gpucontiguityweights">Contiguity weights</a></p>
<p>Use one <code>uint32</code> row for each scalar output status flag or integer count. For measured scalars,
use the operator's declared format. In splat change detection, <code>gainVolume</code> and <code>lossVolume</code> each
use one <code>float32</code> row. <a href="/luma-contributors/docs/api/splat-analysis#gpusplatchangedetection">Change detection</a></p>
<p>For compact outputs, <code>overflow</code> reports final output truncation and the documented live count
bounds the readable prefix. <code>candidateOverflow</code> can report earlier capacity loss, including
inherited loss. <code>iterationLimitReached</code> reports an exhausted iteration budget before convergence.
A <code>complete</code> value of <code>1</code> certifies the result or stage named by the producer. Status views can
share an allocation where the operator permits it. Population support alignment exposes named
stage views into one packed destination. <a href="/luma-contributors/docs/api/gpu-spatial-analysis/concepts#conventions">Shared status</a>
· <a href="/luma-contributors/docs/api/gpu-spatial-analysis/urban-ecology-lenses#addpopulationsupportalignmentrecipe">Population support alignment</a>
· <a href="https://github.com/visgl/luma-contributors/blob/master/dev-docs/contributor-contract.md#1-shape">Packed destination contract</a></p>
<p><code>describeGPUSpatialWeights</code> preserves inherited completeness and loss views. A supplied zero
weights certificate suppresses permutation inference even when both inherited capacity flags are
clear. Derived weights use <code>candidateOverflow</code> for capacity loss. A failed input certificate
clears <code>outputWeights.status.complete</code> and sets the optional caller-owned
<code>output.status.inputIncomplete</code>. The permutation tests use <code>invalidInput</code> for invalid draw counts.
<a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-weights#spatial-weights">Spatial weights</a>
· <a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpulocalpermutationtest-and-gpuglobalpermutationtest">Permutation tests</a></p>
<p>Splat fusion reports upstream capacity loss in <code>candidateOverflow</code>, projection precision culls in
<code>precisionCullCount</code> and invalid live settings in <code>invalidParameters</code>. <code>nonfiniteDepthCount</code> counts
voxel lookups that find a nonfinite depth at a pixel marked valid. Fusion's <code>complete</code> certifies only
the current submission.
<a href="/luma-contributors/docs/api/splat-analysis#gpusplattsdffusion">Splat fusion</a></p>
<h2 id="supply-the-context">Supply the context</h2>
<ul>
<li><strong>Spatial context</strong> answers how to interpret coordinates and measure distance or area in the
applicable frame and units. <a href="/luma-contributors/docs/api/gpu-spatial-analysis/spatial-frames">Spatial frames</a></li>
<li><strong>Temporal context</strong> answers how to interpret timestamps, their encoding and units, and the time
axis when the calculation uses one. <a href="/luma-contributors/docs/api/gpu-spatial-analysis/temporal-context">Temporal context</a></li>
<li><strong>Raster grid</strong> answers where each row and column lands in world coordinates and how many cells
the raster has along each axis. Check alignment before extracting bands for a joint calculation.
<a href="/luma-contributors/docs/api/gpu-raster#check-alignment-before-extracting-bands">Raster alignment</a></li>
</ul>
<h2 id="connect-producer-and-consumer-views">Connect producer and consumer views</h2>
<h3 id="gpuindexedmesh"><code>GPUIndexedMesh</code></h3>
<p>From <code>@luma-contributors/analysis/analysis-core</code>, <code>new GPUIndexedMesh(id, port)</code> validates the
layout of a caller-owned indexed triangle mesh. Its <code>descriptor</code> has <code>kind: 'mesh'</code> and describes
packed <code>float32x3</code> positions and packed <code>uint32x3</code> triangles. Each live triangle contains three
zero-based indices into the live position prefix. <code>normals</code> is an optional packed <code>float32x3</code>
view with the position capacity and axis order. Optional <code>vertexSourceRows</code> and
<code>triangleSourceRows</code> are packed <code>uint32</code> views with the corresponding vertex or triangle
capacity. Source rows belong to the producer's source domain, with <code>0xffffffff</code> for an unknown
row. The port takes one packed view per field, and each capacity fits in <code>uint32</code>.</p>
<p>Supply six one-row <code>uint32</code> status views. <code>vertexCount</code> and <code>count</code> delimit the readable vertex
and triangle prefixes. <code>requiredVertexCount</code> and <code>requiredCount</code> give the sizes needed before
capacity limits. <code>overflow</code> reports dropped rows, and <code>complete</code> carries the producer's
certificate at its documented scope. Check any geometry assumptions of the downstream
algorithm, including winding, watertightness and numerical limits, separately. The caller owns
the views and buffers and controls submission and readback.</p>
<p>Supply <code>iterationCount</code>, <code>converged</code> and <code>iterationLimitReached</code> together when the producer
reports smoothing status. They give the sweeps executed, whether smoothing converged and whether
the budget was exhausted with provisional positions. Label surface nets supplies all three
words, with zeroes when smoothing is disabled. Its <code>complete</code> word certifies extraction
coverage.</p>
<p>Import these mesh mappings from <code>@luma-contributors/analysis/gpu-spatial-analysis</code>.
Each producer mapping takes <code>(id, output, frame)</code> and borrows the existing views.</p>
<table>
<thead>
<tr>
<th>Producer mapping</th>
<th>Stored frame and companions</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>getGPUVolumeIsosurfaceMesh</code></td>
<td>XYZ after applying lattice origin and spacing, with gradient normals and extraction cube rows in <code>triangleSourceRows</code>. The face-decider and MC33 routes share the layout.</td>
</tr>
<tr>
<td><code>getGPULabelSurfaceNetsMesh</code></td>
<td>Local unit sample-index XYZ, with owning cell rows in <code>triangleSourceRows</code> and smoothing status. Interface label pairs stay on the producer output.</td>
</tr>
<tr>
<td><code>getGPUTerrainAdaptiveMesh</code></td>
<td>Affine XY and elevation Z, with <code>vertices</code> mapped to <code>positions</code> and DEM sample rows in <code>vertexSourceRows</code>. Terrain validity, approximation and hierarchy iteration diagnostics stay on the producer output.</td>
</tr>
</tbody>
</table>
<p>Declare the frame of the stored positions, in storage axis order. <code>frame.origin</code> describes the
world location of stored zero. Isosurface positions already include the lattice origin, and
terrain positions already include the raster affine translation.</p>
<p><code>mesh.getLiveViews(graph, statusValues)</code> borrows exact-length geometry and companion views for
one submission. It preserves their buffer handles and byte offsets, and returns the status
snapshot, including any loss evidence. All supplied view handles must belong to <code>graph</code>. For a
separate consumer graph, import the same caller-owned GPU buffers there and construct the mesh
port with that graph's handles.</p>
<p>Read fresh status words after every producer submission, including empty meshes and unchanged
counts. Pass that snapshot to the consumer mapping before encoding. Reuse a compiled consumer
when the mapping accepts the new snapshot and the live lengths match. Rebuild for changed
accepted lengths and skip encoding on refusal. Keep the snapshot and its geometry coherent
through consumer submission by scheduling subsequent producer writes after the consumer on the
queue.</p>
<p><code>getGPUIndexedMeshDifferentialInputs(graph, mesh, statusValues, expectedFrame, options?)</code>
returns <code>positions</code>, <code>triangles</code> and <code>spatialContext</code> for
<a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpumeshdifferentialoperators"><code>GPUMeshDifferentialOperators</code></a>.
It requires 3–65,535 live vertices and 1–131,072 live triangles. Size consumer arrays from the
returned lengths.</p>
<p><code>getGPUIndexedMeshVoxelizationInputs(graph, mesh, statusValues, expectedFrame, options)</code> returns
<code>input</code> and <code>spatialContext</code> for
<a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpuvolumevoxelization"><code>GPUVolumeVoxelization</code></a>.
Supply <code>mode</code> (<code>surface</code> or <code>solid</code>) and <code>candidateCapacity</code> in <code>options</code>. The live triangle
view becomes <code>input.indices</code>. A complete empty mesh clears occupancy and density when the
voxelizer runs. The voxel grid must use the same stored coordinates and scale as the mesh.
Both handoffs require <code>complete = 1</code> and <code>overflow = 0</code>. Set
<code>allowBudgetLimitedSmoothing: true</code> in the handoff options to accept an exhausted smoothing
budget. Each consumer's geometry, storage and work limits still apply.</p>
<p>Both mappings check frame compatibility and require planar Cartesian coordinates with one
linear scale across the three axes. Differential assembly requires the <code>native</code> metric, and
voxelization accepts <code>native</code> or <code>none</code>. A local mesh can declare all three units as <code>native</code>
or <code>sample-index</code>. WKT and PROJJSON can supply linear factors for native axes. Declared stored
axis and WKT component units must agree with the frame labels and spatial context. Engineering
CRSs and compound CRSs with a two-dimensional Cartesian horizontal component and a vertical
component can supply a shared scale. Projected base-CRS and conversion units describe the CRS
definition. The adapters refuse geographic storage axes, angular storage units and incompatible
linear scales. An authority-only CRS requires a recognized linear scale for that authority or a
positive linear <code>spatialContext.frame.unit.metersPerUnit</code>.</p>
<p>The packed live position and triangle views also match the layout of
<a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-geometry#gpumeshsigneddistancefield"><code>GPUMeshSignedDistanceField</code></a>.
Check its frame and sign assumptions before using the views. Published luma.gl <code>GPUMeshNormals</code>
takes a flat packed scalar <code>uint32</code> triangle list, and <code>GPUMeshSmoothing</code> takes CSR adjacency.
Those inputs require their own adaptation.</p>
<h3 id="gpurepresentationhandoff"><code>GPURepresentationHandoff</code></h3>
<p>Import <code>GPURepresentationHandoff</code> from <code>@luma-contributors/analysis/analysis-core</code>. Construct
<code>new GPURepresentationHandoff(id, descriptor, views, expectedFrame, scope?)</code> before connecting
producer views to a consumer. Every descriptor field must have one bound view, and every view key
must name a descriptor field. The constructor performs frame and layout validation and exposes a
frozen shallow copy of the view map as <code>handoff.views</code>. The views retain their identity and the
caller owns their buffers. Pass the validated views to the consumer and keep their buffers alive
through graph execution.</p>
<h2 id="reuse-a-compiled-graph">Reuse a compiled graph</h2>
<p>Per-frame inputs include new contents in the same bound views, such as coordinates or a parameter
buffer. Update them before encoding and submitting again. A change to a
compile-time setting such as view length, grid dimensions or the set of optional outputs calls for
a new graph. Use each operator's reference to tell which settings are per-frame.
<a href="/luma-contributors/docs/api/gpu-spatial-analysis/concepts#running-contributors">Reusing a compiled graph</a></p>
<h2 id="glossary">Glossary</h2>
<table>
<thead>
<tr>
<th>Term</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td>Row</td>
<td>One record at an ordinal in a specified table or vector. <a href="/luma-contributors/docs/api/gpu-spatial-analysis/movement-semantics#row-domains-and-gathers">Row domains</a></td>
</tr>
<tr>
<td>Feature</td>
<td>One logical geometry-bearing observation, which may have multiple parts. <a href="/luma-contributors/docs/api/gpu-spatial-analysis/concepts#shared-ports-status-and-planning">Geometry ports</a></td>
</tr>
<tr>
<td>Position</td>
<td>Coordinate tuple locating an observation in a specified frame. <a href="/luma-contributors/docs/api/gpu-spatial-analysis/spatial-frames#frame-model">Spatial frames</a></td>
</tr>
<tr>
<td>Vertex</td>
<td>Position used by a geometric primitive, such as a line or ring. <a href="/luma-contributors/docs/api/gpu-spatial-analysis/concepts#shared-ports-status-and-planning">Geometry ports</a></td>
</tr>
<tr>
<td>Node</td>
<td>Member of a specified graph, such as a network junction or a command in a command graph. <a href="/luma-contributors/docs/api/gpu-network/concepts">Network concepts</a> · <a href="/luma-contributors/docs/api/gpu-spatial-analysis/concepts#running-contributors">Command graphs</a></td>
</tr>
<tr>
<td>Edge</td>
<td>Connection between two nodes in a specified graph. <a href="/luma-contributors/docs/api/gpu-network/concepts#conventions">Network conventions</a></td>
</tr>
<tr>
<td>Segment</td>
<td>Bounded portion of a line or track. <a href="/luma-contributors/docs/api/gpu-spatial-analysis/movement-semantics#gputrajectorysegments">Trajectory segments</a></td>
</tr>
<tr>
<td>Track</td>
<td>Ordered sequence of fixes for one moving object. <a href="/luma-contributors/docs/api/gpu-spatial-analysis/movement-semantics">Movement semantics</a></td>
</tr>
<tr>
<td>Ring</td>
<td>One closed polygon boundary, either a shell or a hole. <a href="/luma-contributors/docs/api/gpu-spatial-analysis/concepts#shared-ports-status-and-planning">Polygon ports</a></td>
</tr>
<tr>
<td>Cell</td>
<td>One addressable unit of a tessellation. <a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-cells">Cell operators</a></td>
</tr>
<tr>
<td>Tile</td>
<td>Rectangular block used to partition a grid or image. <a href="/luma-contributors/docs/api/gpu-raster/isolines-tiles">Raster tiles</a></td>
</tr>
<tr>
<td>Band</td>
<td>One sampled value plane of a raster. <a href="/luma-contributors/docs/api/gpu-raster">Raster bands</a></td>
</tr>
<tr>
<td>Grid</td>
<td>Addressing and placement of samples. <a href="/luma-contributors/docs/api/gpu-raster#check-alignment-before-extracting-bands">Raster alignment</a></td>
</tr>
<tr>
<td>Zone</td>
<td>Spatial support over which observations are aggregated. <a href="/luma-contributors/docs/api/gpu-raster/operations-analysis#gpurasterzonalstatistics">Zonal statistics</a></td>
</tr>
<tr>
<td>Region</td>
<td>Spatially defined group. <a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpuregionstatistics">Region statistics</a></td>
</tr>
<tr>
<td>Group</td>
<td>Set of observations sharing an aggregation key. <a href="/luma-contributors/docs/api/gpu-dataframe-analysis#gpugroupstatistics">Group statistics</a></td>
</tr>
<tr>
<td>Class</td>
<td>Category assigned under a stated classification. <a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-dynamics#gpuclassassignment">Class assignment</a></td>
</tr>
<tr>
<td>Label</td>
<td>Value indicating group membership. <a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-statistics#gpudbscan">Clustering labels</a></td>
</tr>
<tr>
<td>Key</td>
<td>Value used for lookup or grouping in a key space. <a href="/luma-contributors/docs/api/gpu-dataframe-analysis">Dataframe analysis</a></td>
</tr>
<tr>
<td>ID</td>
<td>Identifier in a stated identity space. <a href="/luma-contributors/docs/api/gpu-spatial-analysis/movement-semantics#row-domains-and-gathers">Row domains and IDs</a></td>
</tr>
<tr>
<td>Index</td>
<td>Ordinal into a specified collection. <a href="/luma-contributors/docs/api/gpu-spatial-analysis/concepts#shared-ports-status-and-planning">Compact pairs</a></td>
</tr>
<tr>
<td>Offset</td>
<td>Boundary or displacement measured in a specified target and unit. <a href="/luma-contributors/docs/api/gpu-spatial-analysis/concepts#shared-ports-status-and-planning">Geometry offsets</a></td>
</tr>
<tr>
<td>Count</td>
<td>Number of members of the named population. <a href="/luma-contributors/docs/api/gpu-spatial-analysis/concepts#shared-ports-status-and-planning">Compact output and status</a></td>
</tr>
<tr>
<td>Capacity</td>
<td>Maximum number of slots available for the specified output or working set. <a href="/luma-contributors/docs/api/gpu-spatial-analysis/concepts#shared-ports-status-and-planning">Compact output and status</a></td>
</tr>
<tr>
<td>Weight</td>
<td>Scalar contribution under a stated model, such as network traversal cost or statistical influence. <a href="/luma-contributors/docs/api/gpu-network/concepts#routing-costs-versus-statistical-influence">Costs and influence</a></td>
</tr>
<tr>
<td>Neighbor</td>
<td>Target satisfying a specified relationship to a query. <a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-weights">Spatial weights operators</a></td>
</tr>
<tr>
<td>Pair</td>
<td>Association of two entities. <a href="/luma-contributors/docs/api/gpu-spatial-analysis/concepts#shared-ports-status-and-planning">Compact pairs</a></td>
</tr>
<tr>
<td>Candidate</td>
<td>Entity selected for possible acceptance in later refinement. <a href="/luma-contributors/docs/api/gpu-spatial-analysis/operators-joins">Spatial joins</a></td>
</tr>
<tr>
<td>Mask</td>
<td>Selection predicate for an input population. <a href="/luma-contributors/docs/api/gpu-spatial-analysis/concepts#conventions">Spatial conventions</a></td>
</tr>
<tr>
<td>Validity</td>
<td>Whether a value is usable in its own row domain. <a href="/luma-contributors/docs/api/gpu-raster#wiring-uint32-planes-and-compact-status">Raster bands and status</a></td>
</tr>
<tr>
<td>Contributor</td>
<td>Class declaring GPU command nodes against bound views. <a href="/luma-contributors/docs/api/gpu-spatial-analysis/concepts#running-contributors">Running contributors</a></td>
</tr>
<tr>
<td>Operator</td>
<td>Discoverable analysis entry identified by its package entry point and export name. <a href="/luma-contributors/docs/api/analysis-catalog">Catalog identity</a></td>
</tr>
<tr>
<td>Operation</td>
<td>Named-value execution form when used as a class suffix. <a href="/luma-contributors/docs/api/operation-forms-and-cpu-twins">Operation forms</a></td>
</tr>
<tr>
<td>Kernel</td>
<td>Device computation used to implement a stage. <a href="/luma-contributors/docs/api/computation-record">Computation records</a></td>
</tr>
<tr>
<td>Recipe</td>
<td>A function that declares a named analysis workflow on a command graph. <a href="/luma-contributors/docs/api/gpu-spatial-analysis/recipes">Recipes</a></td>
</tr>
<tr>
<td>Form</td>
<td>Way to invoke an analytical contract. <a href="#choose-how-to-run-it">Choose how to run it</a></td>
</tr>
<tr>
<td>Twin</td>
<td>CPU counterpart of a GPU analysis in the execution guides. <a href="/luma-contributors/docs/api/operation-forms-and-cpu-twins">CPU twins</a></td>
</tr>
<tr>
<td>Lens</td>
<td>View for inspecting one aspect of a recorded computation. <a href="/luma-contributors/docs/api/computation-views">Computation views</a></td>
</tr>
<tr>
<td>Family</td>
<td>Group of related analyses within the stated package, catalog or algorithm grouping. <a href="/luma-contributors/docs/api/analysis-catalog">Catalog families</a></td>
</tr>
<tr>
<td>Capability</td>
<td>Catalog grouping that can also record an analytical opportunity. <a href="/luma-contributors/docs/api/gpu-spatial-analysis/concepts#ontology-and-capability-catalogue">Capability catalog</a></td>
</tr>
</tbody>
</table>`};export{e as default};