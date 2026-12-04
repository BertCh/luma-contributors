var e={slug:`api/gpu-network/overture-transportation-extract`,title:`Overture transportation extracts`,html:`<h1 id="overture-transportation-extracts">Overture transportation extracts</h1>
<p>Prepare a directed road graph from two loaders.gl GeoParquet Arrow tables in Overture
transportation schema v1.18.0. Both preparation functions run on the host and return caller-owned
arrays. Use a single static travel profile for each call.</p>
<h2 id="prepareoverturetransportationextract"><code>prepareOvertureTransportationExtract</code></h2>
<p>Pass the <code>segment</code> and <code>connector</code> partitions from the same extract. Connectors carry <code>id</code>,
<code>version</code> and <code>geometry</code>. Segments also carry <code>subtype</code>, <code>connectors</code>, <code>access_restrictions</code>,
<code>speed_limits</code> and <code>prohibited_transitions</code>. If the loader materializes <code>theme</code> or <code>type</code>, every
supplied value must match its partition. Keep the three rule columns and their routing-related
children, including <code>when</code> and its condition fields. Arrow null values and explicit Arrow Null
types represent known absence. Column projection that drops a required child causes refusal.</p>
<p>Use native XY GeoArrow or serialized geometry supported by vecports. Supply WGS84 longitude and
latitude in that order, using a Point per connector and a LineString per road. Each supplied
GeoArrow field and GeoParquet footer CRS declaration is checked independently for CRS84 or EPSG:4326,
including a root authority in WKT or PROJJSON. Omitted CRS in a GeoParquet geometry column defaults
to CRS84. Explicit null CRS is refused. Include all referenced connector rows, including ones
outside a spatial filter. The graph retains every supplied connector, including isolated connectors,
and emits edges for <code>road</code> segments.</p>
<pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e" tabindex="0"><code><span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> type</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {Table} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> 'apache-arrow'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8"> {</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  OVERTURE_TRANSPORTATION_SCHEMA_VERSION,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  prepareOvertureTransportationExtract,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  prepareOvertureTransportationRouting</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">} </span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">from</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF"> '@luma-contributors/analysis/gpu-network'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> segmentTable</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Table</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">declare</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> connectorTable</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">:</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> Table</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> extract</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> prepareOvertureTransportationExtract</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">({</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  schemaVersion: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">OVERTURE_TRANSPORTATION_SCHEMA_VERSION</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  segments: segmentTable,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  connectors: connectorTable,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  travelModes: [</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'motor_vehicle'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'vehicle'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">],</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  defaultAccess: </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF">'allowed'</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">  defaultSpeedMetersPerSecond: </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF">10</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">});</span></span>
<span class="line"><span style="--shiki-light:#D73A49;--shiki-dark:#F97583">const</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF"> routing</span><span style="--shiki-light:#D73A49;--shiki-dark:#F97583"> =</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0"> prepareOvertureTransportationRouting</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8">(extract);</span></span></code></pre>
<h3 id="travel-profile-and-weights">Travel profile and weights</h3>
<p>Supply every v1.18.0 <code>travelModes</code> label applicable to the traveler, including ancestor modes.
The array accepts 1–11 distinct labels. Choose the road classes and fallback <code>defaultAccess</code>
(<code>'allowed'</code> or <code>'denied'</code>) and <code>defaultSpeedMetersPerSecond</code> (positive and finite) for the
application. For each heading, the last matching static access rule determines each subspan.
A denied subspan closes the connector-to-connector traversal in that heading. A designated rule
allows access. The last matching static speed rule gives the maximum speed for each subspan. A
minimum-only rule raises the fallback to the minimum when needed. Schema speed values are integers
from 1 to 350 in miles or kilometres per hour. The adapter converts to metres per second, integrates
length over speed in binary64 and packs durations as positive finite float32 seconds.</p>
<h3 id="junctions-positions-and-provenance">Junctions, positions and provenance</h3>
<p>Published connector IDs define junctions. Co-located connectors with distinct IDs remain separate.
Published <code>at</code> values order and split the segment. Where <code>at</code> is absent, the connector must match
an unambiguous vertex distance at source precision. References require distinct linear positions
with both endpoints at 0 and 1. On roads shorter than one metre, a reference less than <code>1e-8</code>
from an endpoint is normalized when its source coordinate matches the endpoint. The adapter sums
WGS84 ellipsoid distances along the source geometry and allocates that length by normalized
arclength. Length and reference matching use source ordinates, including for WKB.</p>
<p>Vecports packs positions as float32 longitude and latitude offsets from <code>localOrigin</code>, which
defaults to <code>[0, 0]</code>. Retain <code>nodePositionFrame</code> and <code>precision</code>. Use <code>maximumAbsoluteError</code> to
enforce an absolute coordinate error bound in degrees. Display rounding sets <code>status.approximation</code>.</p>
<p>CSR rows follow lexical connector ID order. <code>connectorSourceFeatureRows</code> maps back to the source
connector table. Each row sorts edges by destination and stable ID. The ID is a JSON tuple of the
segment ID, lower and upper connector IDs by linear reference, and heading. Each CSR slot retains
segment version, input row, connector IDs and linear range. Parallel edges have distinct identities.</p>
<h3 id="restrictions-diagnostics-and-capacity">Restrictions, diagnostics and capacity</h3>
<p>Unconditional and statically scoped prohibitions resolve in schema sequence order. The rule's
source heading applies on approach, <code>final_heading</code> on departure, and the geometric scope must
cover the approaching side of the handoff. A via segment contributes every connector piece
traversed from entry to exit. A turn already blocked by static access adds no sequence.</p>
<p>Diagnostics report unsupported time, purpose, recognized status, vehicle and other unknown
conditions, variable speeds, missing road targets and disconnected sequences. Baseline static
evaluation omits these rules. Every diagnostic increments <code>status.unresolvedCount</code> and clears
<code>status.complete</code>. Assess extract clipping, jurisdiction defaults and routes under unresolved
conditions in the application. Raw OSM ingestion and dynamic rule evaluation remain open.</p>
<p>The adapter caps each input table at 1,000,000 features and the result at 2,000,000 directed edges.
Each road accepts 2–4,096 connectors, up to 256 entries per rule column and up to 64 connector
and segment pairs per prohibition. The stored forbidden sequences share a 1,000,000-edge-index
budget. Device binding sizes and the consumer's own limits apply when uploading or executing.</p>
<p>Upload <code>topology.offsets</code>, <code>topology.neighbors</code> and <code>topology.weights</code> to caller-owned views for
plain <code>GPUNetworkTopology</code> consumers. The plain graph already encodes static access and direction
through edge presence. Carry the extract status and use the expanded state graph to enforce turns.</p>
<h2 id="prepareoverturetransportationrouting"><code>prepareOvertureTransportationRouting</code></h2>
<p>Pass the extract returned above. The helper calls <code>prepareGPUNetworkRestrictionStates</code> with the
directed CSR edges and forbidden edge sequences. The state graph supports 1–256 expanded states
and at most 4,096 transitions, so the input may contain up to 256 physical nodes and 4,096
directed edges. Before expansion, the helper allows at most <code>256 - nodeCount</code>
distinct proper prefixes, including unreachable prefixes. Each forbidden sequence must contain
at least two edges and may contain at most one edge beyond that prefix budget.</p>
<p>Upload <code>stateVertices</code> (<code>uint32</code>, <code>stateCount</code> rows), <code>transitions</code> (<code>uint32x2</code>, <code>transitionCount</code>
rows) and <code>costs</code> (<code>float32x2</code>, <code>transitionCount</code> rows) for
<a href="/luma-contributors/docs/api/gpu-network/operators#gpunetworktimerouting"><code>GPUNetworkTimeRouting</code></a>. Each affine cost is a duration
in seconds with zero slope. Supply <code>Uint32Array.of(initialStates[sourceNode], destinationNode)</code>
as the scalar <code>uint32</code> endpoints view and departure seconds as a one-row <code>float32</code> view. Use
<code>originalEdges</code> to map predecessor transitions to <code>extract.edges</code>. The routing helper returns
<code>status</code> and <code>diagnostics</code> by identity from the extract.</p>
<p>The reference fixtures use original schema-shaped rows. See Overture's specifications for
<a href="https://docs.overturemaps.org/schema/v1.18.0/reference/transportation/segment/">segments</a>,
<a href="https://docs.overturemaps.org/schema/v1.18.0/reference/transportation/connector/">connectors</a>,
<a href="https://docs.overturemaps.org/guides/transportation/scoping-and-travel-modes/">rule precedence</a>,
<a href="https://docs.overturemaps.org/guides/transportation/linear-referencing/">geodetic linear references</a>
and <a href="https://docs.overturemaps.org/schema/v1.18.0/reference/transportation/types/sequence_entry/">via turn references</a>.</p>
<h3 id="audit-the-directed-extract">Audit the directed extract</h3>
<p>Upload <code>extract.auditInput.network.edges</code> as packed <code>uint32</code> endpoints and <code>float32</code>
lengths in metres. Pass those views and <code>extract.auditInput.network.nodeCount</code> as
<code>GPUNetworkAuditProps.network</code> and upload <code>auditInput.edgeDirections</code> as its
<code>edgeDirections</code> input and <code>auditInput.edgeGroups</code> as its <code>edgeGroups</code> input (equal keys mean
identical segment geometry, rule attributes and linear interval, so distinct parallel pieces are
reported as parallel rather than unresolved). One audit row represents a physical routable piece.
A two-way piece has one audit row with direction mask 3. Use the host
<code>csrEdgeRows</code> pairs to trace issue rows back to their directed CSR slots. An absent
direction is <code>0xffffffff</code>. Check the extract's completeness before using the
audit as a certificate.</p>`};export{e as default};