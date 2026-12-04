# Overture transportation extracts

Prepare a directed road graph from two loaders.gl GeoParquet Arrow tables in Overture
transportation schema v1.18.0. Both preparation functions run on the host and return caller-owned
arrays. Use a single static travel profile for each call.

## `prepareOvertureTransportationExtract`

Pass the `segment` and `connector` partitions from the same extract. Connectors carry `id`,
`version` and `geometry`. Segments also carry `subtype`, `connectors`, `access_restrictions`,
`speed_limits` and `prohibited_transitions`. If the loader materializes `theme` or `type`, every
supplied value must match its partition. Keep the three rule columns and their routing-related
children, including `when` and its condition fields. Arrow null values and explicit Arrow Null
types represent known absence. Column projection that drops a required child causes refusal.

Use native XY GeoArrow or serialized geometry supported by vecports. Supply WGS84 longitude and
latitude in that order, using a Point per connector and a LineString per road. Each supplied
GeoArrow field and GeoParquet footer CRS declaration is checked independently for CRS84 or EPSG:4326,
including a root authority in WKT or PROJJSON. Omitted CRS in a GeoParquet geometry column defaults
to CRS84. Explicit null CRS is refused. Include all referenced connector rows, including ones
outside a spatial filter. The graph retains every supplied connector, including isolated connectors,
and emits edges for `road` segments.

```ts
import type {Table} from 'apache-arrow';
import {
  OVERTURE_TRANSPORTATION_SCHEMA_VERSION,
  prepareOvertureTransportationExtract,
  prepareOvertureTransportationRouting
} from '@luma-contributors/analysis/gpu-network';

declare const segmentTable: Table;
declare const connectorTable: Table;

const extract = prepareOvertureTransportationExtract({
  schemaVersion: OVERTURE_TRANSPORTATION_SCHEMA_VERSION,
  segments: segmentTable,
  connectors: connectorTable,
  travelModes: ['motor_vehicle', 'vehicle'],
  defaultAccess: 'allowed',
  defaultSpeedMetersPerSecond: 10
});
const routing = prepareOvertureTransportationRouting(extract);
```

### Travel profile and weights

Supply every v1.18.0 `travelModes` label applicable to the traveler, including ancestor modes.
The array accepts 1–11 distinct labels. Choose the road classes and fallback `defaultAccess`
(`'allowed'` or `'denied'`) and `defaultSpeedMetersPerSecond` (positive and finite) for the
application. For each heading, the last matching static access rule determines each subspan.
A denied subspan closes the connector-to-connector traversal in that heading. A designated rule
allows access. The last matching static speed rule gives the maximum speed for each subspan. A
minimum-only rule raises the fallback to the minimum when needed. Schema speed values are integers
from 1 to 350 in miles or kilometres per hour. The adapter converts to metres per second, integrates
length over speed in binary64 and packs durations as positive finite float32 seconds.

### Junctions, positions and provenance

Published connector IDs define junctions. Co-located connectors with distinct IDs remain separate.
Published `at` values order and split the segment. Where `at` is absent, the connector must match
an unambiguous vertex distance at source precision. References require distinct linear positions
with both endpoints at 0 and 1. On roads shorter than one metre, a reference less than `1e-8`
from an endpoint is normalized when its source coordinate matches the endpoint. The adapter sums
WGS84 ellipsoid distances along the source geometry and allocates that length by normalized
arclength. Length and reference matching use source ordinates, including for WKB.

Vecports packs positions as float32 longitude and latitude offsets from `localOrigin`, which
defaults to `[0, 0]`. Retain `nodePositionFrame` and `precision`. Use `maximumAbsoluteError` to
enforce an absolute coordinate error bound in degrees. Display rounding sets `status.approximation`.

CSR rows follow lexical connector ID order. `connectorSourceFeatureRows` maps back to the source
connector table. Each row sorts edges by destination and stable ID. The ID is a JSON tuple of the
segment ID, lower and upper connector IDs by linear reference, and heading. Each CSR slot retains
segment version, input row, connector IDs and linear range. Parallel edges have distinct identities.

### Restrictions, diagnostics and capacity

Unconditional and statically scoped prohibitions resolve in schema sequence order. The rule's
source heading applies on approach, `final_heading` on departure, and the geometric scope must
cover the approaching side of the handoff. A via segment contributes every connector piece
traversed from entry to exit. A turn already blocked by static access adds no sequence.

Diagnostics report unsupported time, purpose, recognized status, vehicle and other unknown
conditions, variable speeds, missing road targets and disconnected sequences. Baseline static
evaluation omits these rules. Every diagnostic increments `status.unresolvedCount` and clears
`status.complete`. Assess extract clipping, jurisdiction defaults and routes under unresolved
conditions in the application. Raw OSM ingestion and dynamic rule evaluation remain open.

The adapter caps each input table at 1,000,000 features and the result at 2,000,000 directed edges.
Each road accepts 2–4,096 connectors, up to 256 entries per rule column and up to 64 connector
and segment pairs per prohibition. The stored forbidden sequences share a 1,000,000-edge-index
budget. Device binding sizes and the consumer's own limits apply when uploading or executing.

Upload `topology.offsets`, `topology.neighbors` and `topology.weights` to caller-owned views for
plain `GPUNetworkTopology` consumers. The plain graph already encodes static access and direction
through edge presence. Carry the extract status and use the expanded state graph to enforce turns.

## `prepareOvertureTransportationRouting`

Pass the extract returned above. The helper calls `prepareGPUNetworkRestrictionStates` with the
directed CSR edges and forbidden edge sequences. The state graph supports 1–256 expanded states
and at most 4,096 transitions, so the input may contain up to 256 physical nodes and 4,096
directed edges. Before expansion, the helper allows at most `256 - nodeCount`
distinct proper prefixes, including unreachable prefixes. Each forbidden sequence must contain
at least two edges and may contain at most one edge beyond that prefix budget.

Upload `stateVertices` (`uint32`, `stateCount` rows), `transitions` (`uint32x2`, `transitionCount`
rows) and `costs` (`float32x2`, `transitionCount` rows) for
[`GPUNetworkTimeRouting`](./operators.md#gpunetworktimerouting). Each affine cost is a duration
in seconds with zero slope. Supply `Uint32Array.of(initialStates[sourceNode], destinationNode)`
as the scalar `uint32` endpoints view and departure seconds as a one-row `float32` view. Use
`originalEdges` to map predecessor transitions to `extract.edges`. The routing helper returns
`status` and `diagnostics` by identity from the extract.

The reference fixtures use original schema-shaped rows. See Overture's specifications for
[segments](https://docs.overturemaps.org/schema/v1.18.0/reference/transportation/segment/),
[connectors](https://docs.overturemaps.org/schema/v1.18.0/reference/transportation/connector/),
[rule precedence](https://docs.overturemaps.org/guides/transportation/scoping-and-travel-modes/),
[geodetic linear references](https://docs.overturemaps.org/guides/transportation/linear-referencing/)
and [via turn references](https://docs.overturemaps.org/schema/v1.18.0/reference/transportation/types/sequence_entry/).

### Audit the directed extract

Upload `extract.auditInput.network.edges` as packed `uint32` endpoints and `float32`
lengths in metres. Pass those views and `extract.auditInput.network.nodeCount` as
`GPUNetworkAuditProps.network` and upload `auditInput.edgeDirections` as its
`edgeDirections` input and `auditInput.edgeGroups` as its `edgeGroups` input (equal keys mean
identical segment geometry, rule attributes and linear interval, so distinct parallel pieces are
reported as parallel rather than unresolved). One audit row represents a physical routable piece.
A two-way piece has one audit row with direction mask 3. Use the host
`csrEdgeRows` pairs to trace issue rows back to their directed CSR slots. An absent
direction is `0xffffffff`. Check the extract's completeness before using the
audit as a certificate.
