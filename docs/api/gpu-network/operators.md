---
title: "GPU Network operators"
description: "Every GPU Network contributor: inputs, outputs, parameters and how it computes."
---


# GPU Network operators

For the [phase-by-phase traversal limits and usable results](./concepts.md#traversal-phases-limits-and-usable-results),
distinguish dispatch rounds from a hop radius. Cost search uses 1–1,024 rounds; `activeIterations`
clamps only that phase in reachability. Optional parent ties use an independent 1–1,024 rounds.
Service areas additionally use 1–1,024 label rounds, clamped independently by `activeIterations`.
Completion aggregates every requested phase: a stopped cost search can leave infinity or finite
overestimates, and stopped ties can leave unresolved parents.

The GPU fragments below accept typed application inputs: import each backing buffer once into the
shown graph, keep caller-owned output buffers alive, then compile, encode and submit in the application.
The [family quick start](./README.md) supplies that device and submission lifecycle.

See [Network status and count checks](./status-oracles.md) for the independent fixtures that
distinguish completion, truncation, invalid input and unwritten diagnostic buffers.

### `GPUNetworkTraversalAdapter`

Adapt a caller-owned directed graph to the packed CSR topology used by
`GPUNetworkReachability` and `GPUNetworkNeighborhood`. Add one adapter to the command graph before
adding its consumers. Pass the adapter itself as their `topology`.

In `kind: 'csr'` mode, the adapter borrows offsets, destinations, any node positions and any
supplied float32 weights. A weighted CSR adds zero command nodes. For unit costs, omit
`topology.weights` and provide an `output.weights` view with one float32 row per destination slot.
The fill writes one to every slot, including padding. Offsets, destinations and unit weights may
share one imported buffer in disjoint logical ranges. The caller guarantees offsets start at
zero, are monotonic and end within the destination slot capacity. The adapter refuses
`topology.status`. Pass a status-bearing producer result through a handoff that preserves its
status, such as the consumer's noded-topology port for a noded result.

In `kind: 'dense'` mode, supply a packed row-major square adjacency view. A nonzero uint32
cell supplies a unit edge. A finite nonnegative float32 cell supplies its own cost, including
either signed zero. Negative or nonfinite float32 cells denote absence. At `[source, destination]`
the output slot is `source * nodeCount + destination`, including diagonal self-loops. Each absent
slot publishes destination `0xffffffff` and cost `+Infinity`. Edge masks and edge IDs use this
slot convention. Reachability's `relaxationCount` includes scanned absent slots and
`reachedEdgeCount` counts only destinations in node range.

The dense route rewrites `nodeCount + 1` offsets and `nodeCount²` destinations and costs on every
submission. It takes one pass, four packed storage views and no scratch. Its storage and work grow
quadratically. The terminal offset sets a 65,535-node ceiling, and aligned storage binding and
buffer limits usually impose a smaller one. On a 128 MiB storage binding, the largest zero-prefix
square column has 5,792 nodes. Keep adjacency in a separate buffer from all three outputs, with
disjoint aligned ranges for the output bindings.

```ts
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  GPUNetworkNeighborhood,
  GPUNetworkReachability,
  GPUNetworkTraversalAdapter,
  type GPUNetworkTraversalAdapterOutput
} from '@luma-contributors/analysis/gpu-network';

declare const graph: GPUCommandGraph;
declare const nodeCount: number;
declare const adjacency: GraphDataView<'float32'>;
declare const output: GPUNetworkTraversalAdapterOutput;
declare const startNodes: GraphDataView<'uint32'>;
declare const hops: GraphDataView<'uint32'>;
declare const costs: GraphDataView<'float32'>;
declare const hopDistances: GraphDataView<'uint32'>;

const topology = new GPUNetworkTraversalAdapter({kind: 'dense', nodeCount, adjacency, output});
graph.add(topology);
graph.add(new GPUNetworkReachability({topology, startNodes, output: {costs}}));
graph.add(new GPUNetworkNeighborhood({topology, startNodes, hops, output: {hopDistances}}));
```

{/* lens:GPUNetworkTraversalAdapter */}

### `GPURiverReaches`

Build downstream weighted CSR from the live reach table of `GPUTerrainStreamNetwork` or
`addDrainageNetworkRecipe`. On the same command graph, pass the terrain output or the recipe's
`outputs.network` as `reaches`. [Terrain processing](../gpu-terrain/terrain-processing.md)
and [drainage network analysis](../gpu-spatial-analysis/expansion-recipes.md#drainage-network-analysis).

Distinct valid endpoint cells become compact nodes in ascending cell ID order.
Intermediate polyline cells stay in the terrain geometry. Each directed edge keeps the
stored length in the producer's affine or ground-distance units. `output.reachIds` maps
each edge to its zero-based row in the input reach table. Parallel reaches within a CSR row
retain their input order.

#### `GPURiverReaches` parameters

| Prop | Type | Description |
|---|---|---|
| `id` | `string` (optional) | Contributor identifier, default `river-reaches`. |
| `cellCount` | `number` | Raster width times height, including cells outside the stream mask. |
| `reaches` | `GPURiverReachesInput` | Endpoint and length views, live reach count, unresolved cell count, overflow and optional completeness. |
| `attributes` | `GPURiverReachesAttributes` (optional) | GPU columns for stream order, slope or contributing area, with their indexing mode. |
| `output` | `GPURiverReachesOutput` | Caller-owned CSR, cell IDs, reach IDs, matching attribute views and one-row status views. |

The first `reaches.reachCount` rows participate, clamped to `reaches.sourceCells.length`.
The target and length views may have extra rows. Rows with out-of-grid endpoints or a negative
or nonfinite stored float32 length are rejected. Both signed zero lengths are valid. Each
output view uses a distinct buffer, separate from inputs. Allocate `nodeCapacity + 1`
offsets, `nodeCapacity` cell IDs and `edgeCapacity` rows for each of neighbors, weights,
reach IDs and any requested attribute columns. Port bindings, capacities, cell count and
attribute indexing modes are fixed when constructing the contributor. View contents can
change on each submission.

For each attribute, supply `{values, indexBy}` and its matching output view. Use `'reach'`
for a reach-capacity column or `'source-cell'` or `'target-cell'` for a full-grid column.
The recipe's `outputs.streamOrder` can supply an endpoint-indexed column. Stream order
uses uint32. Slope and contributing area use float32. The copies preserve the caller's
units and missing-value encodings.

The adapter keeps the lowest cell IDs if node capacity is short, removes reaches incident
to omitted cells, then keeps the edge prefix that fits in CSR order. A retained node can
be isolated by either capacity limit. Padding rows have empty ranges. Read cell IDs
through `nodes.status.count` and all edge columns through `status.count`, which equals
the terminal CSR offset.

- `nodes.status.requiredCount` counts distinct valid endpoints before node clipping, and
  `nodes.status.overflow` indicates dropped endpoints.
- `status.requiredCount` counts reaches with both endpoints retained before edge clipping.
  `status.overflow` indicates clipping at that step. Earlier input loss can make either
  required count a lower bound.
- `status.candidateOverflow` combines producer overflow, an input count beyond reach
  capacity and node clipping. `status.unresolvedCount` forwards upstream stream **cells**.
  `status.invalidCount` counts malformed live reach **rows**.
- `status.complete` certifies the supplied reach graph and its reported loss. When the
  input provides `reaches.status.complete`, the word must equal `1` on that submission.
  Consult the other drainage recipe stage statuses for the validity of computed order or
  accumulation values.

All status views are one-row uint32. The bounds are 1–4,294,967,294 raster cells,
0–1,073,741,824 input reach slots and output edge slots, and 0–4,294,967,293 node slots.
Device buffer and binding limits apply. The largest private bindings take two uint32 words
per input reach or `nodeCapacity + 2` uint32 offsets when building CSR. The declared
command-node allowance is 232, including the published luma.gl sort, scan, reduction and
COO-to-CSR primitives.

For downstream searches, allocate costs per physical CSR row and restrict starting nodes
to the live prefix. Pass through the completeness word and check the search's
`inputIncomplete` before interpreting costs or paths, even if the search converged.
Inspect the adapter status for the cause of any loss. Use a reversed topology to trace
upstream.

```ts
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  GPUNetworkReachability,
  GPURiverReaches,
  type GPURiverReachesProps
} from '@luma-contributors/analysis/gpu-network';

declare const graph: GPUCommandGraph;
declare const river: GPURiverReachesProps;
declare const startNodes: GraphDataView<'uint32'>;
declare const costs: GraphDataView<'float32'>;
declare const inputIncomplete: GraphDataView<'uint32'>;

graph.add(new GPURiverReaches(river));
const {topology, status} = river.output;
graph.add(new GPUNetworkReachability({
  topology: {...topology, status: {complete: status.complete}},
  startNodes,
  output: {costs, status: {inputIncomplete}}
}));
```

The original 7 × 7 D8 fixture uses 3 × 4 cells and profiles `[9,16,24]`, `[18,24]` and
`[24,31,38,39]`. The stored NetworkX reference from these profiles has edge lengths
9, 5 and 11, with downstream distances of 20 and 16 from cells 9 and 18 to the outlet at
39. The fixture's TypeScript oracle derives profiles directly from the raster directions.
Independent PySheds extraction remains a follow-up.

{/* lens:GPURiverReaches */}

### `GPUNetworkReachability`

Compute travel-time costs, bands and predecessors from one start intersection over a directed road network.

::lens{scenario=gpu-network.network-reachability rung=result caption="Follow travel times across 1,199 intersections; the farthest is about 262.7 seconds from the start."}

Maximum: `output.costs` has at most `getGPUNetworkReachabilityMaximumNodeCount(device)` (16777216 on a default device) rows, `laneCount * nodeCount`, because the frontier queues take 8 bytes per row.
With `output.predecessors`, the tie levels and final costs also share a binding of
`8 * nodeCount` bytes, subject to the same device storage-binding limit.

Single- or multi-source shortest-path costs over a directed CSR road network with isochrone bands,
band counts, predecessors, and a convergence flag. Relaxation is chaotic Bellman-Ford over a compact
GPU frontier queue with a round-stamped visited set: each of the `maximumIterations` rounds is one
indirect dispatch sized by the previous round's pushes, so converged frames dispatch nothing and
nothing is read back. Within a round each workgroup chains up to `localIterations` (default 32)
hops through workgroup memory, so a path of `h` hops needs about
`ceil(h / (0.7 * localIterations)) + 4` rounds (the budget of `recommendReachabilityIterations`,
which `GPUNetworkServiceAreas` and `GPUNetworkIsochrones` share); converged costs
are identical for every setting. A smaller exhausted budget can retain different incumbents. Predecessors are cycle-safe: the smallest strictly cheaper tight
in-neighbor, or across equal-cost (zero-weight) edges the smallest tight in-neighbor one BFS level
closer to a strict entry or a source, found in up to `maximumTieIterations` extra rounds (default 4).
`maximumIterations` counts rounds, one graph node each, not hops. With the default `localIterations`,
a budget of about `h / 22` plus a few rounds suffices; 48 covers the demo networks. The optional
`output.unresolvedCount` (one `uint32` row, requires `output.predecessors`) counts reached nodes that still have no
predecessor because the tie phase stopped at `maximumTieIterations`; 0 means every reached node has its
tie-rule predecessor. Exhausting the tie phase also clears `status.converged` and raises
`status.iterationLimitReached`, even when the distance labels have already settled.
`recommendReachabilityIterations()` suggests a first-guess `maximumIterations` from the network size, and
`adaptReachabilityIterations()` grows or shrinks it from the last frame's `output.status.iterationCount` and
`output.status.converged` readback. `startCount` is a number (compiled in) or a one-row view (per frame).
Prepare whole edge records with the host helper below before upload. `GPUCOOToCSR` requires
row-sorted COO: it does not sort neighbors and weights for you. Sort reversed records independently
for a transpose; swapping columns of a forward-sorted COO is insufficient.
The contributor and both operation forms capture named constructor budgets and port/status maps
once, including inherited getters. Later props mutation cannot raise the validated round limit;
`activeIterations` remains a per-frame buffer control clamped to that limit.
Each round reads its index from its own 256-byte dispatch slot (`[x, y, z, round]`), never from the
WGSL text, so every round of a phase shares one pipeline: one reachability compiles one relax and one
tie-level pipeline at any `maximumIterations`, and so do the label rounds of `GPUNetworkServiceAreas`.

A certified topology such as [`GPUCellWeights.networkTopology`](../gpu-spatial-analysis/operators-weights.md#gpucellweights)
provides a one-row `topology.status.complete` view. Supply a separate one-row uint32
`output.status.inputIncomplete` whenever that view is present. Each submission writes one when the
certificate is zero and zero otherwise. The search and its convergence flag describe the retained
CSR. Check `inputIncomplete` before using costs, bands or predecessors for the whole network.

For the same certified topology, `addNetworkStopTourLegPathRecipe` exposes
`leg-reachability.status.complete`. Both forward and reverse leg extraction require a converged
search and a complete topology.

The optional `output.status.relaxationCount` and `output.status.reachedEdgeCount` (two `uint32` rows each, a 64-bit
count as low and high words) are an inflation probe. `relaxationCount` is every edge scanned by every relax visit,
including the chained hops and all lanes; `reachedEdgeCount` is the out-degree sum of every node with a finite final
cost, the edges a label-setting Dijkstra scans once. `getGPUNetworkReachabilityInflation(relaxationCount, reachedEdgeCount)`
returns their ratio (1 is work-efficient, NaN when nothing was reached). Delta-stepping or near-far is only worth
building when the measured inflation exceeds 3. The counters add one atomic per workgroup per round, so leave them off in production.

```ts
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPUNetworkReachability} from '@luma-contributors/analysis/gpu-network';
import type {GPUNetworkTopology} from '@luma-contributors/analysis/analysis-core';

// Upload the forward CSR returned by prepareNetwork below; keep the buffers until graph teardown.
const offsets = new GPUParameterBuffer(device, {id: 'road-offsets', format: 'uint32', length: 4,
  values: Uint32Array.of(0, 1, 2, 2)});
const neighbors = new GPUParameterBuffer(device, {id: 'road-neighbors', format: 'uint32', length: 2,
  values: Uint32Array.of(1, 2)});
const weights = new GPUParameterBuffer(device, {id: 'road-seconds', format: 'float32', length: 2,
  values: Float32Array.of(2, 3)});
const topology: GPUNetworkTopology = {offsets: offsets.importToGraph(graph),
  neighbors: neighbors.importToGraph(graph), weights: weights.importToGraph(graph)};
const starts = new GPUParameterBuffer(device, {id: 'starts', format: 'uint32', length: 1,
  values: Uint32Array.of(0)});
const costs = new GPUParameterBuffer(device, {id: 'costs', format: 'float32', length: 3});
const converged = new GPUParameterBuffer(device, {id: 'converged', format: 'uint32', length: 1});
graph.add(new GPUNetworkReachability({topology, startNodes: starts.importToGraph(graph),
  maximumIterations: 48, output: {costs: costs.importToGraph(graph),
    status: {converged: converged.importToGraph(graph)}}}));
// After the application compiles and submits, require converged=1 before using [0, 2, 5].
```

#### Prepare directed edges before routing

Keep an explicit vertex list: its order defines dense vertex rows and retains isolated vertices.
Application IDs may be strings or large numbers; map them before creating uint32 arrays. Stable
source sorting moves the entire edge record, including cost and caller edge identity. The reverse
layout is a separately sorted transpose, with its own slot-to-edge-ID map. Use these same layouts
for centrality and for the direction examples below. Costs here are seconds.

```ts
import {computeNetworkReachabilityOnCPU, computeNetworkCostMatrixOnCPU}
  from '@luma-contributors/analysis/gpu-network';

type Road<VertexId, EdgeId> = {source: VertexId; target: VertexId; cost: number; id: EdgeId};
function prepareNetwork<VertexId extends string | number, EdgeId>(
  vertices: readonly VertexId[], edges: readonly Road<VertexId, EdgeId>[]
) {
  if (vertices.length >= 0xffffffff || edges.length >= 0xffffffff) {
    throw new Error('Prepared network must fit uint32 rows and slots');
  }
  const vertexRows = new Map(vertices.map((vertex, row) => [vertex, row]));
  if (vertexRows.size !== vertices.length) throw new Error('Vertex IDs must be unique');
  const records = edges.map((edge, arrivalRow) => {
    const source = vertexRows.get(edge.source);
    const target = vertexRows.get(edge.target);
    if (source === undefined || target === undefined) throw new Error('Edge endpoint is absent from vertices');
    if (!(edge.cost >= 0) || !Number.isFinite(Math.fround(edge.cost))) {
      throw new Error('Road cost must be nonnegative and finite in float32');
    }
    return {source, target, cost: edge.cost, id: edge.id, arrivalRow};
  });
  const layout = (reversed: boolean) => {
    const sorted = records.map(record => reversed
      ? {...record, source: record.target, target: record.source} : {...record});
    sorted.sort((left, right) => left.source - right.source || left.arrivalRow - right.arrivalRow);
    const offsets = new Uint32Array(vertices.length + 1);
    for (const record of sorted) offsets[record.source + 1]++;
    for (let row = 0; row < vertices.length; row++) offsets[row + 1] += offsets[row];
    return {offsets, neighbors: Uint32Array.from(sorted, record => record.target),
      weights: Float32Array.from(sorted, record => record.cost),
      slotToEdgeIds: sorted.map(record => record.id)};
  };
  return {vertexIds: [...vertices], vertexRows, forward: layout(false), reverse: layout(true)};
}

const prepared = prepareNetwork([0, 1, 2], [
  {source: 1, target: 2, cost: 3, id: 'second-road'},
  {source: 0, target: 1, cost: 2, id: 'first-road'}
]);
const shortest = computeNetworkReachabilityOnCPU({topology: prepared.forward, startNodes: Uint32Array.of(0)});
if (shortest.converged[0] === 0) throw new Error('Search is unfinished');
console.log([...prepared.forward.offsets]); // [0, 1, 2, 2]
console.log([...shortest.costs]); // [0, 2, 5]: hand sum 2 + 3 = 5
console.log(prepared.forward.slotToEdgeIds); // ['first-road', 'second-road']
console.log(prepared.reverse.slotToEdgeIds); // ['first-road', 'second-road'] for this fixture only
const od = computeNetworkCostMatrixOnCPU({topology: prepared.forward,
  startNodes: Uint32Array.of(0, 2), targetNodes: Uint32Array.of(1, 2)}, {rowCount: 2});
if (od.converged[0] === 0) throw new Error('OD search is unfinished');
console.log([...od.costs]); // [2, 5, Infinity, 0]: origins [0,2] × targets [1,2]
```

Appending isolated vertex `3` gives forward offsets `[0,1,2,2,2]`, retaining its empty row.
Do not cast external IDs directly to uint32: for example `4294967296` would wrap to `0`.
When using `GPUCOOToCSR` instead of this host CSR, upload sorted source, target, cost and ID columns
from the same permutation; independently sort reversed records before the transpose conversion.

#### How it computes

{/* lens:GPUNetworkReachability */}

::lens{scenario=gpu-network.network-reachability rung=datum bind=page datum=78 caption="Inspect the start neighbour: its final travel time is about 5.1 seconds."}

::lens{scenario=gpu-network.network-reachability rung=formula}

::lens{scenario=gpu-network.network-reachability rung=iterations caption="Watch key frames through round 37; the hatched replay uses a smaller round limit."}

::lens{scenario=gpu-network.network-reachability rung=kernel}

::lens{scenario=gpu-network.network-reachability rung=graph}

#### Space–time network wavefront

Set `view="network-wavefront-space-time-view"` on a full-size `iterations` lens,
or pass the same ID as `viewId` to `mountLadderLens`. For a caller-owned registry,
use `registry.registerPack(createViewPack())` from the network computation pack.
The pack entry point `@luma-contributors/lenses/gpu-network/computation-pack/index`
also exports `NETWORK_WAVEFRONT_SPACE_TIME_VIEW`,
`buildNetworkWavefrontSpaceTimeModel` and `NetworkWavefrontSpaceTimeModel`.

The network plane uses captured native XY positions. A solid mark's height shows
the first observed round with a finite value at that node. An open circle on the
plane marks a node with no finite readback. Height uses elapsed round numbers,
and dashed segments show gaps between observations. Separate replay panels hatch
finite replay values. A replay at a missing round leaves that gap intact.

The view requires one context graph readback with a full zero-based node layout
and valid CSR offsets and targets from the same observation frame or static
captures. Coordinates must be finite and have magnitude at most 2^52 native
units. The layout must match any declared node count. Supply at least two distinct,
nonnegative safe-integer round numbers from one series of full zero-based scalar
float32 node readbacks. Use `valuesCapture` to identify the series when several
are present. A tap after zero-based loop iteration `i` records completed round
`i + 1`. An explicit `<name>-round-<round>` capture ID can identify a round tap
when producer loop metadata is absent. Finalization and loop-gate captures are
excluded, and the declared iteration axis size bounds round numbers when present.
Encoded graphs require structured loop nodes. Matching replay captures are optional.

The full-size view draws up to 512 edges, 256 reached nodes, 96 nodes without a
finite readback, 40 observation ticks, 40 missing-range marks and three replay
panels. A datum pin in the `node` key space or a single resolved node selection
can retain one additional node mark. Projection and replay picks use absolute
node keys. The model retains the complete geometry, node arrival values,
observed round numbers, inclusive missing ranges and matching replay captures.
It uses captures already on the host. Replace the loaded record object when
updating its captures so the view rechecks the evidence.

The existing frame view and generic fallbacks have default priority, including
for thumbnails. The checked-in Chicago reachability archive has only an end
readback and uses the existing iterations fallback. To show this projection in
an example, use an archive with numbered round taps.

### `GPUNetworkCentrality`

Measure outward closeness of sampled pivot intersections from weighted road searches over the network and its transpose.

::lens{scenario=gpu-network.network-centrality rung=result caption="Compare 8 sampled pivots; each reaches 1,199 intersections, and the highlight has the highest closeness."}

Radius-bounded betweenness and closeness centrality of a directed weighted CSR network, exact from every
node as a pivot or estimated from a sample. Distance-only requests need forward CSR alone
(`topology`) and `pivotNodes`. Node or edge betweenness additionally requires its exact transpose
(`reverseTopology`, the same edges reversed with bitwise-identical weights, for example from
prepared sorted records); an undirected network listing both directions with equal weights may
pass one topology twice. Outputs (at least one): `betweenness` (per node), `closeness`,
`harmonicCloseness` and `reachedCounts` (per pivot), and `status.converged`.

Optional one-row `uint32` `output.status.iterationLimitReached` records any reachability,
path-count or dependency phase that exhausted its round budget. It can be requested without
`converged` or `zeroWeightCycle`. A detected zero-weight cycle alone clears `converged` and sets
`zeroWeightCycle`, while leaving `iterationLimitReached = 0`; more rounds cannot fix that cycle.
If different batches encounter both conditions, both diagnostic flags can be 1. A zero limit flag
alone does not certify defined betweenness; request `converged` or `zeroWeightCycle` as well. The contributor
publishes incumbent centralities on a round-limit exit and rewrites every requested port on each
encoding. The graph operation has the same ports. The CPU twin runs to completion when
`maximumIterations` is omitted; an explicit value bounds search rounds with 256-slot local
queues (`localIterations` defaults to 16), and independently bounds each dependency phase
to one edge per round. It sets `iterationLimitReached` when any frontier remains at that budget;
a zero-cycle result alone does not set the limit flag. Status views must use separate physical
buffers from inputs and other outputs, even when imported with different graph IDs.


Pivots run `laneCount` at a time (default `recommendLaneCount()`, about 1M expanded nodes per batch; closeness
outputs are bit-identical for every lane count). Each batch runs one lane-expanded `GPUNetworkReachability`
(`costLimit` is the radius, `maximumIterations` and `localIterations` as there; the defaults are 64 and 16).
Closeness comes straight from those costs: one workgroup per lane reduces the reached count, cost sum and
harmonic sum in a fixed order. The direct graph and the continuation scale large partial cost sums before
addition and carry the scale through the closeness division. A pivot that reaches four nodes at cost
`2^126` each therefore has closeness `2^-126`, even though the sum exceeds float32 range. Ordinary
costs keep the same float32 additions and division. Betweenness adds Brandes' (2001) accumulation on
the tight edges, those with `cost[u] + weight == cost[w]` in f32, with either a strict cost increase
or an exactly zero-weight edge on an equal-cost plateau, exactly as the relaxation computes it. The
sigma phase (path counts) is a push-ready, pull-sum frontier schedule: a node is queued when its last tight
predecessor releases it through an `atomicSub` on a counter that starts at its tight in-degree, then sums
its predecessors' sigma in reverse-CSR order. The delta phase mirrors it from the nodes without tight
out-edges, summing `sigma(v) / sigma(w) * (1 + delta(w))` in forward-CSR order. Each batch adds the
lane-ordered sum of its deltas (skipping each lane's own pivot) times `betweennessScale` to the output,
zeroed once, so results are deterministic for a given `laneCount`. Both phases use `maximumIterations`
rounds each, one pipeline for every round and batch. Scratch memory is the frontier state, three
`laneCount * nodeCount` word arrays, and a packed copy of both CSRs made once per encoding.

Compile cost: every round of every batch is an unrolled command node, so the graph holds about
`batchCount * phases * min(maximumIterations, nodeCount)` nodes, where `phases` is 1 for the reachability search
alone and 3 with betweenness (search, sigma and delta), plus a few nodes per batch. The exact count is the
read-only property `estimatedCommandNodeCount`, and the constructor throws above 32,768 nodes (for example 64
batches x 3 phases x 1,000 rounds would be about 192,000). Exact all-pivot betweenness on graphs above roughly
15,000 to 20,000 nodes with the default `laneCount` now exceeds the cap, so large graphs need sampled pivots, a
lower `maximumIterations` or a higher `laneCount`. A graph continuation (re-entering the graph until
convergence, which would remove the need to unroll rounds) would remove the limit, but the published luma.gl
compiler does not provide one yet. Per-dispatch gating exists but does not reduce the node count.

Conventions (oracle `test/oracles/network-centrality.py`, networkx 3.7):

- Betweenness equals `networkx.betweenness_centrality(G, weight='weight', normalized=False)` on a `DiGraph` when
  every node is a pivot, and `betweenness_centrality_subset(G, sources=pivots, targets=list(G), ...)` for a
  sample, times `betweennessScale`. Endpoints are not counted and no 1/2 factor is applied (halve the result for
  an undirected graph that lists both directions). For estimates from a sample use
  `sampling: 'sampled'` and `betweennessScale: nodeCount / pivotCount`. Request
  `output.status.approximation`: it records declared sampling provenance, independently of convergence.
  The default `'exact'` is not a coverage audit; even nodeCount duplicate pivots do not prove coverage.
  Claim whole-network exactness only after verifying that every vertex appears exactly once.
- Distance-only outputs (closeness, harmonic closeness and reached counts) need only the forward
  topology. Node or edge betweenness requires the exact transpose as `reverseTopology`.
  Distances run outward from the pivots. networkx's `closeness_centrality` and `harmonic_centrality` on a
  `DiGraph` use incoming distances, so the oracle compares with `nx.closeness_centrality(G.reverse(), u=p, distance='weight', wf_improved=False)` and
  `nx.harmonic_centrality(G.reverse(), nbunch=[p], distance='weight')[p]`. Swap `topology` and `reverseTopology`
  to get networkx's incoming convention. `closeness` is `(r - 1) / S` for `r` reached nodes (the pivot
  included) and cost sum `S`, 0 when `S` is 0; the Wasserman-Faust factor is not applied.
- `costLimit` (a one-row per-frame view) is an inclusive radius: nodes beyond it and paths longer than it
  are not counted. networkx has no radius option; the oracle uses an explicit Brandes over a cutoff search
  that equals networkx when the radius is infinite.
- Edges of weight exactly zero between two nodes of equal cost are tight and
  are counted like any other edge on a shortest path: on `s -1-> a -1-> m -0-> t -1-> u` the pivot `s` gives
  `a`, `m`, `t` the dependencies 3, 2, 1, as networkx does. A positive weight below half an ulp of the cost,
  which float32 absorbs (1 at a cost of 2^24, 3 mm at 100 km in metres), is never tight: the edge is left out of
  the path counts, a node reached only across it is a root with one path, and the run still converges.
  Counting zero-weight edges needs the zero-weight tight edges to form no
  cycle. With a cycle (an undirected zero-weight edge listed in both directions is one) the number of shortest
  paths is not defined (networkx requires positive weights for the same reason): `status.zeroWeightCycle` is 1,
  `status.converged` is 0 and the betweenness values are incomplete. Give such edges a positive weight or merge
  their end nodes. Self-loops are never on a shortest path. Harmonic closeness skips nodes of cost 0, and
  parallel edges count as separate paths.
- Out-of-range pivots are ignored and their per-pivot rows are 0. `status.converged` is 1 when every batch's
  reachability and, with `betweenness`, both phases finished within `maximumIterations` and ordered every
  reached node.
- Path counts (sigma) are a float32 mantissa with a separate base-2 exponent: exact below 2^24 paths per pair,
  rounded to 24 bits beyond, and never out of range (the corner-to-corner count of a 67 x 67 unit lattice
  exceeds the float32 maximum). Delta rounds once per division (within 2.5 ULP in WGSL), addition
  and multiplication and once per added term, all terms positive, so a node's relative error is at most
  `h (7 + K) 2^-24` for a longest tight chain of `h` hops and largest tight out-degree `K`, plus
  `(pivotCount + 2) 2^-24` for the sum over pivots.
- The sigma and delta phases run one hop per round (`localIterations` applies to the search only), so
  a node's sum reads its predecessors' values only after a dispatch boundary; each phase needs about
  `h + 1` of the `maximumIterations` rounds for a longest tight chain of `h` hops.

```ts
import {GPUNetworkCentrality} from '@luma-contributors/analysis/gpu-network';
import type {CPUNetworkReachabilityInput} from '@luma-contributors/analysis/gpu-network';
import {GPUParameterBuffer, type GPUNetworkTopology} from '@luma-contributors/analysis/analysis-core';

// Pass prepareNetwork's result here. Keep uploads alive until the application tears down the graph.
declare const prepared: {forward: CPUNetworkReachabilityInput['topology']; reverse: CPUNetworkReachabilityInput['topology']};
function uploadNetwork(id: string, packed: CPUNetworkReachabilityInput['topology']): GPUNetworkTopology {
  const offsets = new GPUParameterBuffer(device, {id: `${id}-offsets`, format: 'uint32',
    length: packed.offsets.length, values: packed.offsets});
  const neighbors = new GPUParameterBuffer(device, {id: `${id}-neighbors`, format: 'uint32',
    length: packed.neighbors.length, values: packed.neighbors});
  const weights = new GPUParameterBuffer(device, {id: `${id}-weights`, format: 'float32',
    length: packed.weights.length, values: packed.weights});
  return {offsets: offsets.importToGraph(graph), neighbors: neighbors.importToGraph(graph),
    weights: weights.importToGraph(graph)};
}
const forwardTopology = uploadNetwork('centrality-forward', prepared.forward);
const reverseTopology = uploadNetwork('centrality-reverse', prepared.reverse);
const nodeCount = prepared.forward.offsets.length - 1;
const pivotRows = Uint32Array.of(0); // nonempty sampled vertex rows, not application IDs
const pivots = new GPUParameterBuffer(device, {id: 'sampled-pivots', format: 'uint32',
  length: pivotRows.length, values: pivotRows});
const pivotView = pivots.importToGraph(graph);
const betweennessBuffer = new GPUParameterBuffer(device, {id: 'sampled-betweenness', format: 'float32', length: nodeCount});
const closenessBuffer = new GPUParameterBuffer(device, {id: 'sampled-closeness', format: 'float32', length: pivotRows.length});
const approximationBuffer = new GPUParameterBuffer(device, {id: 'sampled-approximation', format: 'uint32', length: 1});
const convergedBuffer = new GPUParameterBuffer(device, {id: 'sampled-converged', format: 'uint32', length: 1});
const betweenness = betweennessBuffer.importToGraph(graph);
const closeness = closenessBuffer.importToGraph(graph);
const approximation = approximationBuffer.importToGraph(graph);
const converged = convergedBuffer.importToGraph(graph);
graph.add(new GPUNetworkCentrality({topology: forwardTopology, reverseTopology,
  pivotNodes: pivotView, sampling: 'sampled', betweennessScale: nodeCount / pivotRows.length,
  output: {betweenness, closeness, status: {converged, approximation}}}));
```

#### How it computes

{/* lens:GPUNetworkCentrality */}

::lens{scenario=gpu-network.network-centrality rung=datum bind=page datum=3 caption="Inspect this pivot: it reaches 1,199 intersections, with closeness about 0.00615 per second."}

::lens{scenario=gpu-network.network-centrality rung=formula}

::lens{scenario=gpu-network.network-centrality rung=kernel}

::lens{scenario=gpu-network.network-centrality rung=graph}

### `GPUNetworkCentralityScheduleStep`

::lens{scenario=gpu-network.network-centrality-schedule-step rung=result caption="Compare eight sampled pivots in the first fixed-capacity schedule batch."}

`planNetworkCentralitySchedule({pivotCount, laneCount})` lazily partitions pivot rows into fixed-lane
submissions. Compile one step, upload each batch into its pivot buffer, pad the final batch with
`0xffffffff`, update the one-word `reset` view, and submit the same graph on the same queue. Set reset
nonzero only on the first submission of a run. Node/edge betweenness and status accumulate on GPU;
per-pivot outputs describe the current batch and must be copied or consumed before the next submission.

For sampled estimates keep `betweennessScale = nodeCount / originalPivotCount` across all steps.
Each batch must still converge within `maximumIterations`. `createNetworkCentralityContinuation`
provides host-controlled continuation for longer paths. Do not interleave runs sharing output buffers;
inspect the final accumulated status before consuming the result.

Construction captures continuation options and port bindings. Each batch reads the current contents of
the captured GPU views. The optional `output.status` map accepts `converged`, `zeroWeightCycle`,
`iterationLimitReached`, and `approximation`.

Continuation owns the command encoder for each submission and destroys it when the submission attempt ends, including on an encoding error.
Once `runner.destroy()` starts, the runner is closed to new batches. Teardown attempts every compiled
graph and owned buffer, reports cleanup failures together, and retries failed disposals on a later
`destroy()` call. If construction and cleanup both fail, the thrown `AggregateError` includes the
original construction error as `cause` and provides `retryCleanup()`. Call that method on the
original error to retry the remaining disposals. It throws an `AggregateError` if any still fail and
can be called again. After successful cleanup, further calls have no effect.

Continuation accepts each planner descriptor directly: upload that step's pivots, then
`await runner.runBatch(step)`. The planner emits `reset: 1` for the first batch and `reset: 0` for
later batches. The runner also accepts booleans: `true`/`1` replaces totals and status (the default
when reset is omitted); `false`/`0` adds node/edge totals, takes the minimum `converged`, and retains
earlier failure and approximation flags. Its per-pivot outputs still describe only the current batch.

#### GPU-gated dependency windows

The continuation bounds each phase of a pivot batch with `maximumIterations` (1 to 4,294,967,294,
defaulting to the topology node count). Each window contains at most `roundsPerStep` rounds
(1 to 1,023, default 64) and reads one `uint32` frontier count. Frontier and score storage persist
across windows. A phase that exhausts its budget publishes incumbent scores with
`output.status.iterationLimitReached = 1` when that status view is supplied. Zero-weight cycles
have a separate status flag.

With luma.gl 10.0.0, the public runner uses conditioned dispatch in every phase, including when
the optional boolean `iterationBatch` is set to `true`. This lets the runner destroy the command
encoder if encoding throws.

The internal `GPUIterationBatch` pilot applies only to the sigma (path-count) and delta (dependency
accumulation) phases when either node or edge betweenness is requested and the topology node count
times the pivot view capacity is at most 256. Cost search and larger expanded frontiers use
conditioned dispatch. The pilot reuses the existing kernels, tight-edge order and scratch layout.
A GPU acknowledgement records the next queue count, queue parity and phase flag. A zero count
gates the remaining visits in that window. Between windows, the carry pass rebases the queue and
clears stamps. The pilot caches a batch for each required window length, including a shorter
final window, and releases them with the runner.

#### How it computes

{/* lens:GPUNetworkCentralityScheduleStep */}

::lens{scenario=gpu-network.network-centrality-schedule-step rung=datum bind=page datum=3}

::lens{scenario=gpu-network.network-centrality-schedule-step rung=formula}

::lens{scenario=gpu-network.network-centrality-schedule-step rung=kernel}

::lens{scenario=gpu-network.network-centrality-schedule-step rung=graph}

### `GPUNetworkPathExtraction`, `GPUNetworkServiceAreas`, `GPUNetworkNeighborhood`, and `GPUNetworkAnalyticsColumns`

Network analysis over the same directed CSR road network as `GPUNetworkReachability`.

- `GPUNetworkPathExtraction` walks a reachability predecessor array from per-frame targets. It
  publishes ordered (source to target) node lists and resolved CSR edge lists as `GPUCompactOutput`s,
  together with per-target offsets, costs, and found flags. Each walk is bounded by a compile-time
  `maximumPathLength`, which defaults to 1024 on both CPU and GPU. Walk truncation sets optional
  `status.candidateOverflow` on both GPU ports independently of final `status.overflow`, which
  reports insufficient output capacity or an unrepresentable total. When a batch requires more than
  4,294,967,295 node rows, the CPU twin throws and the GPU suppresses the batch with overflow flags.
  Split the targets into smaller batches and retry in either case. The per-target `lineOffsets`,
  `pathCosts` and `pathFound` are in `output`, and `targetCount` is a number or a one-row view.
  Pass the search's `output.status.converged` flag as `predecessorsComplete`. A value of 0 clears
  the found flags because a chain can end at a node the truncated search never linked.

  Routing readouts must check search convergence and `candidateOverflow` before treating an empty
  path as unreachable. After a converged search, each target with `pathFound=1` keeps its certified
  cost even if another target loses its walk. Candidate and final capacity flags describe the
  batch, so unfound targets are qualified as “incomplete batch” rather than assigned an individual
  failure. The explorer and showcase distinguish walk-budget loss (4096 nodes per explorer path,
  2048 per showcase path) from final output capacity loss; geometry statistics require complete
  output. The showcase clears its turn-comparison chart whenever either route lacks a usable edge
  sequence. Only a completed search without batch loss reports “no route found” for `pathFound=0`.
  The path-extraction lens retains the candidate flag and refuses captures whose walk budget was
  exhausted.
- `GPUNetworkServiceAreas` assigns every node from its nearest per-frame facility along the supplied
  CSR direction (outgoing: facility to node; incoming: node to facility). Assignment values are
  facility-table rows. The label pass chooses the smallest facility row from tight incoming
  predecessors' labels and any facility seeds at the node whose seed cost equals its shortest cost.
  An edge is tight when adding its weight to its source's shortest cost in float32 gives its target's
  shortest cost. For valid CSR (non-overlapping rows), optional `predecessors` follow tight edges
  within the chosen assignment back to the facility that `assignments` names. The contributor also
  reports per-facility node counts and total cost served in `output`. It composes
  `GPUNetworkReachability` with a frontier-based
  minimum-label pass. `maximumLabelIterations` bounds the label rounds (default
  `min(maximumIterations, 32)`) and `localIterations` sets the hops chained per round in both
  phases (default 16), so large-diameter grids converge at the defaults.
- `GPUNetworkNeighborhood` publishes k-hop ego networks around per-frame `startNodes` (`startCount` a number or a view), with per-frame `k` up to a compile-time `maximumHops`. `output` holds hop distances, masks, and compact node and induced-edge IDs.
- `GPUNetworkAnalyticsColumns` publishes node-aligned `degree`, `inDegree` and weak `components` columns directly on the caller's `topology` (and optional `reverseTopology`) with analysis-owned kernels, so a transient CSR built in the same graph by `GPUCOOToCSR` works as well as imported buffers. A degree counts the live slots of a row (a slot whose neighbor is `>= nodeCount` is not an edge) and a self-loop slot once, the rule of `GPUGraphAlgorithmsDegree`; `GPUNetworkStatistics` counts an undirected self-loop twice. Each column can be normalized to `[0, 1]` with a GPU extent. PageRank, core number and label propagation are luma.gl `GPUGraphAlgorithms*` operations that accept only physical topology; run them from `@luma.gl/graph/gpu-graph-algorithms`.

```ts
import {GPUNetworkReachability, GPUNetworkPathExtraction}
  from '@luma-contributors/analysis/gpu-network';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';

// All views are imported once into this graph. Paths and edge paths have distinct compact status.
declare const search: ConstructorParameters<typeof GPUNetworkReachability>[0];
declare const route: ConstructorParameters<typeof GPUNetworkPathExtraction>[0];
declare const predecessors: GraphDataView<'uint32'>;
declare const predecessorEdges: GraphDataView<'uint32'>; // authoritative CSR slots
declare const costs: GraphDataView<'float32'>;
declare const converged: GraphDataView<'uint32'>;
graph.add(new GPUNetworkReachability({...search,
  output: {...search.output, costs, predecessors, predecessorEdges, status: {...search.output.status, converged}}}));
graph.add(new GPUNetworkPathExtraction({...route, costs, predecessors, predecessorEdges,
  predecessorsComplete: converged}));
// After submission: check converged, both compact overflow flags and both candidateOverflow flags.
// Read only each compact status.count prefix; lineOffsets describe required paths, not stored capacity.
```

#### CPU network execution budgets

`computeNetworkFlowOnCPU` and `CPUNetworkFlowOperation` resolve `solver` and costed `mode` before
selecting an explicit budget. Reference and costed successive-shortest-path use
`maximumAugmentations`; uncosted parallel uses `maximumRelabels`; costed primal-dual uses
`maximumCostPhases`. The latter two modes ignore `maximumAugmentations`, including zero.
`auto` selects the same route as the contributor (including topology, mode and size triggers).
After selection, reference mode refuses `maximumRelaxationRounds`, `maximumRelabels`, `mode`
and `maximumCostPhases` in both backends. In particular, `maximumRelabels` alone does not opt
`auto` into parallel mode; select `solver: 'parallel'` to supply that budget. Both operation
forms reject incompatible reference settings at construction, before lowering or execution.
CPU parallel phases serially exhaust shortest residual paths of equal cost and hop count;
GPU phases use parallel preflow discharges, so allocation and progress can differ. An explicit
`maximumRelaxationRounds` binds each synchronous CPU search, including its final unchanged sweep.
A budget exit retains feasible flow, reports the
remaining finite demand in `unserved`, clears summary `complete` and status `converged`, and
sets `iterationLimitReached`. A finite request already served or an exhausted residual network
is complete even at the budget boundary. Omitted CPU budgets run to completion.

#### `GPUNetworkPathExtraction`

Convert reachability predecessors and target intersections into ordered start-to-target node paths with offsets, costs and found flags.

For CPU reachability, explicit `maximumIterations` and per-frame `activeIterations` bind the
search to at most `localIterations` hops per round (default 32); the active count is clamped to
the compiled maximum (default 64). Explicit `maximumTieIterations` similarly bounds zero-cost
predecessor tie levels. Budget exits retain current labels, clear `converged`, and set
`iterationLimitReached`; path extraction suppresses paths when that certificate is clear.
CPU frontier scheduling is synchronous and can advance further than GPU workgroups within a
round. With no explicit CPU budgets, searches run to completion.
CPU reachability, service areas, cost matrix and cost table accept
`costPrecision: 'float32-per-edge' | 'float64'` on their inputs; their CPU operation forms
capture the same option in props.
The inclusive cutoff is the same in both modes; precision controls the addition **before** that
comparison and the tight-edge predecessor test. Omission preserves float64 routing arithmetic
for reachability, matrices and service areas, and float32-per-edge for tables; all final costs
are float32. GPU named forms accept only `'float32-per-edge'` and reject explicit `'float64'`
with a CPU alternative.

```ts
import {computeNetworkReachabilityOnCPU, computeNetworkCostMatrixOnCPU,
  computeNetworkCostTableOnCPU, computeNetworkServiceAreasOnCPU}
  from '@luma-contributors/analysis/gpu-network';

const input = {topology: {offsets: Uint32Array.of(0, 1, 2, 2),
  neighbors: Uint32Array.of(1, 2), weights: Float32Array.of(0.1, 0.4)},
  startNodes: Uint32Array.of(0), costLimit: Float32Array.of(0.5)};
const rounded = computeNetworkReachabilityOnCPU({...input, costPrecision: 'float32-per-edge'});
const wide = computeNetworkReachabilityOnCPU({...input, costPrecision: 'float64'});
const defaultResult = computeNetworkReachabilityOnCPU(input);
// IEEE-754: binary64 sum of those binary32 edges = 0.5000000074505806;
// rounding each addition to binary32 gives exactly 0.5, inside the inclusive cutoff.
function requireValues(actual: ArrayLike<number>, expected: readonly number[], label: string) {
  if (actual.length !== expected.length ||
      expected.some((value, index) => !Object.is(actual[index], value))) {
    throw new Error(`${label}: unexpected rows or values`); // NaN cannot match a finite expectation
  }
}
const roundedCosts = [0, 0.10000000149011612, 0.5];
const wideCosts = [0, 0.10000000149011612, Infinity];
requireValues(rounded.costs, roundedCosts, 'float32 reachability');
requireValues(wide.costs, wideCosts, 'float64 reachability');
requireValues(defaultResult.costs, wideCosts, 'default reachability');
for (const costPrecision of ['float32-per-edge', 'float64'] as const) {
  const matrix = computeNetworkCostMatrixOnCPU({...input, costPrecision}, {rowCount: 1});
  const service = computeNetworkServiceAreasOnCPU({topology: input.topology,
    facilities: input.startNodes, costLimit: input.costLimit, costPrecision});
  const table = computeNetworkCostTableOnCPU({topology: input.topology,
    costLimit: input.costLimit, costPrecision}, {capacity: 9});
  const includesEndpoint = costPrecision === 'float32-per-edge';
  const expectedCosts = includesEndpoint ? roundedCosts : wideCosts;
  requireValues(matrix.costs, expectedCosts, `${costPrecision} matrix`);
  requireValues(service.costs, expectedCosts, `${costPrecision} service areas`);
  // First table row is the complete ordered set, not just membership of target 2.
  const firstTargets = table.targets.subarray(table.offsets[0], table.offsets[1]);
  const firstCosts = table.costs.subarray(table.offsets[0], table.offsets[1]);
  requireValues(firstTargets, includesEndpoint ? [0, 1, 2] : [0, 1], `${costPrecision} table targets`);
  requireValues(firstCosts, includesEndpoint ? roundedCosts : [0, 0.10000000149011612],
    `${costPrecision} table costs`);
}
```

Zero active rounds never certify a search, including an empty start set.
`unresolvedCount = 0` is not by itself a convergence certificate: on the zero-weight cycle
`0→1→0`, node 1 already has a predecessor after one tie hop, but its outgoing tie edge is
still pending. One tie round reports `[unresolvedCount, converged, iterationLimitReached] =
[0, 0, 1]`; two report `[0, 1, 0]`.

For authoritative edge provenance, request reachability `output.predecessorEdges` and bind it
as extraction `predecessorEdges`, together with the same topology in `edges`. These are CSR slots,
not caller IDs. Search selects the minimum passable parallel weight and then the lowest slot on
ties; extraction validates that the supplied slot links the recorded parent and child.
The CPU extractor and CPU operation require `predecessorEdges` for edge output. In the GPU
contributor's edges-only inference, rounded cost differences can fail to identify a parallel edge
and trigger the smallest-slot fallback.

Per-target `lineOffsets` are required compact-row boundaries before capacity clipping. A found
path can therefore be only partially stored. For target `t`, intersect
`[lineOffsets[t], lineOffsets[t+1])` with `[0, status.count)` before slicing payloads; it is fully
stored only if its required end is within the readable prefix. For offsets `[0,2,3]` and count 1,
neither target is fully stored, even with both found flags set. Require node and edge storage
completeness before drawing complete route geometry. `pathFound=1` with a converged search still
certifies that target's cost even when another target exhausts the walk budget. Tails beyond count
are unspecified. Use `edgeRows`, not an application edge ID, to identify unresolved edges: a caller
may legitimately use `0xffffffff` as an ID.

If the found paths in a GPU batch require more than 4,294,967,295 node rows in total, the
checked total suppresses the entire batch, including any requested edge output. On each
bound compact output, `status.count` and optional `status.requiredCount` are zero, and
optional `lineOffsets` are zero through the terminal offset. Optional `output.pathFound` is
zero and optional `output.pathCosts` is `+Infinity` for every target. The readable payload
prefix is empty. Each bound compact output sets `status.overflow` to 1 and sets optional
`status.unrepresentable` to 1. Optional `status.candidateOverflow` still reports walk-budget
exhaustion independently.

Read `status.overflow` and request `status.unrepresentable` to distinguish checked-total
failure from a capacity shortfall. When `status.unrepresentable` is 1, split the targets
into smaller batches and retry before decoding paths. Treat the zero `status.requiredCount`
as a suppression value.

Use the public checked decoder rather than slicing the required offsets as though they were
written counts. This fixture has two found paths, required node offsets `[0, 2, 3]`, and just
one stored node. Its edge payload has its own count and offsets, independent of node capacity:

```ts
import {decodeGPUNetworkPathExtractionOutput} from '@luma-contributors/analysis/gpu-network';

const paths = decodeGPUNetworkPathExtractionOutput({
  ids: Uint32Array.of(90), nodeRows: Uint32Array.of(0), nodeDomain: 'rows',
  pathFound: Uint32Array.of(1, 1), lineOffsets: Uint32Array.of(0, 2, 3),
  count: Uint32Array.of(1),
  edges: {ids: Uint32Array.of(0xffffffff), edgeRows: Uint32Array.of(0),
    lineOffsets: Uint32Array.of(0, 1, 1), count: Uint32Array.of(1)}
});
const actual = paths.map(path => ({found: path.found, fullyStored: path.fullyStored,
  nodeDomain: path.nodeDomain, nodes: [...path.nodes], edges: path.edges && {
    fullyStored: path.edges.fullyStored, ids: [...path.edges.ids], edgeRows: [...path.edges.edgeRows],
    resolutionValidity: [...path.edges.resolutionValidity]}}));
const expected = [
  {found: true, fullyStored: false, nodeDomain: 'rows', nodes: [],
    edges: {fullyStored: true, ids: [0xffffffff], edgeRows: [0], resolutionValidity: [1]}},
  {found: true, fullyStored: false, nodeDomain: 'rows', nodes: [],
    edges: {fullyStored: true, ids: [], edgeRows: [], resolutionValidity: []}}
];
if (paths.length !== 2 || JSON.stringify(actual) !== JSON.stringify(expected)) {
  throw new Error('Require exactly these two paths, with independently bounded node and edge payloads');
}
// Both node paths are incomplete; the first edge payload is nevertheless fully stored.
// The second one-node path requires no edges and has a complete empty edge payload.
```

The decoder also accepts `Uint8Array` or `ArrayBuffer` readbacks, preserving their byte window
and checking whole-element byte lengths, offsets and counts. Request `edges.output.edgeRows` from
the producer: an edge row of `0xffffffff` is unresolved, regardless of its application ID.
Require complete node storage, complete edge storage and nonzero edge `resolutionValidity`
before publishing a complete route geometry.

`output.ids` contains caller node identities (`nodeIds[row]`, or the identity mapping when no
map is supplied); optional `output.nodeRows` separately contains raw node rows for positional
gathers. With edge extraction, `edges.output.ids` contains caller edge identities and optional
`edges.output.edgeRows` contains CSR edge slots. Each row output must match its identity output's
capacity and use a separate buffer. The CPU twin always returns `nodeRows` and, with edges,
`edges.edgeRows`; graph operations declare those ports when requested. Use rows to gather
positions or attributes, including when caller IDs happen to equal row indices.
Operation props use `NetworkPathExtractionNodeOperationOutput` for the node bag and
`NetworkPathExtractionEdgeOperationOutput` for the edge bag. Swapped row fields are rejected
by TypeScript and at runtime before lowering. Both operation forms and the contributor capture
their declared scalar fields, output/status maps and topology maps at construction; later caller
mutation cannot change validated graph declarations. Input view contents remain per-frame.

A stopped parent phase must not turn its unfinished chain into a route. This CPU fixture checks
that certificate wiring independently of device scheduling:

```ts
import {computeNetworkReachabilityOnCPU, computeNetworkPathExtractionOnCPU}
  from '@luma-contributors/analysis/gpu-network';

const topology = {offsets: Uint32Array.of(0, 1, 2, 3, 3),
  neighbors: Uint32Array.of(1, 2, 3), weights: Float32Array.of(0, 0, 0)};
const search = computeNetworkReachabilityOnCPU({topology, startNodes: Uint32Array.of(0)},
  {localIterations: 1, maximumIterations: 8, maximumTieIterations: 1});
const paths = computeNetworkPathExtractionOnCPU({predecessors: search.predecessors,
  costs: search.costs, predecessorsComplete: search.converged,
  targets: Uint32Array.of(3), capacity: 4});
console.log([...search.converged], [...paths.pathFound], paths.count[0]); // [0], [0], 0
// All distances are zero, but a single tie hop cannot finish the three-edge parent chain.
```

::lens{scenario=gpu-network.network-path-extraction rung=result caption="Follow the highlighted 25-intersection path from the start to the West Loop library target."}

#### How it computes

{/* lens:GPUNetworkPathExtraction */}

::lens{scenario=gpu-network.network-path-extraction rung=datum bind=page datum=648 caption="Inspect the target: travel time is about 162.7 seconds, and its predecessor is intersection 660."}

::lens{scenario=gpu-network.network-path-extraction rung=kernel}

::lens{scenario=gpu-network.network-path-extraction rung=graph}

#### `GPUNetworkServiceAreas`

Assign every road intersection from the nearest facility along the supplied directed CSR, with
facility-table rows, minimum costs and optional service totals.

With a certified topology, `topologyComplete` exposes the producer's one-row
`topology.status.complete` view. A supplied one-row uint32 `output.status.inputIncomplete` is
written on each submission and is one when that certificate is zero. Assignments, costs, totals
and convergence describe the retained CSR. Check the certificate before using them as whole
service areas.

With `output.predecessors`, tie levels and costs require one storage binding of `8 * nodeCount`
bytes. Labels and weights require a separate binding of `4 * (nodeCount + edgeCount)` bytes, so
the combined node and stored edge count must be at most 33,554,432 at construction. Without
predecessors, node and edge bindings are sized independently. Graph declaration checks against the
actual device limit (134,217,728 bytes per storage binding on the default device).

“Nearest” needs a travel direction: **facility → node uses outgoing CSR; node → facility uses
incoming CSR**. A converged answer can still answer the opposite journey. For costs alone use
multi-source reachability; request service areas when the winning facility is also needed.
Upload the independently prepared layouts above, then choose explicitly:

```ts
import {GPUNetworkReachability, GPUNetworkServiceAreas, computeNetworkServiceAreasOnCPU}
  from '@luma-contributors/analysis/gpu-network';
import type {GPUNetworkTopology} from '@luma-contributors/analysis/analysis-core';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import type {CPUNetworkReachabilityInput} from '@luma-contributors/analysis/gpu-network';

// Reuse prepareNetwork and uploadNetwork printed above (typed inputs for this standalone fence).
declare const prepareNetwork: (vertices: readonly number[], edges: readonly {source: number; target: number; cost: number; id: number}[]) =>
  {forward: CPUNetworkReachabilityInput['topology']; reverse: CPUNetworkReachabilityInput['topology']};
declare const uploadNetwork: (id: string, packed: CPUNetworkReachabilityInput['topology']) => GPUNetworkTopology;
const prepared = prepareNetwork([0, 1, 2], [
  {source: 0, target: 1, cost: 2, id: 0}, {source: 1, target: 2, cost: 5, id: 1}
]);
const outgoing = uploadNetwork('facility-outgoing', prepared.forward);
const incoming = uploadNetwork('facility-incoming', prepared.reverse);
const facilities = Uint32Array.of(2);
const facilityBuffer = new GPUParameterBuffer(device, {id: 'facilities', format: 'uint32', length: 1, values: facilities});
const facilityView = facilityBuffer.importToGraph(graph); // SAME facility-table rows in all three calls
const costsBuffer = (id: string) => new GPUParameterBuffer(device, {id, format: 'float32', length: 3});
const labelsBuffer = (id: string) => new GPUParameterBuffer(device, {id, format: 'uint32', length: 3});
const completeBuffer = (id: string) => new GPUParameterBuffer(device, {id, format: 'uint32', length: 1});
const costsOnly = costsBuffer('costs-only').importToGraph(graph);
const outwardCosts = costsBuffer('outward-costs').importToGraph(graph);
const inwardCosts = costsBuffer('inward-costs').importToGraph(graph);
const outwardAssignments = labelsBuffer('outward-assignments').importToGraph(graph);
const inwardAssignments = labelsBuffer('inward-assignments').importToGraph(graph);
const costsOnlyComplete = completeBuffer('costs-only-complete').importToGraph(graph);
const outgoingComplete = completeBuffer('outgoing-complete').importToGraph(graph);
const incomingComplete = completeBuffer('incoming-complete').importToGraph(graph);
graph.add(new GPUNetworkReachability({id: 'costs-from-facilities', topology: outgoing,
  startNodes: facilityView, output: {costs: costsOnly, status: {converged: costsOnlyComplete}}}));
graph.add(new GPUNetworkServiceAreas({id: 'facility-to-node', topology: outgoing, facilities: facilityView,
  output: {costs: outwardCosts, assignments: outwardAssignments, status: {converged: outgoingComplete}}}));
graph.add(new GPUNetworkServiceAreas({id: 'node-to-facility', topology: incoming, facilities: facilityView,
  output: {costs: inwardCosts, assignments: inwardAssignments, status: {converged: incomingComplete}}}));
// For costs-only node → facility, use incoming with the SAME facilityView as startNodes.
const outward = computeNetworkServiceAreasOnCPU({topology: prepared.forward, facilities});
const inward = computeNetworkServiceAreasOnCPU({topology: prepared.reverse, facilities});
for (const result of [outward, inward]) {
  if (result.converged[0] === 0) throw new Error('Withhold unfinished facility allocation');
  const assignment = result.assignments[1]; // facility TABLE row, not a vertex row
  if (assignment !== 0xffffffff) {
    console.log(facilities[assignment], result.costs[1]);
  }
}
```

For this direction fixture, prepare `0→1→2` with costs `2,5`: facility `[2]` gives outward costs
`[Infinity,Infinity,0]` and inward costs `[7,5,0]`, with convergence 1 in both cases. On the
asymmetric fixture `0→1:2, 1→0:8, 1→2:3, 2→1:9`, facilities `[2,0]` give vertex 1 facility row
**1**, cost **2**, outgoing, and row **0**, cost **3**, incoming. Thus the corresponding facility
vertex rows are 0 and 2. Check convergence and `0xffffffff` before indexing `facilities[assignment]`.
The recipe below computes **facility to demand** travel, using outgoing roads.



Optional one-row `uint32` ports `output.status.converged` and
`output.status.iterationLimitReached` cover all three phases: cost relaxation, facility-label
propagation and, when requested, predecessor tie levels. `iterationLimitReached` is exactly
`1 - converged` and can be requested alone. A budget exit retains the current costs, assignments
and predecessors. With a nonzero round budget, an empty active facility set converges. Both
ports reset on every encoding.
The graph operation and CPU twin expose the same scalar ports. Explicit `maximumIterations`,
`maximumLabelIterations` and `maximumTieIterations` bind CPU cost, label and requested predecessor
phases, using synchronous hops bounded by `localIterations` (default 16). Per-frame `activeIterations`
clamps both cost and label rounds. Omitted CPU budgets retain exact traversal. On `0→1→2` with
one facility at 0, zero active rounds retain costs `[0, Infinity, Infinity]`, facility count `[1]`
and status `[converged, iterationLimitReached] = [0, 1]`; four one-hop rounds complete with
costs `[0, 1, 2]`, count `[3]` and status `[1, 0]`.
An unassigned node (`assignments=0xffffffff`) has no predecessor, even if an adjacent node is
also unassigned. On `0→1→2→3` with settled unit costs and one label hop, assignments are
`[0,0,NONE,NONE]`, parents are `[NONE,0,NONE,NONE]`, and the facility count is `[2]`.
Both operation forms capture input bindings, nested output maps and phase budgets at construction;
later props mutation does not change execution or repeated lowering. Bound input contents remain
per-frame values. The CPU twin uses float64 additions **by default**: float32 edges `0.1,0.4`
at cutoff `0.5` exclude the final node (sum `0.5000000074505806`). Set
`costPrecision: 'float32-per-edge'` on the pure input or named CPU props to round before the
inclusive cutoff and admit that node at `0.5`, as GPU float32 addition does. The selected
arithmetic also governs facility labels and predecessor witnesses. Likewise, on weights
`[1, 2**-25]` with cutoff `1`, the
float64 default excludes the last node, while the explicit float32-per-edge mode admits it at
cost `1`. See the [full-array precision controls](#gpunetworkpathextraction).
The CPU implementation caps its derived cost-hop allowance at the graph's node
count, which suffices to exhaust a nonnegative search, so large valid round budgets do not overflow
an internal hop bound. GPU round and device limits still apply to GPU construction.
When no predecessor output is requested, neither operation runs the predecessor phase and
convergence depends only on costs and labels. The pure CPU function's `computePredecessors: false`
likewise skips tie search and returns `NONE` in every uncomputed predecessor row.

::lens{scenario=gpu-network.network-service-areas rung=result caption="Compare 4 service areas; each colour marks the facility nearest by travel time."}

#### How it computes

{/* lens:GPUNetworkServiceAreas */}

::lens{scenario=gpu-network.network-service-areas rung=datum bind=page datum=318 caption="Inspect this facility intersection: its assigned facility has travel cost 0 seconds."}

::lens{scenario=gpu-network.network-service-areas rung=formula}

::lens{scenario=gpu-network.network-service-areas rung=kernel}

::lens{scenario=gpu-network.network-service-areas rung=graph}

#### `GPUNetworkNearestPOIs`

Rank distinct points of interest by directed travel cost from each query node using
`GPUNetworkNearestPOIs` from `@luma-contributors/analysis/gpu-network`. Supply a weighted
CSR topology, `queryNodes`, and aligned `poiNodes` and `poiIds` views. Multiple rows with
one application ID represent different entrances to the same POI. The least-cost entrance
wins, with ties resolved by smallest input row. Equal costs between distinct identities
are ordered by unsigned ID. Zero-cost edges are traversable. Negative or nonfinite weights
are impassable, and POI rows with out-of-range nodes or ID `0xffffffff` are skipped.

Allocate `queryNodes.length * neighborCount` rows for each rank column. Rank `rank` of
query `query` is at `query * neighborCount + rank`. An empty rank has `0xffffffff` in
`output.poiIds` and `output.poiRows`, positive infinity in `output.costs`, and zero in
`output.validity`. Every submission overwrites all rank and status rows.

`output.status` contains three one-row `uint32` views. `converged` covers all query
batches. `iterationCount` sums rounds that dispatched relaxation work. A batch with
no valid query nodes contributes zero rounds. If `iterationLimitReached` is one, treat
the returned ranks as the best found so far.

Supply at least one query and 1–64 POI rows. `neighborCount` defaults to 1 and can be
1–16. `maximumIterations` defaults to 64 with a range of 1–1024. `localIterations`
defaults to 16 with a range of 1–64 hops per round. An optional one-word
`activeIterations` view can set a smaller budget on each submission, including zero.
`laneCount` controls how many queries share a batch. Total work is limited to 32,768
command nodes, and query batches must fit the device storage bindings. View shapes and
batch settings are fixed at construction.

{/* lens:GPUNetworkNearestPOIs */}

#### `GPUNetworkNeighborhood`

Find intersections within a hop radius of road-network starts and return hop distances, membership masks and induced edges.

::lens{scenario=gpu-network.network-neighborhood rung=result caption="See the 49 intersections within 6 hops of the start, shaded by hop count."}

#### How it computes

{/* lens:GPUNetworkNeighborhood */}

::lens{scenario=gpu-network.network-neighborhood rung=datum bind=page datum=1088 caption="Inspect the start intersection: its hop distance is 0."}

::lens{scenario=gpu-network.network-neighborhood rung=formula}

::lens{scenario=gpu-network.network-neighborhood rung=kernel}

::lens{scenario=gpu-network.network-neighborhood rung=graph}

#### `GPUNetworkAnalyticsColumns`

Compute node-aligned degree and min-max normalized columns from road connectivity.

Construction captures the forward and reverse topology bindings, the requested columns and status
bindings, and `components.maximumIterations`. Each execution reads the current contents of the
captured CSR views. The optional `components.status` map accepts `converged`.

Degree normalization returns zero for a constant column. When the maximum degree exceeds 2²⁴,
it subtracts in uint32 before converting the differences to float32 for division.

::lens{scenario=gpu-network.network-analytics-columns rung=result caption="Find high-degree junctions; the highlighted intersection has 6 outgoing roads."}

#### How it computes

{/* lens:GPUNetworkAnalyticsColumns */}

::lens{scenario=gpu-network.network-analytics-columns rung=datum bind=page datum=1088 caption="Inspect this intersection: degree 2 becomes a normalized score of about 0.2."}

::lens{scenario=gpu-network.network-analytics-columns rung=formula}

::lens{scenario=gpu-network.network-analytics-columns rung=kernel}

::lens{scenario=gpu-network.network-analytics-columns rung=graph}

### `GPUNetworkStatistics`

Summarize road connectivity into component counts, degree histograms and maxima in one GPU-written table of words.

::lens{scenario=gpu-network.network-statistics rung=result caption="Read the GPU summary: 1,199 intersections, 2,810 directed edges, and one connected component."}

Statistics for a graph panel over the same CSR as `GPUNetworkAnalyticsColumns`, reduced on the GPU
into one caller-owned `uint32` summary. It reports live node, edge and slot counts, weak component
count and largest component size, isolated nodes, maximum degrees, out-, in- and total-degree
histograms (`'linear'` or `'log2'` bins), and the modularity of a caller-supplied community
labeling. Optional `nodeMask` and `edgeMask` restrict every statistic to live rows. Components run analysis-owned masked minimum-label propagation over weak adjacency, so masking
a bridge node splits its component; labels remain incumbents until `componentsConverged` is true. Modularity is accumulated with exact integer atomics and a fixed-order f32 finish,
so it is deterministic. On undirected graphs a self-loop adds 2 to the degree, the histograms, the
maxima and the modularity volumes, as in networkx and `GPUGraphAlgorithmsModularity`; slot and edge counts count
the stored slot once. (The `degree` column of `GPUNetworkAnalyticsColumns` counts a self-loop slot once,
as `GPUGraphAlgorithmsDegree` does, so the two differ on nodes with self-loops.) The resolution
and linear bin width are per-frame parameters (`getGPUNetworkStatisticsParameterValues`). Read the
summary back and decode it with `decodeGPUNetworkStatisticsFromBytes` (or the checked words reader). Scratch (the masked adjacency, labels
and convergence flag) is graph transients; the contributor owns no buffers. Components run at most
`maximumComponentIterations` rounds.
The statistics packer requires resolution finite after float32 conversion. `degreeBinWidth` must be
finite; after flooring and clamping to at least 1 it must fit uint32 (at most 4,294,967,295).
Use the same `degreeBinCount` for allocation, construction and decoding: 64 bins need
`getGPUNetworkStatisticsLength(64)` words, including all three histograms. Successfully read the
whole summary before decoding; an unread or truncated summary cannot certify zero counts.
Prefer `decodeGPUNetworkStatisticsFromBytes({bytes: await buffer.readAsync()})` for byte reads
or `decodeGPUNetworkStatisticsWords(words)` for an exact logical uint32 view.
Numeric word arrays are also accepted. The logical layout is
16 header words plus three degree histograms; bin counts are integers in 1–4,096. On an exact
record the decoder can infer `(wordLength - 16) / 3`. Bound the logical view before decoding padded storage.
The slot loops are load-balanced, so a hub row spreads over many workgroups; `topology.offsets` must be non-decreasing.

```ts
import {GPUNetworkStatistics, decodeGPUNetworkStatisticsFromBytes, getGPUNetworkStatisticsLength}
  from '@luma-contributors/analysis/gpu-network';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';

declare const inputs: Omit<ConstructorParameters<typeof GPUNetworkStatistics>[0], 'output'>;
const degreeBinCount = 64;
const summary = new GPUParameterBuffer(device, {id: 'stats', format: 'uint32',
  length: getGPUNetworkStatisticsLength(degreeBinCount)});
graph.add(new GPUNetworkStatistics({...inputs, degreeBinCount, degreeBinning: 'log2',
  output: summary.importToGraph(graph)}));
// Call only after the application has submitted and awaited the encoding.
async function readStatistics() {
  const bytes = await summary.buffer.readAsync();
  const statistics = decodeGPUNetworkStatisticsFromBytes({bytes}, {degreeBinCount});
  if (!statistics.componentsConverged) throw new Error('Component summary is incomplete');
  return statistics;
}
```

#### How it computes

{/* lens:GPUNetworkStatistics */}

::lens{scenario=gpu-network.network-statistics rung=datum bind=page datum=2 caption="Inspect the out-degree histogram: 527 intersections have degree 2."}

::lens{scenario=gpu-network.network-statistics rung=formula}

::lens{scenario=gpu-network.network-statistics rung=kernel}

::lens{scenario=gpu-network.network-statistics rung=graph}

{/* parameters: GPUNetworkStatistics generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUNetworkStatistics` parameters

Import from `@luma-contributors/analysis/gpu-network`: `GPUNetworkStatistics`.

- Packer: `getGPUNetworkStatisticsParameterValues(settings?)`, writes `GPU_NETWORK_STATISTICS_PARAMETER_LENGTH` (2) `uint32` values.

Parameter-buffer settings packed by `getGPUNetworkStatisticsParameterValues`:

| Field | Type | Description |
|---|---|---|
| `resolution` (optional) | `number` | Modularity resolution `gamma`, finite in float32. Defaults to 1. |
| `degreeBinWidth` (optional) | `number` | Finite linear degree bin width, floored and clamped to at least 1; encoded width at most 4294967295. Defaults to 1. |

{/* /parameters */}


### `GPUStreetStatistics`

Summarize grouped physical road segments with `GPUStreetStatistics` from
`@luma-contributors/analysis/gpu-network`. Supply `streetOffsets` from zero to the number of
segment rows, with at least one street. Repeated offsets represent empty streets. Supply
`segmentLengths` and `segmentEndpointDistances` in the same spatial model and unit.
For two-way streets, supply each physical segment once. Zero-length measurement views
must belong to the graph and may start at the end of their backing buffer.

Each output column has one row per street. `segmentCount` counts all assigned rows.
`validCount` counts rows with zero or normal float32 measurements satisfying
`0 <= endpointDistance <= segmentLength <= 2^95`. The length cap keeps both reduction
totals representable for supported segment counts. `sum` and `mean` use the accepted segment
lengths, and `mean` divides by `validCount`. `circuity` divides total segment length by
total endpoint distance over the same accepted rows. A zero distance sum or a ratio above
`2^127` yields NaN for circuity. A street with no accepted rows writes a zero sum, NaN
mean and circuity, and zero `output.validity`.

Malformed offsets invalidate the whole partition. The one-row `output.status.complete`
is one when the partition is valid, every supplied segment is accepted, and every defined
circuity fits the limit. A street may still have usable length results when completeness
is zero. View lengths stay fixed while offsets and measurements may change on replay.
Device storage bindings bound the view sizes.

{/* lens:GPUStreetStatistics */}

### `GPUStreetSimplification`

`GPUStreetSimplification` from `@luma-contributors/analysis/gpu-network` contracts eligible
degree-two physical street chains. A degree-two node contracts when its two distinct links
permit matching directed continuations. Parallel links to the same neighbor, self-loops and
explicitly preserved nodes are barriers. A pure cycle becomes a loop anchored at its lowest
original node row. Retain the original node table for endpoint identities and isolated nodes.

#### `GPUStreetSimplification` parameters

| Field | Type | Description |
|---|---|---|
| `edgeNodes` | `GraphDataView<'uint32x2'>` | Original endpoint node rows. Supply one row per physical link, including a two-way link once. |
| `edgeIds` | `GraphDataView<'uint32'>` | Application ID per physical link. IDs may repeat. `0xffffffff` is reserved. |
| `weights` | `GraphDataView<'float32x2'>` | Forward and reverse costs in endpoint order. Positive infinity closes one direction. |
| `nodePositions` | `GraphDataView<'float32x2'>` | XY by original node row in one planar native frame. |
| `spatialContext` (optional) | `GPUSpatialContext` | Planar coordinates with the native metric. |
| `preservedNodes` (optional) | `GraphDataView<'uint32'>` | Nonzero flags preserve origins, destinations and other significant nodes. |
| `output` | `GPUStreetSimplificationOutput` | Chain rows, ordered CSR provenance and scalar status views. |

Allocate `ids`, `chainNodes`, `chainCosts` and `endpointBearings` with the same chain capacity.
Rows sort by `ids`, the canonical outward half-edge encoded as twice the original edge row
plus one for reverse order. `chainNodes` holds the chain endpoints and `chainCosts` holds both
directional float32 tree sums. `endpointBearings` holds the outward XY displacement of the first
usable segment at each end, in input units. Coincident segments are skipped. An entirely
coincident chain has zero bearing vectors.

Allocate chain capacity plus one row for `chainOffsets` and one row per input physical edge for
each provenance column. Read the chain prefix through `status.count` and the provenance prefix
through `chainOffsets[status.count]`. `sourceEdgeIds` and `sourceEdgeRows` identify the application
edge and original physical row respectively. `sourceEdgeDirections` is 0 in source endpoint order
and 1 in reverse order. Each published chain has its full provenance.

`status.requiredCount` reports the count before truncation, `status.overflow` flags omitted chains
and `status.invalidCount` counts rejected physical links. Zero chain capacity still reports the
required count and any losses. A complete result accepts every edge,
publishes every chain and preserves directed reachability between retained nodes. Routing that
depends on the original per-edge float32 rounding and tie order must use the original directed
graph in its original order. The instance's `routingSource` retains the input `edgeNodes`,
`edgeIds`, `weights` and `nodeCount` for constructing that graph. A scalar `chainCosts` shortcut
can change the winning route.

The physical edge and output chain capacities are each capped at 2^20 rows, and the node table
at 2^22 rows. Each of the two gated doubling stages takes at most
`ceil(log2(max(1, edgeCount)))` rounds. Costs may be zero, normal nonnegative float32 up to
2^95, or positive infinity for a closed direction. Every physical edge needs an open direction.
Each coordinate component must be zero or have magnitude between 2^-103 and 2^120, inclusive,
so nonzero component differences remain normal. Invalid nodes referenced by links, invalid
coordinates, reserved application IDs and invalid costs reject those links. Device storage
bindings also apply. View extents stay fixed while contents may change on replay.

{/* lens:GPUStreetSimplification */}

### `GPUStreetTurnAngles`

`GPUStreetTurnAngles` from `@luma-contributors/analysis/gpu-network` evaluates caller-requested
directed transitions using the terminal segments of simplified chains. Use `GPUStreetStatistics`
alongside it with separate physical length and distance inputs when length and circuity are needed.

#### `GPUStreetTurnAngles` parameters

| Field | Type | Description |
|---|---|---|
| `streets` | `Pick<GPUStreetSimplificationOutput, 'chainNodes' \| 'chainCosts' \| 'endpointBearings' \| 'status'>` | Chain columns and all five simplification status words. |
| `turnPairs` | `GraphDataView<'uint32x2'>` | Incoming and outgoing oriented chain rows. Encode each as twice the chain row plus one for reverse travel. |
| `turnOffsets` | `GraphDataView<'uint32'>` | Nondecreasing CSR partition from zero through the pair count, with at least one group. |
| `output` | `GPUStreetTurnAnglesOutput` | Per-pair signed angles, per-group summaries and scalar status views. |

`signedAngles` has one radian angle per pair. Counterclockwise turns in XY are positive, straight
travel gives zero and exact U-turns give +π. Near reversal, an integer orientation predicate
recovers the sign from the stored float32 displacements. Out-of-range pairs, closed directions,
mismatched junctions, missing bearings and near reversals outside the predicate's exponent span
yield NaN. Pair and group counts are each capped at 2^22, the input chain capacity is capped at
2^20, and device storage bindings apply. The supplied terminal vectors must have normal nonzero
magnitudes up to 2^121 to represent a usable bearing.

Each group gets a `validCount`, an absolute angle `sum` and `mean`, and a `validity` flag. Empty
groups have zero sum, NaN mean and zero validity. A malformed partition suppresses all angles
and sets every group sum and mean to NaN. A valid pair inside a partial chain prefix can still
contribute. `status.inputIncomplete` reports an incomplete chain input. For a well-formed
partition `status.invalidCount` counts rejected pairs. `status.complete` requires a valid
partition, all pairs usable and a complete chain input.

{/* lens:GPUStreetTurnAngles */}

### `GPUNetworkSubgraphFilter`

Keep road edges and intersections that pass range predicates, returning consistent node and edge masks with live counts.

::lens{scenario=gpu-network.network-subgraph-filter rung=result caption="Compare 908 retained directed road edges with the faint full graph; 805 intersections remain."}

Turns attribute and time predicates on node and edge rows into a consistent induced subgraph of a forward CSR network.

- Node `v` is live when its caller `nodeMask` is nonzero and every enabled node range accepts its f32 column value. Ranges are half-open (`min <= value < max`); NaN never passes.
- Slot `u -> v` is live when its caller mask is nonzero, every enabled edge range and time gate accepts it, and both endpoints are live. The f32 `edgeTimes` window and the exact Int64 `edgeTimeWords` window are closed (`start <= t <= end`).
- Undirected graphs list each edge in both slots. By default an edge is live only if both slots pass, so `edgeMask` is always symmetric; set `pairUndirectedSlots: false` to skip the O(degree) pairing when columns are already symmetric.
- `dropIsolated` also kills nodes with no live incident slot.
- Prefer `nodeAttributeRanges`, `edgeAttributeRanges` (half-open, in their attribute columns'
  units), and `closedEdgeTimeWindow` (closed, in `edgeTimes` units). Attribute bounds round upward
  to float32; the closed time start rounds upward and its end downward, preserving the requested
  membership on stored float32 columns.
- Ranges live in one f32 `parameters` view (`getGPUNetworkSubgraphFilterParameterValues`) and the time-word window in `uint32Parameters` (`getGPUTimeWindowFilterWordParameterValues`); rewriting them never recompiles.
- Outputs: `output.nodeMask` and `output.edgeMask` (1 live, 0 dead; feed `GPUNetworkStatistics` and `filterMask`), `counts` (decode with `decodeGPUNetworkSubgraphFilterCountsWords`), compact `liveNodes` and `liveEdgeSlots` (stable ascending, overflow-reporting), and an `inducedTopology` (`offsets`, `neighbors` over the original node ids, optional `sourceSlots`, `status.overflow`) built with a prefix sum over live degree. Rows past the live totals (`edgeMask` slots past `offsets[nodeCount]`, induced CSR rows past the live slot count) are written every frame: 0 and `0xffffffff`.
- Before binding an `inducedTopology` to an unchecked row walker or adjacency matrix, successfully
  read its `status.overflow` and require zero on that submission. Offsets retain required slot counts
  on overflow and can exceed stored neighbor capacity; recheck after each changed input.
- Results are exact: integer arithmetic and comparisons only.

```ts
import {GPUNetworkSubgraphFilter, getGPUNetworkSubgraphFilterParameterValues, decodeGPUNetworkSubgraphFilterCountsFromBytes}
  from '@luma-contributors/analysis/gpu-network';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';

// topology, population/speed columns and caller-owned output masks/counts are graph-local views.
declare const inputs: Omit<ConstructorParameters<typeof GPUNetworkSubgraphFilter>[0], 'parameters'>;
const layout = {nodeColumnCount: 1, edgeColumnCount: 1, hasEdgeTimes: false};
const parameterBuffer = new GPUParameterBuffer(device, {id: 'filter', format: 'float32', length: 8,
  values: getGPUNetworkSubgraphFilterParameterValues(layout,
    {nodeAttributeRanges: [[1000, Infinity]], edgeAttributeRanges: [[30, 90]]})});
graph.add(new GPUNetworkSubgraphFilter({...inputs, dropIsolated: true,
  parameters: parameterBuffer.importToGraph(graph)}));
// inputs.nodeColumns must contain the one population column; inputs.edgeColumns the one speed column.
// After submission, read the count allocation as four logical uint32 words.
declare const countBytes: Uint8Array;
console.log(decodeGPUNetworkSubgraphFilterCountsFromBytes({bytes: countBytes.subarray(0, 16)}));
```

#### How it computes

{/* lens:GPUNetworkSubgraphFilter */}

::lens{scenario=gpu-network.network-subgraph-filter rung=datum bind=page datum=100 caption="Inspect the rejected edge: its travel time is about 12.4 seconds."}

::lens{scenario=gpu-network.network-subgraph-filter rung=formula}

::lens{scenario=gpu-network.network-subgraph-filter rung=kernel}

::lens{scenario=gpu-network.network-subgraph-filter rung=graph}

{/* parameters: GPUNetworkSubgraphFilter generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUNetworkSubgraphFilter` parameters

Import from `@luma-contributors/analysis/gpu-network`: `GPUNetworkSubgraphFilter`.

- Packer: `getGPUNetworkSubgraphFilterParameterValues(layout, state?)`, writes `getGPUNetworkSubgraphFilterParameterLength(...)` `float32` values.
  - `state` (`GPUNetworkSubgraphFilterState`)

Parameter-buffer settings packed by `getGPUNetworkSubgraphFilterParameterValues`:

| Field | Type | Description |
|---|---|---|
| `nodeColumnCount` | `number` | Number of node columns. |
| `edgeColumnCount` | `number` | Number of edge columns. |
| `hasEdgeTimes` | `boolean` | Whether an f32 edge time column exists. |

{/* /parameters */}

### `GPUNetworkCoarsening`

Aggregate road intersections by zone label into supernode counts, centroids and sorted weighted superedges.

Construction captures coarsening topology descriptors and nested compact-output, output and status
maps. Later mutation of those objects cannot replace bindings; writes to the originally bound
views remain live across submissions.

`output.edges.status.overflow` reports final superedge capacity loss. Optional
`output.edges.status.candidateOverflow` reports excluded labels and edges; `requiredCount` counts
retained superedges and is a lower bound on the full requirement when labels were excluded.
`labelsComplete` carries an upstream partition solver's completion word.
`partitionProvenance.labelsComplete` retains that evidence (or the optional output copy); a zero
word means the grouped graph is provisional even when both edge loss flags are zero. With no
solver word, caller-supplied categorical labels are treated as complete.
The coarsening lens retains both overflow flags and refuses capture when either is nonzero;
nonempty retained groups alone cannot certify that all live input labels were included.

::lens{scenario=gpu-network.network-coarsening rung=result caption="Compare 4 zones joined by 9 superedges; line colour counts directed road edges between zones."}

Maximum: with `output.edgeWeights`, `output.edges.ids` has at most `getGPUNetworkCoarseningMaximumWeightedEdgeCapacity(device)` (16777216 on a default device) rows, because the 64-bit weight accumulators take 8 bytes per superedge.

Summarizes a network `topology` (weights and `nodePositions` optional) by a node group label (a community, component or spatial cell) for compound nodes when zoomed out. Every result is in `output`. Supernode outputs: `groupNodeCount` plus optional `groupIntraEdgeCount`, `groupIntraWeight`, `groupCentroid` (`float32x2`), `groupBounds` (`float32x4`) and `groupValueSum`, each with exactly `groupCapacity` rows. Superedges are a bounded `edges` output (`ids` is the source group) with `edgeTargetGroups`, `edgeCounts` and optional `edgeWeights`, sorted by `(source, target)`; undirected superedges have `source < target`. An optional 8-word `summary` reports live and overflowed nodes, counted/dropped/intra/inter edges, group count and the unclamped superedge count.

```ts
import {GPUNetworkCoarsening, decodeGPUNetworkCoarseningSummaryFromBytes}
  from '@luma-contributors/analysis/gpu-network';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';

// Ordinary topology/labels and named caller-owned group outputs, already imported into graph.
declare const inputs: Omit<ConstructorParameters<typeof GPUNetworkCoarsening>[0], 'labelsComplete'>;
declare const solverLabelsComplete: GraphDataView<'uint32'>; // completion of the solver that wrote inputs.labels
const sourceGroups = inputs.output.edges.ids;
declare const count: GraphDataView<'uint32'>;
declare const overflow: GraphDataView<'uint32'>;
declare const candidateOverflow: GraphDataView<'uint32'>;
const coarsening = new GPUNetworkCoarsening({...inputs, labelsComplete: solverLabelsComplete,
  output: {...inputs.output, edges: {ids: sourceGroups, status: {count, overflow, candidateOverflow}}}});
graph.add(coarsening);
const labelsComplete = coarsening.partitionProvenance.labelsComplete;
// Require successfully read labelsComplete != 0, overflow == 0 and candidateOverflow == 0.
// Both edge flags can be zero while the solver's groups are still provisional.

// After submitting, read the optional summary allocation (eight logical uint32 words).
declare const summaryBytes: Uint8Array;
const summary = decodeGPUNetworkCoarseningSummaryFromBytes({bytes: summaryBytes.subarray(0, 32)});
console.log(summary);
```

Labels are dense group IDs below the compile-time `groupCapacity`. Its exported addressing ceiling is
`GPU_NETWORK_COARSENING_MAXIMUM_GROUP_CAPACITY = floor(0xffffffff / 10)` (429,496,729 groups),
because the per-group accumulator uses ten uint32 words. Each per-group output and scratch binding
must also fit the device storage-binding and buffer limits, which usually impose a lower capacity.
The existing large-group headless regression uses 131,072 groups with separate source/target keys;
the addressing ceiling alone is not an allocation guarantee.

A live node with `label >= groupCapacity` is excluded and sets `edges.status.candidateOverflow`; final `edges.status.overflow` remains zero when the retained superedges fit. Undirected CSRs list each edge in both directions and each edge counts once. Counts are integer exact. Weight, position and value sums use 64-bit fixed-point atomics, so they are bitwise reproducible. By default the unit of each sum follows the data (a power of two derived on the GPU from the largest term that is summed, the rule of the shared fixed-point accumulator), so 1,000 weights of 1e-4 sum to 0.1; pass `fixedPointScale` (a power of two, 65536 was the former default) only to pin a fixed rounding step of `1 / fixedPointScale` per addend; an addend larger than about `4e18` steps (6.1e13 at 65536) then saturates at that value. Superedges use a stable sort and segment, so order and the kept prefix on overflow are deterministic. CSR slots past `offsets[nodeCount]` take the sentinel key and never become superedges. Inputs must be finite.

#### How it computes

{/* lens:GPUNetworkCoarsening */}

::lens{scenario=gpu-network.network-coarsening rung=datum bind=page datum=1 caption="Inspect this zone: it contains 216 intersections, summarized by its centroid."}

::lens{scenario=gpu-network.network-coarsening rung=kernel}

::lens{scenario=gpu-network.network-coarsening rung=graph}

### `GPUGraphSignalFilter`

Smooth signals on an undirected weighted graph, select a frequency band, or compute
spectral graph wavelet responses at named scales. The operator applies a shared Chebyshev
recurrence to the symmetric normalized Laplacian, with sparse GPU matrix–vector products.
The calculation uses vertex indices and dimensionless scales.

Supply packed CSR with `vertexCount + 1` offsets and exactly one neighbor and positive
`float32` weight per stored slot. Each row must contain strictly ascending, unique neighbor
IDs. Reciprocal slots must carry identical weights. Sum parallel edges before upload.
Supply one finite `float32` signal value per vertex. A self loop contributes once to the
degree and cancels in the diagonal numerator. A vertex with no non-self edge has a zero
Laplacian row. Heat preserves its signal and band-pass and wavelet responses are zero.
Degree sums use float32, so weights below a sum's local rounding resolution can disappear
from the denominator. The diagonal numerator sums non-self weights separately.

Bind fixed names, kinds and order with `filters`. Pack the live scales into `parameters`,
a caller-owned `GPUParameterBuffer` view with `1 + 2 * filters.length` float32 rows.
The first word is the absolute quotient tolerance in [0, 2], default `1e-4`. Each band
uses `scale` and a second word that holds `longScale` for band-pass and zero otherwise.
The long scale must exceed the short scale after float32 rounding.
The CSR, certificate, signal and parameter contents can change between submissions.

| Kind | Transfer at eigenvalue `lambda` |
| --- | --- |
| `heat` | `exp(-scale * lambda)`. |
| `bandPass` | Short-scale heat minus long-scale heat. |
| `wavelet` | `g(scale * lambda)`, using `g(x) = x` up to 1, a matching cubic on [1, 2], and `2/x` from 2 onward. |

The wavelet cubic matches both endpoint values and slopes (1 and −1/2) under the
conditions described by [Hammond, Vandergheynst and Gribonval (2011), sections 6 and 8.1](https://doi.org/10.1016/j.acha.2010.04.005).

The sparse power phase applies the nonnegative comparison matrix `B = abs(L)`, with
entrywise absolute values. For a positive vector `v`, the maximum component of `(Bv)/v`
bounds the spectral radius of `B` and thus the maximum Laplacian eigenvalue. The operator
uses `(I+B)v` to update the positive vector. It keeps the smallest observed upper quotient
or the universal bound of 2, with float32 padding. Isolates are excluded from the quotient
spread. Disconnected components may have
different comparison spectral radii, so the spread may stay above tolerance. Loopless
graphs can retain the universal bound. When the topology stores no slots, the interval
is exactly zero.

Supply caller-owned `output.filtered` and `output.validity`, each with
`filters.length * vertexCount` rows. Row `filterIndex * vertexCount + vertex` holds a
`float32` response and a `uint32` validity word. Invalid responses are NaN with validity
zero. `output.lambdaUpperBound` is a one-row `float32` view. A malformed CSR row, invalid
signal or parameter values, or an optional `topology.status.complete` word different from
one invalidates all bands and the bound.

| One-row `uint32` status | Meaning |
| --- | --- |
| `complete` | One when every requested response is finite and usable. |
| `approximation` | One when the polynomial is evaluated on a nonzero interval. |
| `invalidCount` | Number of bad vertex rows. |
| `converged` | The float32 quotient spread met tolerance, or the topology stores no slots. |
| `iterationCount` | Number of power evaluations performed. |
| `iterationLimitReached` | Valid input exhausted the power budget. The returned bound remains usable. |
| `inputIncomplete` | The supplied topology certificate differed from one. |

Set `polynomialDegree` from 0 to 128 (default 48) and `maximumIterations` from 0 to 64
(default 16). Degree zero uses the transfer at zero for every vertex. Approximation error
depends on the transfer function, scale and degree. The operator accepts 1–1,048,576 vertices,
up to 8,388,608 stored slots, at most 256 slots per row, and 1–8 filters. Supported scales
are 2^-16 through 16, weights are 2^-40 through 2^40, and signal magnitude is at most
2^60. Shapes and budgets must also fit the device storage limits and the shared
32,768-command budget. The API provides forward responses at caller-selected scales.
See [GPUGraphFourier](#gpugraphfourier) for projection onto supplied Laplacian modes.
Inverse wavelet synthesis and automatic scale placement remain open.

```ts
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUGraphSignalFilter,
  getGPUGraphSignalFilterParameterValues,
  type GPUGraphSignalFilterProps
} from '@luma-contributors/analysis/gpu-network';

declare const ports: Pick<GPUGraphSignalFilterProps, 'topology' | 'signal' | 'output'>;
const settings = [{kind: 'bandPass', scale: 0.25, longScale: 1.5}] as const;
const values = getGPUGraphSignalFilterParameterValues(settings);
const parameterBuffer = new GPUParameterBuffer(device, {
  id: 'graph-signal-parameters',
  format: 'float32',
  length: values.length,
  values
});
graph.add(new GPUGraphSignalFilter({
  ...ports,
  filters: [{kind: 'bandPass', name: 'mid-band'}],
  parameters: parameterBuffer.importToGraph(graph)
}));
```

{/* lens:GPUGraphSignalFilter */}

{/* parameters: GPUGraphSignalFilter generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUGraphSignalFilter` parameters

Import from `@luma-contributors/analysis/gpu-network`: `GPUGraphSignalFilter`.

- Packer: `getGPUGraphSignalFilterParameterValues(settings, tolerance?)`, writes the `float32` parameter view.
  - `settings` (`readonly GPUGraphSignalFilterBandParameters[]`)
  - `tolerance` (`unknown`)

{/* /parameters */}

### `GPUGraphFourier`

Project a real vertex signal onto supplied orthonormal eigenvectors of the same weighted
undirected graph's symmetric normalized Laplacian. For weighted adjacency `W` and degree
matrix `D`, use `L = D^(-1/2) (D - W) D^(-1/2)`, as in
[GPUGraphSignalFilter](#gpugraphsignalfilter). An isolated vertex has a zero Laplacian row.
A self loop contributes once to the degree and cancels in `D - W`.

For mode `m`, the coefficient is the float32 inner product of the signal and the contiguous
basis vector beginning at `m * vertexCount`. The contributor exposes `normalization` as
`'orthonormal'` and preserves the supplied order and signs with direct Euclidean inner
products. A complete basis supports reconstruction with the same vectors. A subset
supports reconstruction of the projection onto its span. Within a repeated eigenspace,
the individual coefficients follow the supplied basis. The projection and total coefficient
energy for the entire eigenspace are invariant under rotations of its orthonormal basis.

#### `GPUGraphFourier` parameters

Import from `@luma-contributors/analysis/gpu-network`.

| Prop | Contract |
| --- | --- |
| `signal` | Packed `float32` with one finite value per vertex and magnitude at most `2^60`. |
| `basis.vectors` | Packed `float32` with one contiguous vector per mode, in signal vertex order. The caller supplies the eigenvectors and guarantees graph provenance and mutual orthogonality. |
| `basis.status` | Optional upstream producer status record. The contributor reads its packed, one-row `uint32` `complete` view. |
| `output` | Caller-owned packed views with exactly one row per mode in `coefficients`, `basisNormSquared` and `validity`, and one `uint32` row per status field. |
| `id` | Optional command prefix. Defaults to `graph-fourier`. |

The operator obtains squared basis norms by float32 reductions. A mode passes when the
float32 distance from one is at most `1e-4`. For example, the squared norm of
`Float32Array.of(1, 0.01)` rounds to `1.000100016593933` and fails the cutoff.
`basisNormSquared` reports the measured norm for passing modes independently of signal and
certificate validity. It is NaN for a failing mode. An unusable coefficient is NaN and has
`validity = 0`. A bad mode norm affects its own coefficient. A bad signal vertex or
an incomplete certificate suppresses every coefficient.

| One-row `uint32` status | Meaning |
| --- | --- |
| `complete` | One when every requested mode is usable, including when requesting a subset. |
| `invalidCount` | Number of nonfinite or out-of-range signal vertices. |
| `inputIncomplete` | One when a supplied input certificate's `complete` value differs from one. |

Contents can change on replay. The view identities and lengths and the presence of the
certificate are fixed at construction. The contributor computes coefficients with the public
luma.gl `GPUMatVec` and squared norms with a segmented sum. Results stay GPU-resident.
For `V` vertices and `K` modes, the work and dense storage are both `O(VK)` and the
largest scratch view is capped at 16 MiB.

Use 1–16,384 vertices and 1–`vertexCount` modes, with at most 4,194,304 basis elements.
The device must support 256 lanes along X and per workgroup, 3 KiB of workgroup storage
and at least six storage bindings per shader stage, or seven with an input certificate.
Device buffer size and storage binding limits also apply.

```ts
import {GPUGraphFourier, type GPUGraphFourierProps} from '@luma-contributors/analysis/gpu-network';

declare const ports: Pick<GPUGraphFourierProps, 'signal' | 'basis' | 'output'>;
graph.add(new GPUGraphFourier(ports));
```

{/* lens:GPUGraphFourier */}

### `GPUGraphCoarsening`

Builds a hierarchy of deterministic heavy-edge contractions. Supply directed CSR in
`topology.offsets` and `topology.neighbors`. For an undirected graph, supply both directions.
Optional `topology.weights` supplies one cost and matching strength per slot. Optional
`nodeWeights` supplies one mass per node. Each defaults to one. Live weights and masses can
be zero or positive normal float32 values from 2^-126 through 2^96. Slots beyond the terminal
offset and neighbors outside the node range are ignored.

Unmatched nodes propose to unmatched neighbors across reciprocal arcs. Pair strength is the
maximum affinity in either direction, including parallel slots. Ties favor the smaller neighbor
ID. Mutual proposals become disjoint pairs. Proposal rounds continue until the matching is
maximal or the target is reached. When the last round would pass the target, keep pairs in
ascending order of their larger endpoint. The smaller endpoint represents the pair. Surviving
representatives get dense IDs in increasing order. Internal arcs disappear and directed parallel
crossing arcs share a single output slot.

`targetNodeCount` is an integer from one through the original node count or a packed one-row
`uint32` view with that value for each submission. `maximumIterations` sets the number of level
slots, from 0 to 32. `maximumMatchingIterations` sets the proposal-round budget per level,
from 1 to 32 with a default of 16. Construct with exactly `maximumIterations` output levels.
On replay, the input CSR, weights, and target view contents can change while the allocated
views and iteration budgets stay fixed.

```ts
import {GPUGraphCoarsening, type GPUGraphCoarseningProps} from '@luma-contributors/analysis/gpu-network';
import type {GPUCommandGraph} from '@luma.gl/graph/api';

declare const graph: GPUCommandGraph;
declare const topology: GPUGraphCoarseningProps['topology'];
declare const output: GPUGraphCoarseningProps['output'];

graph.add(new GPUGraphCoarsening({
  topology,
  targetNodeCount: 2,
  maximumIterations: output.levels.length,
  output
}));
```

Read the prefix of `output.levels` given by `output.status.count`. Each published level
has dense directed CSR, summed crossing affinities, summed node masses, original crossing
cost extrema, intra-group diameter bounds, and a `fineToCoarse` map. Its `nodeCount` and
`edgeCount` delimit the active rows and slots. The remaining CSR offsets repeat the
terminal offset. Pass both `topology` and `nodeMask` to a mask-aware CSR consumer such as
`GPUNetworkStatistics`. Each map addresses the previous level's live rows and pads the tail
with `0xffffffff`. Compose the maps to trace an original node through multiple levels.
Unused levels have zero node and edge counts on each submission. Their array contents
are unspecified.

Each merged group is strongly connected. Directed reachability between original nodes
equals directed reachability between their groups, including a zero-edge path within one
group. The shortest quotient path weighted by `edgeMinimum` gives a lower bound on original
shortest-path cost. An upper bound sums `edgeMaximum` along any quotient path and adds
`diameterUpperBound` for every group visited, including both endpoints and a single group
for a zero-edge path. Each merge adds the two child diameter bounds and the larger
directed bridge maximum with upward rounding. Accumulate these path bounds in sufficient
precision or round outward.

Affinity sums use data-scaled fixed-point accumulation over crossing slots. For the
largest crossing addend's binary exponent `E` and the edge-slot capacity's bit length `h`,
the quantization step is `2^(E + 1 + h - 63)`. A positive addend at or below half that step
can round to zero. Node masses use an independent scale based on the largest node addend
and the node capacity. Edge costs for the path bounds and reachability follow the
original crossing slots independently of quantized affinities.

| Status view | Meaning |
| --- | --- |
| `count` | Number of published levels. |
| `iterationCount` | Number of levels that entered matching, including an unpublished attempt. |
| `converged` and `complete` | One when valid input reaches `targetNodeCount`. |
| `iterationLimitReached` | One when either budget expires before reaching the target. A level with remaining pairs after the matching limit is withheld. |
| `candidateOverflow` | One when an attempted source row has more than 256 CSR slots. Earlier published levels remain available. |
| `invalidCount` | Count of malformed offsets, invalid live edge weights, invalid node masses and invalid live targets. |

Each status field is a one-row `uint32` view. A stalled hierarchy can publish fewer levels
than the budget allows when no reciprocal pair remains. In that case `complete` and
`iterationLimitReached` are both zero. A published quotient can have a row wider than 256 slots, with
the limit checked when another contraction is attempted. The original graph supports
up to 1,048,576 nodes and 1,048,576 edge slots. Each level reserves those original capacities
and requires a distinct buffer for every output view. The device's storage, workgroup and
memory limits can lower usable capacity.

{/* lens:GPUGraphCoarsening */}

### `GPUGraphNeuralOperator`

Evaluates one message-passing layer on a caller-supplied irregular spatial graph. Let `A` be the
receiver-major adjacency after removing edges incident to masked vertices. Let `P` divide each
nonempty row of `A` by its retained weight sum and keep empty rows zero. For vertex features `X`,
the layer computes `M = (P X) W_message` and `Y = activation([X, M] W_update + updateBias)`.
The update concatenates the self channels first. A retained vertex with no retained neighbors
receives its learned self update and the bias. Each stored self edge counts once in the weighted mean.

| Prop | Layout |
| --- | --- |
| `topology.offsets` | One `uint32` per vertex plus a terminal offset. Starts at zero, is nondecreasing and ends at the stored slot count. |
| `topology.neighbors` | Sorted, unique `uint32` source vertex indices per receiver row. Directed rows and explicit self edges are supported. |
| `topology.weights` | One positive `float32` per slot in the inclusive range 2^-40 to 2^40. |
| `topology.status.complete` | Optional one-word `uint32` view. When supplied, only one admits the submission. |
| `inputChannelCount`, `messageChannelCount`, `outputChannelCount` | Input feature, message and output feature widths. Each must be an integer from 1 to 64. |
| `input` | `float32` laid out as `[vertexCount, inputChannelCount]`. |
| `mask` | Optional `uint32` per vertex. A nonzero word retains a vertex as a source and receiver. |
| `weights.message` | `float32` laid out as `[inputChannelCount, messageChannelCount]`. |
| `weights.update` | `float32` laid out as `[inputChannelCount + messageChannelCount, outputChannelCount]`. |
| `weights.updateBias` | One signed finite `float32` per output channel. |
| `activation` | `identity` by default or `relu` after the affine update. |
| `output.values` | Caller-owned `float32` laid out as `[vertexCount, outputChannelCount]`. |
| `output.validity` | Caller-owned `uint32` per vertex. One marks a usable row. |
| `output.status` | Separate one-word `uint32` views. `complete` certifies admitted topology and finite inference for all retained vertices. `inputIncomplete` reports a supplied topology certificate other than one. |

Views are packed and exactly sized. Use distinct writable buffers disjoint from the input buffers.
Any bound input contents, including the CSR, mask, matrices and bias, can change between submissions.
Rebuild the graph when channel counts, activation, view bindings or optional view presence change.

The operator accepts 1–1,048,576 vertices, up to 8,388,608 stored slots and at most 256 slots per row.
Shapes must also fit the device's buffer, storage-binding and workgroup limits and the shared
32,768-command budget. Retained features, model matrices and update bias must be finite with
absolute magnitude at most 2^32. With a conservative coefficient bound of two, absolute sums
before rounding are bounded by 2^41 for the sparse mean, 2^79 for the message and 2^118 + 2^32
for the affine update. Float32 products and sums can round or underflow. Malformed CSR, rejected
operands or a nonfinite stored intermediate suppress the whole inference. Masked rows and suppressed
results carry NaN values and zero validity.

The GPU route uses published luma.gl adaptive sparse matrix-vector multiplication for retained
neighbor means and the analysis package's shared neural matrix multiplication for the dense maps.

```ts
import type {GPUCommandGraph} from '@luma.gl/graph/api';
import {
  GPUGraphNeuralOperator,
  type GPUGraphNeuralOperatorProps
} from '@luma-contributors/analysis/gpu-network';

declare const graph: GPUCommandGraph;
declare const ports: Pick<
  GPUGraphNeuralOperatorProps,
  'topology' | 'input' | 'mask' | 'weights' | 'output'
>;

graph.add(new GPUGraphNeuralOperator({
  ...ports,
  inputChannelCount: 2,
  messageChannelCount: 3,
  outputChannelCount: 2
}));
```

{/* lens:GPUGraphNeuralOperator */}

### `GPUAdjacencyMatrix` and `GPUAdjacencyMatrixOrder`

Bins a forward `topology` into an `R x R` matrix image for a matrix view linked to a node-link view. Row-major `uint32` counts (`row * R + column`), optional fixed-point weight sums, one-row maxima for color normalization, and an optional `r32float` storage texture. The optional `order` view maps node to matrix position (a permutation computed by the caller, for example with `GPUAdjacencyMatrixOrder` or `computeAdjacencyMatrixOrder`; identity by default). Per-frame zoom is a four-word window `[rowStart, rowEnd, colStart, colEnd)` in matrix positions, the `parameters` view (`getGPUAdjacencyMatrixParameterValues`); position `p` lands in bin `floor((p - start) * R / (end - start))` and positions outside the window are dropped, so panning and zooming never recompile.

```ts
import {GPUAdjacencyMatrix, getGPUAdjacencyMatrixParameterValues}
  from '@luma-contributors/analysis/gpu-network';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';

// Supply graph-local topology/order and distinct caller-owned counts, sums and maxima.
declare const inputs: Omit<ConstructorParameters<typeof GPUAdjacencyMatrix>[0], 'parameters' | 'resolution'>;
const windowParameters = new GPUParameterBuffer(device, {id: 'matrix-window', format: 'uint32', length: 4,
  values: getGPUAdjacencyMatrixParameterValues(
    {rowStart: 0, rowEnd: 500, colStart: 0, colEnd: 500, resolution: 64})});
graph.add(new GPUAdjacencyMatrix({...inputs, resolution: 64,
  parameters: windowParameters.importToGraph(graph)}));
```

Requesting `weightSums`, `maximumWeightSum` or a weight-sum texture requires topology weights;
A maximum or weighted texture can omit public `weightSums`: the contributor then shares one
transient weighted-bin view. Count-only adjacency accepts unweighted CSR. Extent-only `GPUNetworkAnalyticsColumns` normalization requests still perform the extent
reduction even when no normalized column is requested.

Undirected graphs follow the convention that the CSR lists both directions, so each slot is written once and the matrix is symmetric; pass `mirrorSlots: true` for an edge-list CSR that lists each edge once and each slot is also written transposed (self-loops once). Directed: row = source. Masks follow the `GPUNetworkStatistics` liveness rule. Counts are exact `u32` atomics. Weight sums are fixed-point `u32` atomics of `round(weight * weightScale)` (default scale 1024), so results are bit-identical regardless of thread order; the cost is half a step of quantization per edge and wraparound at 2^32. `GPUAdjacencyMatrixOrder` builds `order` from a `uint32` group label and an optional tie key with two stable `GPUSort` passes and matches `computeAdjacencyMatrixOrder` exactly.

#### `GPUAdjacencyMatrix`

Bin directed road connections into a small adjacency matrix of edge counts, in a chosen node order.

::lens{scenario=gpu-network.adjacency-matrix rung=result caption="Look along the diagonal of the 8-by-8 matrix; the busiest cell contains 306 directed edges."}

{/* parameters: GPUAdjacencyMatrix generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

##### `GPUAdjacencyMatrix` parameters

Import from `@luma-contributors/analysis/gpu-network`: `GPUAdjacencyMatrix`.

- Packer: `getGPUAdjacencyMatrixParameterValues(settings)`, writes `GPU_ADJACENCY_MATRIX_PARAMETER_LENGTH` (4) `uint32` values.

Parameter-buffer settings packed by `getGPUAdjacencyMatrixParameterValues`:

| Field | Type | Description |
|---|---|---|
| `rowStart` | `number` | First row position. |
| `rowEnd` | `number` | One past the last row position. |
| `colStart` | `number` | First column position. |
| `colEnd` | `number` | One past the last column position. |
| `resolution` | `number` | Matrix resolution `R` of the `GPUAdjacencyMatrix`, used to bound the window extents. |

{/* /parameters */}

#### How it computes

{/* lens:GPUAdjacencyMatrix */}

::lens{scenario=gpu-network.adjacency-matrix rung=datum bind=page datum=9 caption="Inspect this diagonal matrix cell: it contains 254 directed edges."}

::lens{scenario=gpu-network.adjacency-matrix rung=formula}

::lens{scenario=gpu-network.adjacency-matrix rung=kernel}

::lens{scenario=gpu-network.adjacency-matrix rung=graph}

#### `GPUAdjacencyMatrixOrder`

Sort intersections by group label into a stable node-to-matrix-position permutation.

::lens{scenario=gpu-network.adjacency-matrix-order rung=result caption="Compare 12 shown intersections with their matrix positions, sorted by group then node id."}

#### How it computes

{/* lens:GPUAdjacencyMatrixOrder */}

::lens{scenario=gpu-network.adjacency-matrix-order rung=datum bind=page datum=648 caption="Inspect this intersection: group 4 places it at matrix position 590."}

::lens{scenario=gpu-network.adjacency-matrix-order rung=kernel}

::lens{scenario=gpu-network.adjacency-matrix-order rung=graph}

### `GPUNetworkSnapping`, `GPUNetworkCostMatrix`, and `GPUNetworkAccessibility`

For `GPUNetworkSnapping.maximumSnapDistance`, no warning is possible because the distance is a GPU view; see [Precision of longitude/latitude positions](../gpu-spatial-analysis/concepts.md#precision-of-longitudelatitude-positions).

Accessibility over the same directed CSR road network as `GPUNetworkReachability`, in three steps.

- `GPUNetworkSnapping` snaps planar points (origins, facilities, opportunities) to the nearest
  network edge of a `topology` with `nodePositions` (edge costs are `topology.weights`, or the
  edge length when the topology has no weights). For each point it
  outputs the edge row (ties go to the smallest row, so a point on a node takes the smallest
  incident edge), the fraction along the edge, the snap distance, the snapped position, and the
  two start costs: `fraction * edgeCost` to the edge source and `(1 - fraction) * edgeCost` to the
  target, all in `output`. `output.startNodes` / `output.startCosts` (two rows per point) feed a
  search directly. `startDirection` picks which endpoints count: `'both'` for undirected
  networks, `'forward'` for a point that leaves along a one-way edge, `'reverse'` for a point that
  a one-way edge arrives at. For a reverse OD matrix use `startDirection: 'reverse'` on the
  original roads and search the transpose. The default `'both'` assumes both endpoint journeys
  are legal with the same edge cost; use it only when that assumption holds. Without `candidateCapacity`, every point scans every edge, which is
  exact. With it, candidates come from `GPUNearestFeatureJoin` over the edge segments within a
  per-frame `maximumSnapDistance`, and the required `output.status.overflow` reports when capacity runs out. With `candidateCapacity`,
  `getGPUNetworkSnappingMaximumCandidateEdgeCount(device)` reports the edge limit for one BVH bounds
  binding. The BVH rounds the edge count up to a power-of-two leaf capacity. A 128 MiB or 192 MiB
  binding supports up to 8,388,608 edges. Great-circle snapping also requires its packed node and
  query traversal table to fit in one binding. With
  `spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}` points and nodes
  are degrees: the closest point of an edge is found in the point's local equirectangular frame
  (longitudes wrapped at +-180), and snap distances, `maximumSnapDistance` and default edge costs are
  in the context's length unit (meters or kilometers). Edges should be road-length. With `candidateCapacity` the context is passed to
  `GPUNearestFeatureJoin`, whose great-circle search ignores the capacity. Edge rows past
  `offsets[nodeCount]` (a CSR shorter than `neighbors`) are not part of the network:
  every edge-source row is cleared before the expansion, so no stale row becomes a phantom edge.
- `GPUNetworkCostMatrix` computes a bounded many-to-all cost matrix: one shortest-path search per
  row, from that row's starts (`startRows`, or `startsPerRow: 2` for snapped points) to every node.
  It batches `laneCount` rows (default `recommendLaneCount()`: about 1M expanded nodes per batch,
  at least 32 lanes, within 128 MB of scratch, at most `rowCount`, rounded down to make
  `laneCount * nodeCount` a multiple of 64 when there are several batches) into one `GPUNetworkReachability` over a lane-expanded
  copy of the CSR. Lane `l`, node `u` becomes node `l * nodeCount + u`, so the frontier rounds,
  hop chaining, per-frame `costLimit`, and convergence flag serve all lanes at once. The matrix is
  bit-identical for every `laneCount`. Every batch runs at the full lane count (a short last batch
  masks its lanes) on 64-element-aligned sub-views, so all batches share one set of pipelines. A
  batch whose block of `costs` is not 256-byte aligned searches into a scratch block and is copied.
  `targetNodes` (a compile-time length `targetCount`, per-frame node IDs) makes `output.costs` the
  compact `[rowCount x targetCount]` matrix: column `t` is the cost to `targetNodes[t]`, `+Infinity`
  when unreached or out of range, bit-identical to that column of the dense matrix. Each batch
  searches into one `laneCount * nodeCount` scratch block and a gather kernel writes its rows, so
  memory is that block plus `rowCount * targetCount` instead of `rowCount * nodeCount`; lower
  `laneCount` to shrink the scratch block. `columnCount` reports the column count.
  Compile cost: every round of every batch is an unrolled command node. The exact count is the
  read-only property `estimatedCommandNodeCount`, and the constructor throws above 32,768 (for
  example 600 one-lane batches at the default 64 rounds); raise `laneCount` or lower `maximumIterations`.
  Rows set the number of searches, so put the smaller side on
  rows. To score every node, put opportunities or facilities on rows and search the reverse CSR
  (an undirected network can reuse its CSR).
  The CPU cost-matrix function and operation search to completion when `maximumIterations` is
  omitted. An explicit value bounds each row to `maximumIterations` rounds, chaining up to
  `localIterations` hops per 256-entry chunk (`localIterations` defaults to 16). A local queue
  holds 256 discoveries; overflow waits for the next round on both backends. GPU workgroup
  ordering can change partial labels with competing discoveries. `output.status.converged` is 1 only after every row's frontier empties;
  `iterationLimitReached` is its complement. Either optional scalar can be requested alone.
  The matrix CPU default uses float64 path additions before output rounding; the cost-table
  CPU default rounds each addition to float32. Set CPU `costPrecision` explicitly to select
  either arithmetic in both forms; GPU operation forms accept only `'float32-per-edge'`. See the [explicit CPU precision fixture](#gpunetworkpathextraction)
  for the same inclusive `0.5` cutoff under both precisions and the preserved reachability default.
  Precision changes cutoff membership, not the cost unit of the supplied weights.
  For sparse cost tables with explicit float64 routing, a finite path cost that cannot be stored
  as finite float32 is omitted from the sparse CSR and clears `complete`. `requiredCount` counts representable entries;
  `converged` and final-capacity `overflow` retain their independent meanings. Reducing cost units
  can restore representability.
  Both operation backends and the GPU contributor validate `maximumIterations` in 1–1024 and
  `localIterations` in 1–64 at construction; the CPU function uses the same limits.
  CPU and GPU operations capture graph-value names, nested status and budgets at construction;
  later caller mutations do not change lowering, and getter-backed status is read once.
- `GPUNetworkAccessibility` scores a retained matrix with per-frame parameters
  (`getGPUNetworkAccessibilityParameterValues`: threshold, decay `'none' | 'exponential' | 'power'`,
  beta, minimum cost for power decay). It outputs cumulative opportunities within the threshold,
  gravity accessibility, and the two- or three-step floating catchment area (`catchment`: `method`
  `'2sfca'` (default) or `'3sfca'`, supply on rows, demand per node, per-facility ratios, and
  per-node accessibility, with the decay applied inside each catchment). The catchment composes
  `GPUNetworkCostWeights` (the matrix as facility weights and their transpose, `rowCount x nodeCount`
  transient slots each) with `GPUCatchmentAccessibility`, the one floating catchment kernel; for a
  large matrix build sparser weights and run the two directly. `orientation: 'origin-rows'` scores a
  forward matrix whose rows are origins.
  Per-node sums gather rows in ascending order. Per-row sums use one workgroup and a fixed tree.
  Neither uses float atomics, so results are bitwise reproducible. Non-finite opportunity, supply or
  demand weights are missing values and are skipped. For exponential or power decay, supply an
  explicit finite nonnegative `beta`, including `beta: 0` when constant weights are intended.
  The power-decay `minimumCost` must encode as a positive finite float32 (default 1).

Encode the matrix graph when the network or the opportunity set changes. Encode the scoring graph
every frame: threshold, decay, and beta changes never re-run a search. The threshold must not
exceed the fixed horizon the retained matrix was built with. Keep that horizon unchanged while
reusing the allocation; changing a live request without rebuilding cannot extend the certificate.
The example deliberately uses ordinary CSR and exact snapping. For indexed snapping require its
overflow word to be zero as well. For noded input require both source build completeness and
routing convergence (see noding below); a search fixpoint alone does not certify those inputs.

```ts
import {GPUNetworkSnapping, GPUNetworkCostMatrix, GPUNetworkAccessibility, getGPUNetworkAccessibilityParameterValues}
  from '@luma-contributors/analysis/gpu-network';
import {GPUParameterBuffer, type GPUNetworkTopology} from '@luma-contributors/analysis/analysis-core';
import type {GPUGraphDataView as GraphDataView, GPUCommandGraph} from '@luma.gl/graph/api';

// Two graphs on the same device/queue. Inputs are ordinary CSR: all declared rows are real vertices.
// Upload prepareNetwork.forward and prepareNetwork.reverse independently into buildGraph.
declare const buildGraph: GPUCommandGraph;
declare const scoreGraph: GPUCommandGraph;
declare const originalTopology: GPUNetworkTopology & {nodePositions: GraphDataView<'float32x2'>};
declare const reverseTopology: GPUNetworkTopology; // exact transpose, same vertex-row space and edge costs
declare const facilityPositions: GraphDataView<'float32x2'>; // buildGraph view, one row per facility
declare const facilityOpportunities: GraphDataView<'float32'>; // scoreGraph view, same facility order
const facilityCount = facilityPositions.length;
const nodeCount = originalTopology.offsets.length - 1;
const startNodesStorage = new GPUParameterBuffer(device, {id: 'facility-endpoints', format: 'uint32', length: 2 * facilityCount});
const startCostsStorage = new GPUParameterBuffer(device, {id: 'facility-endpoint-costs', format: 'float32', length: 2 * facilityCount});
const snappedEdgesStorage = new GPUParameterBuffer(device, {id: 'facility-snapped-edges', format: 'uint32', length: facilityCount});
const startNodes = startNodesStorage.importToGraph(buildGraph);
const startCosts = startCostsStorage.importToGraph(buildGraph);
// startNodes are ROAD ENDPOINT rows, two slots grouped per facility; NONE marks excluded endpoints.
const matrixStorage = new GPUParameterBuffer(device, {id: 'retained-costs', format: 'float32', length: facilityCount * nodeCount});
const matrixConvergedStorage = new GPUParameterBuffer(device, {id: 'retained-converged', format: 'uint32', length: 1});
const buildHorizonSeconds = 1800; // fixed build horizon for this retained matrix
const fixedHorizonStorage = new GPUParameterBuffer(device, {id: 'retained-horizon', format: 'float32', length: 1,
  values: Float32Array.of(buildHorizonSeconds)});
// Exact snapping: no candidateCapacity, candidate clipping or noded-capacity inputs in this example.
// On one-way 0→1 of cost 6, a facility exactly at 1 must seed 1 at zero as well as 0 at 6.
buildGraph.add(new GPUNetworkSnapping({topology: originalTopology, positions: facilityPositions,
  startDirection: 'reverse', intersectionAware: true, output: {startNodes, startCosts,
    snappedEdges: snappedEdgesStorage.importToGraph(buildGraph)}}));
buildGraph.add(new GPUNetworkCostMatrix({topology: reverseTopology, startNodes, startCosts,
  startsPerRow: 2, direction: 'target-to-start', costLimit: fixedHorizonStorage.importToGraph(buildGraph),
  output: {costs: matrixStorage.importToGraph(buildGraph),
    status: {converged: matrixConvergedStorage.importToGraph(buildGraph)}}}));

// The SAME allocations get new logical imports in scoreGraph; never reuse buildGraph views there.
const scoring = new GPUParameterBuffer(device, {id: 'accessibility', format: 'float32', length: 4,
  values: getGPUNetworkAccessibilityParameterValues({threshold: 1800, decay: 'exponential', beta: 0.002})});
const cumulative = new GPUParameterBuffer(device, {id: 'cumulative', format: 'float32', length: nodeCount});
const gravity = new GPUParameterBuffer(device, {id: 'gravity', format: 'float32', length: nodeCount});
const scoresComplete = new GPUParameterBuffer(device, {id: 'scores-complete', format: 'uint32', length: 1});
scoreGraph.add(new GPUNetworkAccessibility({costs: matrixStorage.importToGraph(scoreGraph),
  opportunityWeights: facilityOpportunities, parameters: scoring.importToGraph(scoreGraph),
  cumulative: cumulative.importToGraph(scoreGraph), gravity: gravity.importToGraph(scoreGraph),
  costsComplete: matrixConvergedStorage.importToGraph(scoreGraph),
  costLimit: fixedHorizonStorage.importToGraph(scoreGraph), status: {complete: scoresComplete.importToGraph(scoreGraph)}}));
// First submit/await buildGraph, then scoreGraph. A beta change rewrites scoring and runs scoreGraph only.
// NEVER rewrite fixedHorizonStorage while reusing costs. For a different horizon, rebuild and await
// the matrix before scoring. A live request view is not a retained matrix's build certificate.
async function requireCompleteScores() {
  const bytes = await scoresComplete.buffer.readAsync(); // after scoreGraph submission
  if (bytes.byteLength < 4) throw new Error('Missing accessibility certificate');
  const complete = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getUint32(0, true);
  if (complete === 0) throw new Error('Withhold incumbent accessibility scores and ratios');
}
```

#### `GPUNetworkSnapping`

Project point locations onto the nearest road edges and return edge rows, fractions, distances and search start costs.

Without `candidateCapacity` every point scans every edge, which is exact and needs no radius, so the contributor refuses `positions` times edges above `GPU_NETWORK_SNAPPING_MAXIMUM_UNINDEXED_WORK` (2^27). Above it, pass `candidateCapacity`, `maximumSnapDistance` and `output.status.overflow` to find candidate edges through a BVH; both paths return the same edges, with ties going to the smallest edge row. `maximumUnindexedWork` (default the same constant) raises the limit for a contributor that embeds the snapping and must keep accepting configurations it accepted before the limit existed; the network K function does, so its events times edges is not capped by this limit. The drive-time catchment recipe forwards its own `candidateCapacity` and so meets the limit when it is not given.

::lens{scenario=gpu-network.network-snapping rung=result caption="Compare 19 facility snaps; the longest moves about 95.8 metres onto its nearest road."}

#### How it computes

{/* lens:GPUNetworkSnapping */}

::lens{scenario=gpu-network.network-snapping rung=datum bind=page datum=3 caption="Inspect this facility: it snaps about 8.47 metres to edge 49."}

::lens{scenario=gpu-network.network-snapping rung=formula}

::lens{scenario=gpu-network.network-snapping rung=kernel}

::lens{scenario=gpu-network.network-snapping rung=graph}

##### Float64 nearest segment

Import `computeNearestSegmentOnCPU` from `@luma-contributors/analysis/gpu-network`. Call
`computeNearestSegmentOnCPU(segments, point, maximumDistance, seed?)` with original Float64 XY
coordinates in one projected frame. Supply one closed segment per adjacent pair of polyline
vertices. Each segment carries its `edgeIndex`, its ending vertex index `endIndex`, and its
`start` and `end` positions. An optional seed must belong to the supplied iterable.

A hit returns the caller's original segment, its local fraction from `start`, and its distance
in frame units. A miss returns `null`. The radius is inclusive and `Infinity` allows an
unbounded lookup. At zero radius the point must be exactly collinear and inside the closed
segment bounds. A zero-length segment has fraction zero. Equal distances select the lowest edge
index, then the lowest ending vertex index. Nonfinite queries and negative or NaN radii produce
a miss. Nonfinite segments are skipped.

The search checks segment bounds in linear time per query with constant scratch. Overlapping
error bounds trigger exact squared-distance comparisons on the binary64 coordinates for radius
and candidate order. Near determinant cancellation the projection also recovers the distance
from the exact squared distance. Use a frame where coordinate differences, interior projection
dot products and determinants remain finite. An unrepresentable interior projection or distance
disqualifies that segment. For example, the interior dot product overflows for a diagonal from
`(0, 0)` to `(1e308, 1e308)` queried at `(9e307, 9e307)`.

`getCPUNearestSegmentProjection(point, segment)` returns the local fraction and distance for a
known segment. `getCPUNearestSegmentLowerBound(segment, point)` provides the bounding-box filter
and returns a nonpositive bound inside the box. This is a standalone host API. The caller owns the
coordinate frame, source-coordinate interpolation and conversion to whole-edge fractions.

#### `GPUNetworkCostMatrix`

Compute row-major travel costs from snapped facility starts to every road intersection or to selected target nodes.

Supply exactly one network input. Use `topology` for an exact-size CSR or pass
`nodedTopology: noding.outputTopology` with the noded CSR, its live node count and source build
evidence. The noded form requires `output.status.sourceComplete`.

`+Infinity` in `costs` can mean an unreachable node, a cost above `costLimit`, an out-of-range
`targetNodes` row, or an unfinished search (which can also leave finite overestimates). Either
`status.converged = 0` or the independently requestable `status.iterationLimitReached = 1` diagnoses
matrix-wide round exhaustion; neither identifies the cause of an individual infinite entry.
For ordinary CSR, pass `converged` to consumers as `costsComplete`, or invert
`iterationLimitReached` first (`1 - flag`). A noded search also needs its source build certificate:
require the conjunction of `converged` and `sourceComplete`, or use the public adapter below,
which combines them on-device. Convergence over incomplete topology alone cannot certify a score.

The borrowed `result` handle retains `values`, `rowCount`, `columnCount`, `startNodes`,
`startRows`/`startsPerRow`, `targetNodes`, `direction`, convergence, source completeness and horizon.
Rows index start groups; columns index `targetNodes` in supplied order, or vertex rows when
omitted. Set `direction: 'target-to-start'` for reverse-CSR searches whose physical trip is from
a column to a start; `'start-to-target'` is the default. Transposing storage exchanges axes,
not the physical trip direction. No buffer ownership transfers.

If requested on the producer, `result.iterationLimitReached` retains the same one-word view
even when `converged` is omitted.


For demand-to-facility trips on a forward CSR, put demand starts on rows and facility targets
on columns. This public adapter transposes **storage** to facility rows for catchment scoring;
it does not reverse a physical trip. The borrowed `matrix.result` keeps its original axis maps,
direction, producer horizon and convergence. Noded source evidence, when present, is combined
with convergence on the GPU. Always read the separate score certificate after submission.
CPU matrix operations currently reject GPU `nodedTopology` and `output.status.sourceComplete`
metadata; use the GPU operation for that handoff.

```ts
import {GPUNetworkCostMatrix, addNetworkCatchmentAdapter,
  getGPUNetworkAccessibilityParameterValues} from '@luma-contributors/analysis/gpu-network';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import type {Device} from '@luma.gl/core';
import type {GPUCommandGraph} from '@luma.gl/graph/api';

declare const device: Device;
declare const graph: GPUCommandGraph; // all imports and outputs below belong to this graph
function integers(id: string, values: Uint32Array) {
  return new GPUParameterBuffer(device, {id, format: 'uint32', length: values.length, values});
}
function floats(id: string, values: Float32Array) {
  return new GPUParameterBuffer(device, {id, format: 'float32', length: values.length, values});
}
// Directed roads: demand 0 -> facilities 2/3 costs 3/10; demand 1 -> 2/3 costs 1/1.
const matrixCosts = floats('directed-costs', new Float32Array(4));
const searchComplete = integers('directed-converged', Uint32Array.of(0));
const producerHorizon = floats('directed-horizon', Float32Array.of(10));
const matrix = new GPUNetworkCostMatrix({id: 'directed-matrix', topology: {
  offsets: integers('directed-offsets', Uint32Array.of(0, 2, 4, 4, 4)).importToGraph(graph),
  neighbors: integers('directed-neighbors', Uint32Array.of(2, 3, 2, 3)).importToGraph(graph),
  weights: floats('directed-weights', Float32Array.of(3, 10, 1, 1)).importToGraph(graph)},
  startNodes: integers('directed-starts', Uint32Array.of(0, 1)).importToGraph(graph),
  targetNodes: integers('directed-targets', Uint32Array.of(2, 3)).importToGraph(graph),
  direction: 'start-to-target', costLimit: producerHorizon.importToGraph(graph),
  output: {costs: matrixCosts.importToGraph(graph),
    status: {converged: searchComplete.importToGraph(graph)}}});
graph.add(matrix);
const scoreComplete = integers('directed-score-complete', Uint32Array.of(0));
const scores = floats('directed-scores', new Float32Array(2)); // demand-row domain
const parameters = floats('directed-scoring',
  getGPUNetworkAccessibilityParameterValues({threshold: 3})); // same cost unit; within horizon 10
addNetworkCatchmentAdapter(graph, {id: 'directed-catchment', matrix: matrix.result,
  facilityAxis: 'columns', trips: 'demand-to-facility',
  supply: floats('directed-supply', Float32Array.of(1, 1)).importToGraph(graph),
  demand: floats('directed-demand', Float32Array.of(1, 1)).importToGraph(graph),
  parameters: parameters.importToGraph(graph), output: scores.importToGraph(graph),
  complete: scoreComplete.importToGraph(graph)});
// Submit/await graph using the application's graph runner before calling this function.
async function requireDirectedScoresComplete() {
  const bytes = await scoreComplete.buffer.readAsync();
  if (bytes.byteLength !== 4 ||
      new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getUint32(0, true) === 0) {
    throw new Error('Withhold directed catchment scores');
  }
  const scoreBytes = await scores.buffer.readAsync();
  if (scoreBytes.byteLength !== 8) throw new Error('Require exactly two demand scores');
  const values = new DataView(scoreBytes.buffer, scoreBytes.byteOffset, scoreBytes.byteLength);
  if (values.getFloat32(0, true) !== 0.5 || values.getFloat32(4, true) !== 1.5) {
    throw new Error('Expected demand scores [0.5, 1.5]; verify the facility-axis transpose');
  }
}
```

The corresponding demand-major matrix is `[3, 10, 1, 1]`. For a one-facility p-median
allocation on these same directed trips, facility 0 (network node 2) has objective `3 + 1 = 4`,
while facility 1 (node 3) has `10 + 1 = 11`: the selected facility mask is `[1, 0]` and the
objective is 4. With the example's finite producer horizon 10, this allocation answer is an
**incumbent**: p-median needs unbounded cost coverage for a complete certificate, even when
all these particular costs fit. Rebuild with an unbounded producer horizon (`costLimit` omitted
or a fixed positive `Infinity` horizon) and retain source/search evidence for a certified
allocation; do not relabel a retained finite horizon as unbounded.

At the catchment scoring threshold 3, facility 0 serves both unit-demand rows, so its ratio is
`1 / 2`; facility 1 serves only demand 1, so its ratio is `1 / 1`. Demand scores are therefore
`[0.5, 1.5]`. Skipping the required storage transpose gives `[1.5, 0.5]`, which the checked
score readback rejects. Transposing storage must preserve the original directed trips.

::lens{scenario=gpu-network.network-cost-matrix rung=result caption="Read the first facility row: travel times to 1,199 intersections, reaching about 381.3 seconds."}

#### How it computes

{/* lens:GPUNetworkCostMatrix */}

::lens{scenario=gpu-network.network-cost-matrix rung=datum bind=page datum=648 caption="Inspect this intersection: travel time from the first facility is about 277.8 seconds."}

::lens{scenario=gpu-network.network-cost-matrix rung=kernel}

::lens{scenario=gpu-network.network-cost-matrix rung=graph}

#### `GPULinkClosureCriticality`

Import `GPULinkClosureCriticality` from `@luma-contributors/analysis/gpu-network`. Supply packed,
exact-size directed CSR, one uint32 vertex per origin row and destination column, and nonnegative
float32 demand in origin-major order. Each candidate's `edgeRow` is a one-word uint32 buffer
containing the CSR slot to close. Each candidate starts from the original weights. Parallel links
keep their own slots. Roads represented by several directed slots require a multi-edge intervention.

Supply a caller-owned `baseline.costs` matrix with the same inputs and OD order, zero additional
closures, and an unbounded travel horizon. The baseline must use the same device float32
arithmetic, rounding after each edge relaxation. A complete `GPUNetworkCostMatrix` run on that
device provides this baseline. Encode impassable weights as `-1` and normalize signed zero
to zero for the baseline run. Set the scalar uint32 `baseline.complete` to 1 only for a complete
baseline. Refresh both buffers when shared routing inputs change. The closure model treats
negative and nonfinite weights as impassable. A positive finite weight above the supported bound
is also treated as impassable and invalidates the comparison.

| Per-candidate output | Contents |
| --- | --- |
| `costs` | Float32 origin-major route labels. On an exhausted search, finite labels are provisional and positive infinity marks pairs the search has yet to reach. |
| `reachableDemandDelta` | Float32 scenario reachable demand minus baseline reachable demand. A demand loss is negative. |
| `finiteCostDelta` | Float32 sum of scenario minus baseline costs over pairs finite in both matrices, including pairs with zero demand. |
| `newlyDisconnectedPairs` | Uint32 count of baseline-reachable pairs that the closure makes unreachable, including pairs with zero demand. |
| `status.complete` | Uint32 word. A value of 1 certifies the three aggregate metrics and includes the finite-cost delta in the ensemble fold. |
| `status.inputIncomplete` | Uint32 word. A value of 1 indicates that `baseline.complete` differs from 1. |
| `status.converged` | Uint32 word. A value of 1 indicates that scenario routing reached its float32 fixpoint. |
| `status.iterationLimitReached` | Uint32 word. A value of 1 indicates that the scenario exhausted its round budget before convergence. |
| `status.invalidCount` | Uint32 count of invalid OD rows, an out-of-range candidate slot and oversized passable weights. |

Check `status.complete` before interpreting the aggregates. An uncertified candidate writes
NaN deltas and zero to the disconnected-pair counter. Its route labels remain available for
inspection. For valid converged routing, positive infinity marks unreachable pairs.

Supply 1–128 candidates and positive declared counts. Each of the edge count, the expanded vertex
count (`originCount * topology.nodeCount`) and the OD pair count (`originCount * targetCount`) is
limited to 1,048,576. Use 1–1,024 routing rounds (default 64) with 1–64 local iterations (default
16). Passable costs lie in `[0, 2 ** 80]`. Finite OD costs and demand per pair lie in
`[0, 2 ** 100]`. The device storage and allocation limits and the 32,768-command budget also apply.

Buffers contain packed prefixes from byte zero. Keep outputs and writable fold storage disjoint
from inputs and one another under the `GPUScenarioEnsemble` rules. Supply storage and copy-source
usage on `finiteCostDelta` and `status.complete`, plus a one-word uint32 `seed` for the
deterministic model. Size the one-cell fold with `getGPUEnsembleFoldStateLengths` and pack
`fold.parameters` using the same configuration with `maximumIterations: candidates.length`.
The fold summarizes certified finite-cost deltas only. Use up to 64 histogram bins and 16
thresholds, and configure histogram and moment coverage for the expected finite deltas.

Use `graph.add(contributor)` or `contributor.submit()`. Counts, budgets, buffer identities,
candidate membership and fold layout are fixed at construction. Rewrite the edge-slot words to
reorder closures on replay. Release compiled graphs before destroying the contributor and the
caller-owned buffers.

The original fixtures include bridge, parallel and irrelevant links, a float32 edge-by-edge
CPU Dijkstra oracle, and a standalone NetworkX MultiDiGraph checker for the exact-cost cases.

{/* lens:GPULinkClosureCriticality */}

{/* parameters: GPULinkClosureCriticality generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

##### `GPULinkClosureCriticality` parameters

Import from `@luma-contributors/analysis/gpu-network`: `GPULinkClosureCriticality`.

- Packer: `getGPUEnsembleFoldParameterValues(configuration, settings)`, writes the `uint32` parameter view.
  - Import `getGPUEnsembleFoldParameterValues` from `@luma-contributors/analysis/dataframe-analysis`.
  - Input port: `fold.parameters`.
  - `configuration` (`GPUEnsembleFoldConfiguration`)

Parameter-buffer settings packed by `getGPUEnsembleFoldParameterValues`:

| Field | Type | Description |
|---|---|---|
| `histogramRange` | `readonly [minimum: number, maximum: number]` | Inclusive histogram range, with endpoints rounded to float32. |
| `momentUnitExponent` | `number` | Moment quantization unit is 2^momentUnitExponent. |
| `momentOrigin` (optional) | `number` | Float32 center of the moment coverage, default zero. Independent of the histogram. |
| `thresholds` (optional) | `readonly GPUEnsembleFoldThreshold[]` | Exactly configuration.thresholdCount named predicates, in output order. |

{/* /parameters */}

#### `GPUNetworkAccessibility`

Reduce a facility-by-node cost matrix and opportunity weights into cumulative, gravity or floating-catchment accessibility scores.

Optional `costsComplete` (the matrix `status.converged`) and `costLimit` (the matrix horizon view)
drive `status.complete`. On the exact-snapping, ordinary-CSR route above, matrix convergence
is the complete input certificate. With other input producers, certify their loss separately or
combine their source completion with search convergence before passing `costsComplete`.
It is 1 only when the search is complete and the scoring threshold fits
within that horizon; requesting `status.complete` requires `costsComplete`. With this public
certificate, cumulative, gravity, catchment accessibility and supply-to-demand ratios retain
incumbents when it is zero: withhold every dependent score until the certificate is nonzero.
Without a public certificate, supplied convergence/horizon loss suppresses all those outputs with NaN.
A NaN horizon disables the producer cutoff but fails the consumer threshold comparison, so cannot
certify scores. Positive infinity is an unbounded horizon.

Keep matrix costs, producer horizon, consumer threshold and power-decay floor in the same cost
unit. For seconds → minutes divide all four by 60; multiply exponential beta by 60 (inverse cost
units), and rescale any power-decay outputs as required by their cost exponent. Physical snapping
distance remains a separate length unit.


Selecting `'exponential'` or `'power'` requires an explicit finite nonnegative `beta` in both
network accessibility and cost-weights settings. Explicit zero is valid and deliberately gives
constant weights. Omitting decay keeps the binary `'none'` default; it needs no rate. Exponential
beta has inverse cost units; power beta is a dimensionless exponent. These calls all use seconds
for their cutoff (and the default power floor is 1 second):

```ts
import {getGPUNetworkAccessibilityParameterValues, getGPUNetworkCostWeightsParameterValues}
  from '@luma-contributors/analysis/gpu-network';

const exponential = getGPUNetworkAccessibilityParameterValues({threshold: 1800,
  decay: 'exponential', beta: 0.002}); // inverse seconds
const power = getGPUNetworkCostWeightsParameterValues({costLimit: 1800,
  decay: 'power', beta: 1, minimumCost: 1});
const zeroRate = getGPUNetworkAccessibilityParameterValues({threshold: 1800,
  decay: 'exponential', beta: 0}); // valid: weight 1 for every reached in-cutoff cost
const binary = getGPUNetworkCostWeightsParameterValues({costLimit: 1800}); // no rate needed
```

::lens{scenario=gpu-network.network-accessibility rung=result caption="Find the highest gravity access score, about 2.373, among intersections near the facilities."}

{/* parameters: GPUNetworkAccessibility generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

##### `GPUNetworkAccessibility` parameters

Import from `@luma-contributors/analysis/gpu-network`: `GPUNetworkAccessibility`.

- Packer: `getGPUNetworkAccessibilityParameterValues(settings)`, writes `GPU_NETWORK_ACCESSIBILITY_PARAMETER_LENGTH` (4) `float32` values.
- Packer: `getGPUNetworkAccessibilityParameterValues(settings)`, writes `GPU_NETWORK_ACCESSIBILITY_PARAMETER_LENGTH` (4) `float32` values.

Parameter-buffer settings packed by `getGPUNetworkAccessibilityParameterValues(settings)` for `{ threshold: number; minimumCost?: number | undefined; } & { decay?: "none" | undefined; beta?: number | undefined; }`:

| Field | Type | Description |
|---|---|---|
| `threshold` | `number` | Cost cutoff: only matrix entries with a finite cost `<= threshold` contribute. `Infinity` keeps every reached entry. Must not exceed the `costLimit` the matrix was built with. |
| `minimumCost` (optional) | `number` | Floor of the `'power'` decay. Must encode as a positive finite float32. Defaults to 1. |
| `decay` (optional) | `'none'` | - |
| `beta` (optional) | `number` | - |

Parameter-buffer settings packed by `getGPUNetworkAccessibilityParameterValues(settings)` for `{ threshold: number; minimumCost?: number | undefined; } & { decay: GPUNetworkAccessibilityDecay; beta: number; }`:

| Field | Type | Description |
|---|---|---|
| `threshold` | `number` | Cost cutoff: only matrix entries with a finite cost `<= threshold` contribute. `Infinity` keeps every reached entry. Must not exceed the `costLimit` the matrix was built with. |
| `minimumCost` (optional) | `number` | Floor of the `'power'` decay. Must encode as a positive finite float32. Defaults to 1. |
| `decay` | `GPUNetworkAccessibilityDecay` | Decay applied to gravity and catchment scoring. Exponential and power require beta. |
| `beta` | `number` | Finite nonnegative rate, also finite after float32 conversion, in inverse cost units (exponential) or exponent (power). Zero explicitly selects constant weights. |

{/* /parameters */}

#### How it computes

{/* lens:GPUNetworkAccessibility */}

::lens{scenario=gpu-network.network-accessibility rung=datum bind=page datum=318 caption="Inspect this intersection: its gravity score is about 2.110."}

::lens{scenario=gpu-network.network-accessibility rung=formula}

::lens{scenario=gpu-network.network-accessibility rung=kernel}

::lens{scenario=gpu-network.network-accessibility rung=graph}

### `GPUNetworkStopTour`

Order the stops of a directed, compact cost matrix with a fixed start and end. Add the
matrix and then the tour to the same command graph and pass `matrix.result`. The matrix
must have one start per row, no `startRows` and matching `startNodes` and `targetNodes` in
stop-row order. Row zero is the start and the final row is the end. Separate application
stops can share a CSR node. A reverse-CSR matrix marked `'target-to-start'` is read in
transposed order to preserve the physical direction of each leg.

Negative or nonfinite values mark impassable arcs. A producer cutoff restricts the
available legs in the supplied matrix. The tour checks the axes and optional seed
on each submission. Each supplied `matrix.sourceComplete` and `matrix.converged` word
must be one. A supplied `matrix.iterationLimitReached` must be zero even when it is the
only certificate view. Unusable input suppresses scoring and clears validity, completeness
and convergence. Omitted certificates leave the corresponding upstream evidence unspecified.

#### `GPUNetworkStopTour` parameters

Import from `@luma-contributors/analysis/gpu-network`.

| Prop | Contract |
| --- | --- |
| `id` | Optional command prefix. Defaults to `network-stop-tour`. |
| `matrix` | Square `GPUNetworkCostMatrixResult` with aligned stop axes. GPU exact mode accepts 2–12 stops. Explicit 2-opt accepts 2–128. Both modes are subject to device storage limits. |
| `stopIds` | Optional packed `uint32` application IDs, one per matrix row. If omitted, the published IDs use the CSR node rows. |
| `method` | Defaults to `'exact'`. Select `'two-opt'` for bounded interior reversal search. |
| `initialOrder` | 2-opt only. Packed `uint32` permutation of matrix rows with the endpoints held fixed. Defaults to matrix-row order. |
| `maximumIterations` | 2-opt only. Zero to 16 evaluated passes, with a default of eight. Zero scores only the seed. |
| `output` | Three packed `uint32` order views with one row per stop, scalar `float32` cost, scalar `uint32` validity, and five scalar `uint32` status destinations. |

`stopRows` indexes the matrix, `stopNodes` indexes the CSR and `sourceStopIds` carries caller
identity. With no feasible result, validity is zero, cost is positive infinity and every
order word is `0xffffffff`. Both solvers compare exact sums of the float32 arcs and round
the published cost once, ties to even. A feasible cost can overflow float32 while validity
remains one. Keep all output allocations separate from the matrix, cutoff, stop IDs and seed.
Writable ranges used in the same dispatch must be aligned and disjoint. The contributor,
named operations and leg recipe reject unsupported writable status destinations at construction.
The matrix shape, direction, method, pass budget and bound ports are set at construction.
Their live values can change between submissions.

| Status | Meaning |
| --- | --- |
| `complete` | Exact optimum or proven infeasibility of the supplied usable matrix. |
| `converged` | Exact search completed, or a 2-opt pass found no strict improvement. |
| `iterationCount` | Evaluated 2-opt passes, including a final unsuccessful pass if run. Zero in exact mode. |
| `iterationLimitReached` | Usable 2-opt input exhausted the tour's own budget before certifying a local stopping point. |
| `approximation` | The selected method is 2-opt. |

Exact mode stores the best suffix by current stop and remaining subset. Equal-cost results
use the lexicographically first order by matrix row. For N stops it uses O(N × 2^(N − 2))
records and O(N² × 2^(N − 2)) work. 2-opt rescans every full directed route after an interior
reversal. It accepts strict improvements and breaks move ties by first then last reversed
position. A single feasible reversal can repair an infeasible seed. A local search can return
no route, or return its best feasible incumbent on budget exhaustion. It uses O(N²) records
and up to O(N³) scoring work per pass. The largest GPU record binding is 699,080 bytes.

The five-stop integer fixture has optimum 12. Summing the cheapest outgoing leg from each
non-ending row gives the lower bound 2 + 4 + 3 + 3. The order 0 → 2 → 1 → 3 → 4 attains it.

For named graph values, use `GPUNetworkStopTourOperation` or its CPU twin,
`CPUNetworkStopTourOperation`. Both accept `matrixConverged`,
`matrixIterationLimitReached` and `sourceComplete` as optional inputs. Their required output
limit flag refers to the tour budget. Prefer `computeNetworkStopTourOnCPU` when the packed
matrix is already on the host. Its exact mode caps the memoization at 16 stops. CPU 2-opt
allows 65,535 stops within square array indexing and 4,294,967,295 passes within its uint32
counter. Choose a practical CPU pass and matrix budget for the workload.

{/* lens:GPUNetworkStopTour */}

### `addNetworkStopTourLegPathRecipe`

Declare the tour before this recipe and call it once per desired zero-based `legIndex`.
It borrows the two resident stop node rows and forwards validity into bounded reachability
and path extraction. Pass the matrix producer's search CSR and live weights, computed
with zero seed costs. Supply `matrix: matrix.result` to preserve search direction and cutoff.
Forward search is the default when matrix metadata is omitted. Reverse search starts at
the leg's end, then publishes node IDs and rows in physical travel order before clipping
to the caller's path capacity. Offsets and required count describe the full extracted path.
An invalid tour produces no extracted legs. If a topology certificate is supplied, both it
and a converged search are required before extraction. Keep path destinations physically
separate from the tour, CSR, cutoff and optional node IDs. The recipe inherits the search
budgets and the `maximumPathLength` extraction bound (default 1,024, cap 65,536 nodes).

```ts
import {
  GPUNetworkStopTour,
  addNetworkStopTourLegPathRecipe,
  type GPUNetworkCostMatrix,
  type GPUNetworkStopTourOutput,
  type NetworkStopTourLegPathRecipeProps
} from '@luma-contributors/analysis/gpu-network';

// matrix is a declared GPUNetworkCostMatrix using searchTopology and zero seed costs.
declare const matrix: GPUNetworkCostMatrix;
declare const searchTopology: NetworkStopTourLegPathRecipeProps['topology'];
// tourOutput and pathOutput contain caller-owned destinations.
declare const tourOutput: GPUNetworkStopTourOutput;
declare const pathOutput: NetworkStopTourLegPathRecipeProps['output'];

graph.add(new GPUNetworkStopTour({matrix: matrix.result, output: tourOutput}));
addNetworkStopTourLegPathRecipe(graph, {
  tour: tourOutput,
  legIndex: 0,
  topology: searchTopology,
  matrix: matrix.result,
  output: pathOutput
});
```

{/* lens:addNetworkStopTourLegPathRecipe */}

### `GPUTerrainEdgeCosts`

`GPUTerrainEdgeCosts` densifies packed XY lines, polygon rings or directed network-edge polylines,
samples a raster elevation band and publishes profiles and directional walking seconds. Input
positions and the axis-aligned grid share a planar native metre frame. Calibrate the band to
elevation metres. A splat-derived height band can use the same input when it meets this contract.
A declared grid CRS must establish metre units on both horizontal axes. Omitting CRS metadata
declares the grid is already in the input metre frame. Give positions relative to the sampler's
`localOrigin` to preserve float32 resolution at large projected coordinates.

Use `lineOffsets` that increase or stay equal from zero through `positions.length`. In open mode,
each part can be a directed edge. Set `closedLines: true` to measure rings, which close implicitly
and drop a bit-exact duplicate terminal vertex. Supply `sourceFeatureRows` to associate shells and
holes with a polygon row. Each ring has a separate summary. Output `sourcePartRows` identifies
the input part and `sourceFeatureRows` defaults to that row if no map was supplied. Per-vertex
`sourceEdgeRows` names the original starting vertex of the source segment, or the original final
vertex at an open part's terminal sample. Edgewise subdivision preserves bends. Opposite
traversals interpolate in the same endpoint order, so they query the same locations in reverse.

Write the metre spacing into `segmentizeParameters` and the matching affine and interpolation
settings into `samplingParameters`. The subdivision cap defaults to 1024 and cannot exceed the
smaller of 2^24 and `floor(0xffffffff / positions.length)`. Each output column and status word
uses a separate caller-owned buffer, subject to device storage limits. `output.positions.length`
sets the vertex capacity. Profile columns cover that capacity, `output.lineOffsets` covers the
part count plus one, summaries cover the part count, and status words each have one `uint32` row.

Each finite adjacent sample pair yields a signed grade for the outgoing leg. Horizontal length
sums planar leg lengths, and `length3D` sums 3D chords. `ascent` and `descent` sum positive and
absolute negative elevation changes. Net `grade` is endpoint rise divided by horizontal length,
with zero for resolved rings and zero runs. Both walking times divide each horizontal leg length
by the Tobler speed in metres per second and sum the times. The speed is
`6 * exp(-3.5 * abs(grade + 0.05))` km/h, using the opposite grade for reverse travel. A ring
includes its closing leg. A valid singleton has zero length and cost.

Read profile vertices below `status.vertexCount`. `status.requiredVertexCount` reports demand
after the piece limit and before storage clamping. `status.count` and `status.requiredCount`
both count input parts. On vertex overflow the readable prefix survives, but the part ending at
the capacity boundary and all later parts lose their summaries. A truncated ring has no artificial
closing leg. A cap hit or an emitted leg exceeding positive requested spacing by more than
2^-20 relative sets `status.approximation`. This check uses emitted float32 positions even when
DEM samples are missing. Approximate parts retain available measures and costs.

The default policy propagates no-data cells that contribute to interpolation. `renormalize` uses
the sampler's partial-support policy. Missing or nonfinite heights have NaN elevation and zero
validity. A part with a gap or no vertices has NaN measures and impassable costs. Measured legs
on either side of a gap remain visible. Extreme walking times use a guarded float32 log-space
fallback that requires a normal horizontal leg length. In a multi-leg part, each directed leg
time must fit under `2^127 / nextPowerOfTwo(legCount)` seconds to protect the sum. An unavailable
direction returns `+Infinity` while the geometry and any representable opposite cost remain
available. `status.unresolvedCount` counts affected parts once. `status.complete` certifies that
all parts resolve at the requested spacing, including both walking directions.

For a directed CSR in a different order from the polylines, bind the packed
`uint32x2` `edgeParts` map and a packed `float32` `output.weights` view, one row
per directed CSR slot. Each map row contains the source part and direction word
(0 for forward and 1 for reverse). Invalid map rows receive +Infinity, which closes
the slot for routing. The existing completeness status covers the source profiles.
Bind `output.weights` directly as `GPUNetworkTopology.weights`.

For a directed CSR, put edge polylines in slot and traversal order and use `output.forwardCosts`
as `GPUNetworkTopology.weights`. For an inbound search, permute the original `forwardCosts`
with the transposed edges. Use `reverseCosts` when materializing a physically traversable
opposite-direction edge. Pass `GPUNetworkCostMatrix.output.costs` to `GPUNetworkCostWeights`
and combine matrix convergence, any topology certificate and
`GPUTerrainEdgeCosts.output.status.complete` into the GPU `costsComplete` word.

#### How it computes

`GPULineSegmentize` determines the subdivision and packed offsets. `GPURasterSampling` queries
the emitted positions. Public luma.gl segmented and scalar reductions aggregate the per-leg
measures and status. For regular cumulative stations, see
[`GPURasterProfile`](../gpu-raster/operations-analysis.md#gpurasterprofile).

{/* lens:GPUTerrainEdgeCosts */}

{/* parameters: GPUTerrainEdgeCosts generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUTerrainEdgeCosts` parameters

Import from `@luma-contributors/analysis/gpu-network`: `GPUTerrainEdgeCosts`.

- Packer: `getGPULineSegmentizeParameterValues(settings)`, writes `GPU_LINE_SEGMENTIZE_PARAMETER_LENGTH` (4) `float32` values.
  - Import `getGPULineSegmentizeParameterValues` from `@luma-contributors/analysis/gpu-spatial-analysis`.
  - Input port: `segmentizeParameters`.
- Packer: `getGPURasterSamplingParameterValues(settings, grid)`, writes `GPU_RASTER_SAMPLING_PARAMETER_LENGTH` (12) `float32` values.
  - Import `getGPURasterSamplingParameterValues` from `@luma-contributors/analysis/raster-analysis`.
  - Input port: `samplingParameters`.
  - `grid` (`GPURasterMetadata`): The frame's grid; its width and height must match the contributor's.

Parameter-buffer settings packed by `getGPULineSegmentizeParameterValues`:

| Field | Type | Description |
|---|---|---|
| `spatialContext` (optional) | `GPUSpatialContext` | Context of the lengths; a lon/lat context warns when the length is below float32 resolution. |
| `maximumSegmentLength` | `number` | Largest output segment length, in position units (`'planar'`) or sphere-radius units (`'spherical'`, meters by default). `0` or `Infinity` disables densification. |

Parameter-buffer settings packed by `getGPURasterSamplingParameterValues`:

| Field | Type | Description |
|---|---|---|
| `method` (optional) | `GPURasterSamplingMethod` | Interpolation method. Defaults to `'bilinear'`. |
| `noDataPolicy` (optional) | `GPURasterSamplingNoDataPolicy` | Nodata handling for bilinear and bicubic. Defaults to `'propagate'`. |
| `localOrigin` (optional) | `readonly [number, number]` | Float64 point that query positions (sampling points, profile line vertices) are given relative to, and that profile sample positions are written relative to. Defaults to `[0, 0]` (absolute positions). Pass the raster or tile corner `[minX, minY]` for projected rasters: absolute float32 positions are quantized to 0.5 m at a UTM northing of 4.6e6 m, origin-relative ones to about `1.2e-7` of their distance from the origin (1.2 cm at 100 km). |

{/* /parameters */}

### `GPUNetworkCostWeights`

Convert a facility-by-node travel-cost matrix into sparse catchment weights with a cost cutoff and distance decay.

Optional `costsComplete` (the matrix `status.converged`) and `costLimit` (the matrix limit view) drive `output.status.complete`. It is 1 only when the matrix is complete, no in-range entry was dropped for capacity, and the weights `costLimit` does not exceed the matrix limit. A converged matrix with a smaller horizon is not complete for a larger cutoff. `output.status.complete` requires `costsComplete`. Withhold dependent weights/scores when that
word is zero, even if final `overflow` is zero. `outputWeights.status.complete` retains that
positive certificate; supplied `costsComplete` or `costLimit` requires a `complete` destination. NaN producer horizons cannot certify the consumer
cutoff. `Infinity` is unbounded for binary, exponential and power decay. Gaussian decay requires a
cutoff that encodes as a positive finite float32.

::lens{scenario=gpu-network.network-cost-weights rung=result caption="See the 823 intersections within the first facility's cost limit; shade shows the decay weight."}

Turns a network cost matrix (the `output.costs` of `GPUNetworkCostMatrix`, one row per start row)
or a reachability result (one row per lane) into `GPUSpatialWeights` with a distance decay, so every
weights consumer runs on network costs. The main use is `GPUCatchmentAccessibility` (2SFCA and 3SFCA)
on travel times: with facilities on the matrix rows, `orientation: 'rows'` gives the facility weights
and `orientation: 'columns'` their exact transpose, the demand weights.

- An entry becomes a slot when its cost is finite, non-negative and `<= costLimit`. Its weight is the
  decay `f(c)` and its distance is the cost. Slots are laid out row by row with ascending neighbor
  IDs, so the weights are deterministic; a zero cost (a facility at its own demand location) is kept.
- Decays (per frame, `getGPUNetworkCostWeightsParameterValues`): `'none'` (1, the binary catchment),
  `'exponential'` `exp(-beta c)`, `'power'` `max(c, minimumCost)^-beta`, and `'gaussian'`, the Dai
  (2010) kernel `(exp(-c^2 / 2L^2) - exp(-1/2)) / (1 - exp(-1/2))` with `L = costLimit`, which is 1 at
  0 and 0 at the limit (weights consumers skip zero-weight slots).
- Supply explicit finite nonnegative `beta` for `'exponential'` and `'power'`; zero is valid.
  Binary `{costLimit}` and `'gaussian'` do not need a rate. The power floor must encode as a positive
  finite float32 and defaults to 1 cost unit.
- `columns` maps locations to matrix columns, for example the node each demand location is snapped
  to, so neighbor IDs index locations rather than nodes. Out-of-range columns are unreached.
- The count pass supports up to 16,777,214 weights rows. Construction checks `rowCount` in
  `'rows'` orientation and the number of locations in `'columns'` orientation. The count dispatch
  reserves a 256-invocation workgroup for each weights row and one for the trailing scan word.
- Capacity is `output.neighbors.length`. Slots past capacity are dropped, and the offsets describe
  the retained CSR prefix. `output.status.overflow` flags truncation, and
  `output.status.requiredCount` counts in-range entries before truncation, saturated at
  `0xffffffff`. A saturated count is a lower bound on the true count.
- `output.status` accepts `overflow`, `requiredCount` and `complete`. Each requested view receives
  one uint32 word. Construction rejects unsupported fields, including inherited ones.
- Passes: a per-row count, an exclusive scan into `offsets`, an ordered per-row fill and a finalize
  pass. The scan saturates offsets when the product of matrix rows and locations exceeds `0xffffffff`.

```ts
import {GPUNetworkCostWeights, getGPUNetworkCostWeightsParameterValues}
  from '@luma-contributors/analysis/gpu-network';
import {GPUCatchmentAccessibility} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';

// ALL views below belong to this one scoring graph. Import the retained matrix and evidence here.
declare const matrixCosts: GraphDataView<'float32'>;
declare const matrixComplete: GraphDataView<'uint32'>; // whole source + search certificate
declare const fixedMatrixHorizon: GraphDataView<'float32'>; // fixed horizon associated with those costs
declare const facilityCount: number;
declare const nodeCount: number;
declare const supply: GraphDataView<'float32'>; // one row per facility
declare const demand: GraphDataView<'float32'>; // one row per node
declare const accessibility: GraphDataView<'float32'>; // one row per node
const parameters = new GPUParameterBuffer(device, {id: 'catchment-decay', format: 'float32', length: 4,
  values: getGPUNetworkCostWeightsParameterValues({costLimit: 1800, decay: 'gaussian'})});
const decayView = parameters.importToGraph(graph);
const capacity = facilityCount * nodeCount;
function allocateWeights(id: string, rowCount: number) {
  const offsets = new GPUParameterBuffer(device, {id: `${id}-offsets`, format: 'uint32', length: rowCount + 1});
  const neighbors = new GPUParameterBuffer(device, {id: `${id}-neighbors`, format: 'uint32', length: capacity});
  const weights = new GPUParameterBuffer(device, {id: `${id}-values`, format: 'float32', length: capacity});
  const overflow = new GPUParameterBuffer(device, {id: `${id}-overflow`, format: 'uint32', length: 1});
  const complete = new GPUParameterBuffer(device, {id: `${id}-complete`, format: 'uint32', length: 1});
  return {complete, output: {offsets: offsets.importToGraph(graph), neighbors: neighbors.importToGraph(graph),
    weights: weights.importToGraph(graph), status: {overflow: overflow.importToGraph(graph),
      complete: complete.importToGraph(graph)}}};
}
const facilityOutput = allocateWeights('facility', facilityCount);
const demandOutput = allocateWeights('demand', nodeCount);
const facilityConverter = new GPUNetworkCostWeights({id: 'facility-weights', costs: matrixCosts,
  rowCount: facilityCount, orientation: 'rows', parameters: decayView,
  costsComplete: matrixComplete, costLimit: fixedMatrixHorizon, output: facilityOutput.output});
const demandConverter = new GPUNetworkCostWeights({id: 'demand-weights', costs: matrixCosts,
  rowCount: facilityCount, orientation: 'columns', parameters: decayView,
  costsComplete: matrixComplete, costLimit: fixedMatrixHorizon, output: demandOutput.output});
graph.add(facilityConverter);
graph.add(demandConverter);
const facilityWeights = facilityConverter.outputWeights;
const demandWeights = demandConverter.outputWeights;
// Each handle includes positive status.complete, independently of final overflow.
// The consumer checks BOTH inherited words; no candidateOverflow companion is needed.
if (!facilityWeights.status?.complete || !demandWeights.status?.complete) {
  throw new Error('Both weights handles must retain their certificate');
}
graph.add(new GPUCatchmentAccessibility({method: '2sfca', supply, demand,
  facilityWeights, demandWeights, output: {accessibility}}));
async function requireBothWeightsComplete() {
  // After this graph submits, successfully read BOTH positive certificates before publishing scores.
  for (const certificate of [facilityOutput.complete, demandOutput.complete]) {
    const bytes = await certificate.buffer.readAsync();
    if (bytes.byteLength < 4) throw new Error('Missing weights certificate');
    const complete = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getUint32(0, true);
    if (complete === 0) throw new Error('Withhold dependent weights and scores');
  }
}
// The outputWeights handles stay in this graph. A second graph must import the retained CSR and
// BOTH status allocations itself, then recheck their certificates; it cannot reuse these graph views.
```


Both `outputWeights` handles retain their own positive certificate. The consumer independently
checks each: either inherited `complete = 0` suppresses every accessibility row to NaN, even
when both final overflow words are zero. An optional explicit `costsComplete` is an additional
AND gate; a nonzero explicit word cannot override either inherited zero. A caller need not
manufacture a `candidateOverflow` word to carry positive completeness.

For a hand-worked two-node control, use one facility of supply 2, demand `[1, 1]`, matrix
costs `[0, 2]`, binary decay and cutoff 1. Only demand row 0 is in the catchment, so the complete
result is `[2, 0]`. Setting either inherited certificate to zero gives `[NaN, NaN]`; restoring
both to one recovers `[2, 0]`. With both inherited words one, an additional explicit
`costsComplete = 0` also gives `[NaN, NaN]`. These are distinct gates, so keep the successful
readbacks of **both** converter certificates above before publishing scores; if an explicit
gate is supplied, verify it too.

#### How it computes

{/* lens:GPUNetworkCostWeights */}

::lens{scenario=gpu-network.network-cost-weights rung=datum bind=page datum=0 caption="Inspect the first facility row: it retains 823 entries beginning at offset 0."}

::lens{scenario=gpu-network.network-cost-weights rung=formula}

::lens{scenario=gpu-network.network-cost-weights rung=kernel}

::lens{scenario=gpu-network.network-cost-weights rung=graph}

{/* parameters: GPUNetworkCostWeights generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUNetworkCostWeights` parameters

Import from `@luma-contributors/analysis/gpu-network`: `GPUNetworkCostWeights`.

- Packer: `getGPUNetworkCostWeightsParameterValues(settings)`, writes `GPU_NETWORK_COST_WEIGHTS_PARAMETER_LENGTH` (4) `float32` values.
- Packer: `getGPUNetworkCostWeightsParameterValues(settings)`, writes `GPU_NETWORK_COST_WEIGHTS_PARAMETER_LENGTH` (4) `float32` values.

Parameter-buffer settings packed by `getGPUNetworkCostWeightsParameterValues(settings)` for `{ costLimit: number; minimumCost?: number | undefined; } & { decay?: "none" | "gaussian" | undefined; beta?: number | undefined; }`:

| Field | Type | Description |
|---|---|---|
| `costLimit` | `number` | Catchment cost: an entry becomes a neighbor when its cost is finite, non-negative and `<= costLimit`. `Infinity` keeps every reached entry. Gaussian decay requires a positive finite float32 cutoff. |
| `minimumCost` (optional) | `number` | Floor of the `'power'` decay. Must encode as a positive finite float32. Defaults to 1. |
| `decay` (optional) | `'none' \| 'gaussian'` | - |
| `beta` (optional) | `number` | - |

Parameter-buffer settings packed by `getGPUNetworkCostWeightsParameterValues(settings)` for `{ costLimit: number; minimumCost?: number | undefined; } & { decay: GPUNetworkCostWeightsDecay; beta: number; }`:

| Field | Type | Description |
|---|---|---|
| `costLimit` | `number` | Catchment cost: an entry becomes a neighbor when its cost is finite, non-negative and `<= costLimit`. `Infinity` keeps every reached entry. Gaussian decay requires a positive finite float32 cutoff. |
| `minimumCost` (optional) | `number` | Floor of the `'power'` decay. Must encode as a positive finite float32. Defaults to 1. |
| `decay` | `GPUNetworkCostWeightsDecay` | Exponential and power decay require beta; binary and Gaussian accept its omission. |
| `beta` | `number` | Finite nonnegative rate, also finite after float32 conversion, in inverse cost units (exponential) or exponent (power). Zero explicitly selects constant weights. |

{/* /parameters */}

### `GPUNetworkIsochrones`

Turn road-network travel times into cost-band triangles or cell outlines around the reachable streets.

::lens{scenario=gpu-network.network-isochrones rung=result caption="Read the travel-time bands across 4,622 output triangles radiating from the start."}

Isochrone polygons from a network `topology` with `nodePositions` (pgRouting `pgr_drivingDistance`
with a buffer, QGIS service area polygons). Costs come from the caller (`costs`, for example
`GPUNetworkServiceAreas` `output.costs`) or from `startNodes`, which runs `GPUNetworkReachability`
and writes `costs`; `costs` and `assignments` therefore stay top-level props, inputs or
outputs depending on `startNodes`. With `startNodes`, `output.status.converged`
(one row) reports whether that search reached a fixpoint within `maximumIterations`, and
`localIterations` sets its hops per round. A 0 means the costs, and so every polygon, are truncated
too small. As on `GPUNetworkReachability` and `GPUNetworkServiceAreas` the flag is optional, and
omitting it accepts that truncation unchecked. The optional one-row `uint32`
`output.status.iterationLimitReached` is the complement of `converged` and can be requested alone.
Both the plain reachability search and the facility-label search forward it; with assignments,
label-round exhaustion also sets it. Both ports require `startNodes` and separate buffers from
inputs, geometry outputs and each other. Budget exits still publish incumbent costs and geometry.

Every published output must occupy a distinct logical byte range, including `costs` and
`assignments` when `startNodes` is supplied. Construction rejects aliases and names the two output
ports. Outputs written in separate passes may use disjoint ranges of one allocation; bindings
used together must also satisfy their alignment and read/write separation requirements.
The contributor snapshots declared option and port fields at construction, including inherited
and non-enumerable getters on class-backed output maps; later caller mutations do not change
validated bindings. GPU view identities are retained,
so their contents remain per-frame inputs. The labelled decode, triangle-label and cell-label
passes validate their co-bound ports at construction as well.

- **Raster path.** Every edge is sampled at up to `raster.maximumSamplesPerEdge` points. The cost is
  interpolated linearly from the source node along the edge weight, and the minimum (default) or
  maximum cost is written to the pixels within the walking buffer (`bufferRadius`, with cost
  `cost + walkCostPerUnit * distance`) using integer atomics on order-preserving float bits, so the
  result is independent of thread order. In `'max'` mode the cost of a sample is first reduced to
  the cheaper of the two directions of its road (`min(cost[u] + t w, cost[v] + (1 - t) wReverse)`
  when a slot `v -> u` exists), so the maximum runs over the samples and roads within the buffer of
  a pixel and never over a road and its own reverse direction. The raster feeds `GPUIsobands`: band
  `k` is cost in `(costBreaks[k - 1], costBreaks[k]]` (a cost exactly on a break is within it, as in
  `GPUNetworkReachability` bands), and the last band is beyond the last break, which includes unreached
  space. The default `lastBand` is `breakCount - 1`, so unreached space gets no triangles.
- **Cell path.** Nodes with cost at most `cellCostLimit` are keyed to H3 or Quadbin cells
  (`GPUCellAggregation`, or `GPUPointToCell` then `GPUCellAggregation`) and outlined with
  [`GPUCellSetOutline`](/docs/api/gpu-spatial-analysis/operators-cells#gpucellsetoutline).
  Positions must be longitude and latitude. `cellOutline.rings` (same options as
  `GPUCellSetOutline` `rings`: `vertexTolerance`, `normalizeWinding`, `output`) chains the outline into
  closed isochrone rings with shells, holes, shell assignment and an optional polygon layout
  ([`GPUSegmentRingAssembly`](/docs/api/gpu-spatial-analysis/operators-cells#gpusegmentringassembly)).
  One run is one cost limit, so bands need one run each. The `polygons` output plugs into
  `GPUPointInPolygonJoin` for "is this demand point inside the isochrone", which
  `addDriveTimeCatchmentRecipe` wires as `isochrones.joinDemand`. The recipe is exported from this
  entry (`@luma-contributors/analysis/gpu-network`) and documented with the other recipes in
  [spatial analysis](/docs/api/gpu-spatial-analysis).
  For the recipe's `maximumSnapDistance`, no warning is possible because the distance is a GPU view; see [Precision of longitude/latitude positions](../gpu-spatial-analysis/concepts.md#precision-of-longitudelatitude-positions).
- **Parameters.** Per-frame values are packed with
  `getGPUNetworkIsochronesParameterValues({breakCount, extent, bufferRadius, walkCostPerUnit,
  firstBand, lastBand, cellCostLimit})` into a 12-element float32 view. `costBreaks` is a float32 view
  whose length is the maximum break count. The raster size, `maximumBufferPixels` (default 6, at most
  16), `maximumSamplesPerEdge` (default 64, at most 1024), `unreachedCost` (default 1e30) and the
  mode are compile-time. The packed float32 `extent` endpoints must be finite with a positive width
  and height; an extent that rounds to zero width (for example width 0.25 at 1e7) is rejected.
- **Accuracy.** Pixel accurate. Edges are straight node-to-node segments, the outer contour is inset
  by up to one pixel (interpolation toward `unreachedCost`), and the effective buffer is at least half
  a pixel diagonal, truncated at `maximumBufferPixels`. The raster is planar in the units of
  `topology.nodePositions`, so use projected meters for an isotropic buffer. An edge longer than
  `maximumSamplesPerEdge * bufferRadius / 2` leaves gaps.
- **Facilities.** `assignments` (a `uint32` view of the facility per node) is an input, or, when `startNodes`
  is given, an output: the nearest-facility allocation of `GPUNetworkServiceAreas` (ties to the lowest
  row; `maximumLabelIterations` bounds its rounds). Raster and outline capacity status is in
  `raster.output.status` and `cellOutline.output.status`. `raster.output.pixelFacilities` (minimum mode, at most 255
  sources; the pixel word keeps the top 24 cost bits, relative precision 2^-15) and
  `raster.output.triangleFacilities` label the raster path, and `raster.rings` writes band rings
  ([`GPUIsobandRings`](/docs/api/gpu-raster/operations-analysis#gpuisolines-and-gpuisobands)).
  A triangle takes the labelled sample nearest its centroid across the full raster in world
  units; equal distances choose the smaller facility row. A parallel min-label spatial hierarchy
  skips empty regions, and distance lower bounds prune regions beyond the current nearest sample.
  Candidate distances use local vertex displacements without rounding a world-space centroid.
  Rectangular pixel widths and heights both enter that distance. Unlabelled rasters and slots past
  triangle count write `0xffffffff`. Negative or non-finite node
  costs are ignored by both geometry paths; `-0` is valid zero. Raster splatting also ignores
  negative or non-finite edge weights. Values whose magnitude reaches the internal `3e38`
  ceiling are ignored so arithmetic stays finite.
  On the cell path `cellOutline.byFacility` with `cellFacilities` gives each cell the facility of its
  cheapest node and outlines with groups, so rings never mix facilities (Quadbin is keyed through
  `GPUPointToCell`). A supplied `cellOutline.table` determines the row capacity from
  `table.cells.length`; `tableCapacity` applies only when the table is omitted (default: node
  count). Caller-owned `cellFacilities` must have exactly that many rows; omitted facility and
  minimum-cost buffers use the same capacity. With a supplied table, `tableCapacity` is ignored,
  including zero. The table receives sorted distinct cell keys and reached-node counts in `rowCount`, with
  optional `status.requiredCount` and `status.candidateOverflow` diagnostics. This composition
  supplies no per-node aggregation values: requesting `table.fixedPointSum`, `sum`, `minimum` or
  `maximum` is refused at construction. The same refusal applies through
  `addDriveTimeCatchmentRecipe`'s `isochrones.cellOutline.table` option. For value reductions,
  run `GPUCellAggregation` separately with its
  `values` input. Without a supplied table, `tableCapacity` must be at least the node count: the
  internal cell-loss flag is not published, so potentially lossy transient tables are refused.
  With a smaller caller-owned table, check `table.status.overflow` before treating any derived
  outline or rings as complete; `cellOutline.output.status.overflow` reports segment-capacity
  loss only. The drive-time catchment recipe exposes the supplied table's status as the
  `isochrone-cells` stage and enforces the same transient-capacity rule through this contributor.
  Each optional `requiredCount` reports demand before its own capacity limit. For rings, a closed
  four-edge square needs five position rows; four rows yield count 0, requiredCount 1 and overflow 1.
  Raster-ring `status.edgeOverflow` separately reports intermediate boundary-edge loss, even when
  ring `status.overflow` is 0 because the truncated edges form no closed ring. Check both flags.
  The drive-time recipe forwards that edge-loss view as `candidateOverflow` on the
  `isochrone-band-rings` stage; its `overflow` still reports ring/vertex capacity loss.
  The same stage retains a supplied ring `status.complete` as its separate positive `complete`
  certificate; neither a zero edge-loss word nor a zero final-overflow word replaces that evidence.
- **Coordinates.** The public `spatialContext` always holds a resolved context. Omitted means
  native planar for `raster`, or `{coordinateSpace: 'longitude-latitude', metric: 'none'}` for
  `cellOutline` alone. With both outputs and no context, the raster's planar default applies and
  cell-outline positions remain unchecked for compatibility. An explicit context checks both
  paths: longitude/latitude with `raster` throws (project into an AEQD frame first), and planar
  with `cellOutline` throws. Lambert equal-area frames are rejected because buffers measure distance.
- **Limits.** The cell path samples reached nodes only, so long edges on sparse networks drop cells. The
  rings follow the cell outline, so they have cell resolution. Three mid-latitude H3 pentagons (resolutions
  2, 3 and 5; alone, in disks, as holes and open rings) match h3-js `cellsToMultiPolygon`; the two polar
  pentagons enclose a pole and have no planar lng/lat orientation.
  Before declaring search nodes or allocating scratch, the contributor checks caller STORAGE
  bindings, its direct raster/cell scratch bindings, and raster-ring edge/ring capacity limits.
  Child contributors also validate their own intermediate allocations. In particular,
  a raster needs `4 * width * height` bytes for its encoded pixels, and the same amount for values
  when no values output is supplied. An 8,192 by 8,192 raster needs 256 MiB per such binding and is
  rejected on a device with a 128 MiB storage binding limit. A transient cell table needs
  `8 * tableCapacity` bytes for its cell keys; facility scratch uses four bytes per table row.
  Raster rings use `getGPUIsobandRingsMaximumEdgeCapacity` and
  `getGPUIsobandRingsMaximumRingCapacity` for the outer preflight, so on a 128 MiB binding device
  `raster.rings.edgeCapacity` is at most 8,388,608.

#### How it computes

{/* lens:GPUNetworkIsochrones */}

::lens{scenario=gpu-network.network-isochrones rung=datum bind=page datum=1088 caption="Inspect the start intersection: its travel cost is 0 seconds before the raster splat."}

::lens{scenario=gpu-network.network-isochrones rung=formula}

::lens{scenario=gpu-network.network-isochrones rung=kernel}

::lens{scenario=gpu-network.network-isochrones rung=graph}

#### `addDriveTimeCatchmentRecipe`

Snap facilities and demand points to roads, compute **facility to demand** drive-time catchments
and count demand per cost band. `bands.rowCount` counts the demand rows assigned to each
band. When `demandValues` is supplied, `bands.sum` and `bands.mean` summarize those values.

Bind caller-owned GPU status destinations to the documented fields for their stage. An unsupported
field declared with GPU storage fails during preparation, before the caller graph is changed.
This includes inherited and non-enumerable data properties. The recipe leaves unsupported status
getters, CPU attachment getters, and lazy metadata array elements unread.


The two snapping stages have independent point-row domains:

| Recipe input | Snapping stage input | Fixed point count | Row domain |
| --- | --- | --- | --- |
| `facilities` | `snap-facilities.positions` | `facilities.length` | Facility rows |
| `demand` | `snap-demand.positions` | `demand.length` | Demand rows, independent of facility rows |

These lengths count points, not road nodes or caller IDs. Both position views and
`topology.nodePositions` must use the same context/frame. Omitting `spatialContext` means
native planar coordinates: both snappers measure Euclidean distance in the input coordinate
units. In a feet-based frame a road five feet from a point has snap distance 5; a three-meter
`maximumSnapDistance` must be converted to `3 / 0.3048` feet before upload. An explicit planar
context uses that frame's declared length unit. With an explicit longitude/latitude context,
positions are degrees while snap distances and `maximumSnapDistance` use the context's length
unit (meters by default, or kilometers when selected), never degrees. Travel times and
`costBreaks` instead use the cost unit of `topology.weights`.

Raster output requires planar coordinates: project geographic inputs first. Cell outlines
accept longitude/latitude; explicitly planar contexts are rejected on the cell-outline route
(the older omitted-context route remains supported). Leading CSR slots before `offsets[0]`
are unowned and ignored. Long-road raster sampling is bounded: samples use fractions
`i / (sampleCount - 1)`, so an exact midpoint is sampled only when the sample count is odd.
The default cap is 64; at that cap the central fractions are `31/63` and `32/63`, about
0.4920635 and 0.5079365. A midpoint pixel can remain empty on a long edge. The earlier
three-sample regression includes the midpoint because three is odd. Increase
`raster.maximumSamplesPerEdge` or the buffer radius when the sample spacing leaves gaps.

On the cell-outline route, source cell aggregation loss propagates through outline/ring evidence
into `isochrone-demand.status.candidateOverflow`, separate from the demand join's final
`overflow` and `uncertainCount`. A ring `candidateOverflow != 0` or `complete = 0` sets this
inherited-loss word and suppresses demand feature IDs to `0xffffffff`. Inspect all applicable
source/search, ring and join certificates before interpreting a demand point as outside: an
unmatched ID alone is inconclusive. Recheck evidence on each submission; a clean replay can
restore geometry and demand matches.

Coincident facility and demand endpoints remain accessible at zero cost even when a road is
one-way. Interior movement still obeys its permitted directions. The recipe's min-mode raster
includes the direct paths from each snapped facility to its road endpoints, so early bands can
appear around facilities inside streets even when neither endpoint lies in that band. The recipe
requires min raster mode; the standalone isochrone contributor still supports max mode.
`GPUNetworkIsochronesRaster.sourcePaths` supplies these additional directed paths through the
same splatter, with optional assignments in the main network's start-row identity space.

::lens{scenario=gpu-network.drive-time-catchment-recipe rung=result caption="Compare drive times from 4 facilities to 100 demand points."}

A snapped point lies at fraction `f` of the straight road between the two end nodes of its edge. The road is
driven in a direction only when the topology has a passable edge that way, at the weight of the cheapest
one, so a one-way edge is driven one way. An interior facility gets one start row (the other row of
`startNodes` is `0xffffffff`); a facility coincident with an endpoint also seeds that node at zero cost. The demand time is the smallest of `cost[source] + f * w(source -> target)`,
`cost[target] + (1 - f) * w(target -> source)` and, for each facility snapped to the same road, the way
straight along it (`abs(f - f_facility) * w` on a two-way road of one cost). Demand beside its facility
therefore gets the short way along the road, not the way out to an end node and back. The facilities are
sorted by road and each demand point binary-searches its own, so it is compared only with the facilities
snapped to that road. Band `k` holds the times in
`(costBreaks[k - 1], costBreaks[k]]`: a time exactly on a break is within it, as in the bands of
`GPUNetworkReachability` and `GPUNetworkIsochrones`. An unsnapped or unreached demand point has the time
`+Infinity` and no band.

#### How it computes

{/* lens:addDriveTimeCatchmentRecipe */}

::lens{scenario=gpu-network.drive-time-catchment-recipe rung=datum bind=page datum=5 caption="Inspect this demand point: its drive time is about 58.6 seconds, in band 0."}

::lens{scenario=gpu-network.drive-time-catchment-recipe rung=formula}

::lens{scenario=gpu-network.drive-time-catchment-recipe rung=kernel}

::lens{scenario=gpu-network.drive-time-catchment-recipe rung=graph}

{/* parameters: GPUNetworkIsochrones generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUNetworkIsochrones` parameters

Import from `@luma-contributors/analysis/gpu-network`: `GPUNetworkIsochrones`.

- Packer: `getGPUNetworkIsochronesParameterValues(settings)`, writes `GPU_NETWORK_ISOCHRONES_PARAMETER_LENGTH` (12) `float32` values.

Parameter-buffer settings packed by `getGPUNetworkIsochronesParameterValues`:

| Field | Type | Description |
|---|---|---|
| `breakCount` | `number` | Number of active ascending cost breaks, at most `costBreaks.length`. `breakCount + 1` bands exist: band `k` holds cost in `(costBreaks[k - 1], costBreaks[k]]`, band 0 everything at or below the first break and the last band everything above the last active break (including unreached pixels). A cost exactly on a break is within it, the rule of `GPUNetworkReachability` bands. |
| `extent` | `readonly [number, number, number, number]` | Raster extent `[minX, minY, maxX, maxY]` in the context's length unit. Row 0 is at `minY`. The packed float32 endpoints must be finite with a positive width and height (an extent of width 0.25 at 1e7 rounds to zero width and is rejected). |
| `bufferRadius` (optional) | `number` | Walking buffer radius in the context's length unit. Pixels within it of an edge sample get that sample's cost plus `walkCostPerUnit` times the distance. The effective radius is at least half a pixel diagonal so every sample marks its own pixel. Defaults to 0. |
| `walkCostPerUnit` (optional) | `number` | Cost per context length unit walked off the network inside the buffer. Defaults to 0. |
| `firstBand` (optional) | `number` | First band emitted as geometry. Defaults to 0. |
| `lastBand` (optional) | `number` | Last band (inclusive) emitted as geometry. Defaults to `breakCount - 1`, so unreached space has no triangles. |
| `cellCostLimit` (optional) | `number` | Cost limit of the cell-outline path: nodes with cost `<=` it contribute their cell. Defaults to `Infinity`, every reached node. |

{/* /parameters */}

### `GPUNetworkNoding`

Split raw centrelines at their intersections, merge end points within a tolerance, and return nodes, edge pieces and a network.

::lens{scenario=gpu-network.network-noding rung=result caption="Compare 16 raw centrelines with 134 noded pieces and 87 nodes; bridges are not distinguished."}

Maximum: `intersectionCapacity` is at most `getGPUNetworkNodingMaximumIntersectionCapacity(device)` (1048576 on a default device), a quarter of `getGPULineSplitMaximumPieceBound(device)`.

Builds a routable network from raw linestrings. `GPULineSplit` pieces
(see [GPU Spatial Analysis](/docs/api/gpu-spatial-analysis/operators-lines#gpulinesplit-and-gpulinemerge))
are the edges. Their end points are snapped by a per-frame `tolerance` (a one-row `float32` view; integer
grid cells `floor((x - origin) / tolerance)` counted from the minimum corner of the live end points, so UTM
northings keep exact cells; 0 means exact), deduplicated by a stable two-pass `GPUSort`, and the node ID
is the group rank. Cells are exact up to 2^24 per axis; a wider extent sets `output.status.overflow`. Props: `lines`, `intersectionCapacity`, `tolerance`, and `output` with `pieces`, `nodes`
(`positions` and `status.count`, optional `status.requiredCount`), `edges` (`fromNodes`, `toNodes`, `lengths`) and `topology`
(`offsets`, `neighbors`, `weights`, optional `edgeIds`), with optional `output.status.overflow` and `output.status.uncertainCount`.
Piece status supports `count`, `requiredCount`, `overflow`, `candidateOverflow`, `vertexCount` and
`requiredVertexCount`. Ring, iteration, approximation and input-validation diagnostics have no
line-split output semantics and defined views are refused at construction; omitted or explicitly
`undefined` optional fields are accepted. Uncertified pair counts belong in
`output.status.uncertainCount`. Required `pieces.sourceFeatureRows` holds input logical feature rows.
Optional `pieces.sourceFeatureIds` holds caller identities, using the feature row when the input
has no IDs. Optional `pieces.sourcePartRows` holds input part rows. For crossing single-part lines
with caller IDs `[91,17]`, the output feature rows are `[0,0,1,1]` and caller identities are
`[91,91,17,17]`. `pieces.geometry.sourceIds` is input metadata and a defined view is refused as an output. In optional
`pieces.vertexSourceEdges`, the low 31 bits identify the input edge under the segment starting at
each written vertex: use `word & 0x7fffffff` as the edge index. Bit 31
(`GPU_LINE_SPLIT_SELF_CONTACT`, `0x80000000`) marks self-contact or intersection-pair loss; the
whole word must not be used as an index. End-of-piece rows are unspecified.
`output.status.uncertainCount` counts uncertified intersection pairs; it must also be zero
when certifying a complete source network. Whole-network `output.status.overflow` includes intersection-pair loss even when
`pieces.status.candidateOverflow` is omitted, so a retained partial topology cannot appear complete.

A restricted `leafCapacity < lines.positions.length` can truncate the segment-pair search.
It requires observable candidate loss: supply `output.pieces.status.candidateOverflow` or
whole-network `output.status.overflow`. With only the aggregate destination, noding allocates
an internal candidate word and folds it into that aggregate; with neither, construction refuses
the restricted layout. Final piece-storage overflow keeps its separate meaning and cannot
certify that every intersection was examined. Omit `leafCapacity` for the default full layout.

Declared inputs and nested output maps are captured once at construction; later caller changes to
port maps do not change the graph, while contents of the original views remain live.
When node storage has spare capacity, construct `GPUNetworkCostMatrix` with
`nodedTopology: noding.outputTopology`. This borrowed input carries the CSR, live node count and
build loss. Supply `output.status.sourceComplete` to read the source build certificate separately
from search convergence.
Starts and targets outside the live prefix are unavailable, including spare rows that could
otherwise reach themselves at zero cost. `sourceComplete` certifies the source build separately
from search `converged`; require both before treating a noded-network matrix as complete. Ordinary
explicit CSR still treats every row as a real vertex, including genuine isolated vertices.

The topology is undirected and feeds `GPUNetworkReachability`, `GPUNetworkServiceAreas` and the other
contributors directly. Every edge has two entries, one in the row of each end node; a loop (a closed ring,
or a piece whose two ends merge within the tolerance) has one entry in the row of its node, the rule of
`GPUNetworkCoarsening`, `GPUNetworkSubgraphFilter`, `GPUNetworkStatistics` and luma.gl's
`GPUGraphAlgorithmsTopology`.

```ts
import {GPUNetworkNoding} from '@luma-contributors/analysis/gpu-network';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';

declare const inputs: ConstructorParameters<typeof GPUNetworkNoding>[0];
const overflowStorage = new GPUParameterBuffer(device, {id: 'noding-overflow', format: 'uint32', length: 1});
const uncertainStorage = new GPUParameterBuffer(device, {id: 'noding-uncertain', format: 'uint32', length: 1});
const buildOverflow = overflowStorage.importToGraph(graph);
const buildUncertainCount = uncertainStorage.importToGraph(graph);
const noding = new GPUNetworkNoding({...inputs, intersectionCapacity: 1 << 16,
  output: {...inputs.output, status: {overflow: buildOverflow, uncertainCount: buildUncertainCount}}});
graph.add(noding);
// Successfully read BOTH words after submission and require both to be zero before certifying CSR.
// noding.outputTopology carries these words and live node count to a nodedTopology matrix input.
// Require that matrix's sourceComplete != 0 AND converged != 0 before publishing derived scores.
async function requireCompleteNoding() {
  for (const diagnostic of [overflowStorage, uncertainStorage]) {
    const bytes = await diagnostic.buffer.readAsync();
    if (bytes.byteLength < 4) throw new Error('Missing noding diagnostic');
    const value = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getUint32(0, true);
    if (value !== 0) throw new Error('Noding overflow and uncertainCount must both be zero');
  }
}
```

Planar only: the snapping cells, `tolerance` and edge lengths are Euclidean, so a longitude/latitude
`spatialContext` throws. Project the lines to a planar frame first (for example `createGPULocalFrame`).

Limits: the tolerance merges end points only (end points that straddle a grid cell boundary stay separate),
and a line that stops near another line's interior is not connected to it. Crossings that should not
connect (bridges) cannot be excluded. Capacities are fixed, and `output.status.overflow` reports a truncated result.

#### How it computes

{/* lens:GPUNetworkNoding */}

::lens{scenario=gpu-network.network-noding rung=datum bind=page datum=12 caption="Inspect this noded piece: its length is about 969.4 metres."}

::lens{scenario=gpu-network.network-noding rung=kernel}

::lens{scenario=gpu-network.network-noding rung=graph}

### `GPUNetworkAudit`

For a decoded Overture extract, upload the
[`auditInput`](./overture-transportation-extract.md#audit-the-directed-extract)
physical-edge columns and direction masks before calling the audit. The extract
retains the directed CSR slots associated with each audit row.

Audit directed topology and return a GPU-resident issue table keyed to source node or
physical edge rows. Repair candidates are hints for source review. The audit leaves the
network intact. Geometric overshoot and undershoot searches require a separate geometry pass.

#### `GPUNetworkAudit` parameters

Import from `@luma-contributors/analysis/gpu-network`.

| Field | Type | Description |
|---|---|---|
| `id` (optional) | `string` | Contributor ID. Defaults to `network-audit`. |
| `network` | `GPUNetworkAuditNetwork` | Supply `{nodeCount, edges: {fromNodes, toNodes, lengths}}` or the full `GPUNetworkNodingOutput`. |
| `edgeDirections` (optional) | `GraphDataView<'uint32'>` | Bit 0 permits from-to travel and bit 1 permits to-from travel. Defaults to 3. A mask of 0 closes the road. |
| `edgeGroups` (optional) | `GraphDataView<'uint32'>` | Caller-established geometry and routing-attribute equivalence key per edge. Use `0xffffffff` for unknown equivalence. |
| `preservedNodes` (optional) | `GraphDataView<'uint32'>` | Nonzero for nodes that should remain, including intentional termini and boundaries where attributes change. |
| `maximumIterations` (optional) | `number` | Weak-component budget, 0–256. Defaults to 32. Zero skips nontrivial component solving. |
| `output` | `GPUNetworkAuditOutput` | Caller-owned issue columns and scalar status views. |

The audit uses physical piece rows, while the bidirectional CSR from noding has two route
slots per piece. Join edge IDs through `pieces.sourceFeatureRows` or `sourceFeatureIds` to
recover original features. A noding handoff retains live node and piece counts, build loss
diagnostics, and any supplied completeness certificates. Each packed nonempty count or loss
view contributes its first word. Completeness certificates and audit status destinations
each occupy a single packed `uint32` row.

Duplicate candidates share unordered endpoints, normalized directions, and a known
equivalence key. Use an unknown key for a self-loop unless the equivalence evidence accounts
for its oriented shape. Matches with insufficient evidence remain unresolved and can coexist
with parallel or duplicate evidence from other peers. Unresolved representatives contribute
to the reported degrees.

Each entity gets at most one issue row. `ids` contains the row number in its source table.
The domain of `issueFlags` identifies that table. Node issues precede edge issues, with each
group ordered by ascending source row. `relatedRows` holds the lowest equivalent source edge
for a duplicate, the lowest node in an island component when certified (or the node itself
when it has no open arcs), or `GPU_NETWORK_AUDIT_NONE` (`0xffffffff`). `degrees` is packed
`uint32x3` with physical, incoming, and outgoing degree for node rows and zero for edge rows.

| `GPU_NETWORK_AUDIT_ISSUE` bit | Domain | Meaning |
|---|---|---|
| `zeroLengthEdge` | Edge | The supplied geometric length is exactly zero. Inspect the source geometry. This can accompany `invalidEdge`. |
| `duplicateEdge` | Edge | Review the redundant row against its lowest equivalent source edge. |
| `parallelEdge` | Edge | Matching endpoints with distinct comparable directions or distinct known equivalence keys. Informational. |
| `invalidEdge` | Edge | An endpoint is out of range, the direction mask is invalid, or the length is negative or nonfinite. |
| `unresolvedEdgeMatch` | Edge | Endpoint matches lack equivalence or self-loop orientation evidence. Review geometry and routing attributes. |
| `dangle` | Node | Exactly one physical link. Review the termination in context. |
| `pseudoNode` | Node | Two distinct neighbors and compatible through directions. Review carried attributes and restrictions before contraction. |
| `oneWayDeadEnd` | Node | Open arrivals from other nodes with no open departure to another node. |
| `oneWaySource` | Node | Open departures to other nodes with no open arrival from another node. |
| `island` | Node | Outside the largest weak routing component or without open incident arcs. |
| `legalTerminus` | Node | A caller-preserved degree-one node. Informational and suppresses dangle and one-way endpoint hints. |

Physical degree uses valid edges, including closed roads, with one representative per
confirmed duplicate group. A loop contributes two physical incidences and its permitted arcs
contribute to directed degree. Arrivals and departures from other nodes exclude loops.
Weak connectivity uses open representatives, including otherwise valid zero-length links,
and ignores direction. Ties for the largest component go to the smallest component root.
When the budget prevents convergence, the audit still includes local diagnostics and islands
independently established by the absence of open incident arcs.

Read only the first `status.count` rows. `status.requiredCount` counts classified rows before
truncation and `status.overflow` signals a truncated prefix. `status.converged`,
`status.iterationCount`, and `status.iterationLimitReached` describe the weak-component stage.
`status.invalidCount` counts invalid live edges and optional `status.unresolvedCount` counts
unresolved representative edges before output truncation. `status.inputIncomplete` signals
inherited loss, a supplied certificate other than one, or the absence of both an outer
certificate and sufficient outer loss diagnostics. Treat the report as exhaustive only when
`status.complete` is one. Inherited loss, invalid records, budget exhaustion, unresolved
matches, and output overflow all clear that certificate.

Capacities are at most 1,048,576 node slots, 1,048,576 physical edge slots, and 2,097,152 output
rows. Positive edge capacity requires at least one node slot. Device storage-binding limits
also apply. Capacities, the selected views, and the iteration budget are fixed at construction.
View contents may change between frames. Provide geometric lengths measured in the caller's
coordinate system. The audit consumes no positions and applies no geometric tolerances or
coordinate transformations. Source geometry, provenance, and route views in a full noding
handoff must use storage separate from the output.

#### How it computes

Stable edge grouping, reductions, and issue compaction use `GPUSort`, `GPUReduction`, and
`GPUScan`. The weak-component stage uses the shared gated forest helper with
`addGPUGraphAlgorithmsConnectedComponents`. For the diagnostic concepts, see
[GRASS `v.clean`](https://grass.osgeo.org/grass85/manuals/v.clean.html) and
[GRASS `v.net.components`](https://grass.osgeo.org/grass85/manuals/v.net.components.html).

{/* lens:GPUNetworkAudit */}

### `GPUNetworkLineGraph`

Convert directed road edges into line-graph nodes and legal turns into arcs costed by travel and turn time.

::lens{scenario=gpu-network.network-line-graph rung=result caption="Compare road-edge midpoints linked by 5,635 legal turns; U-turns are excluded."}

Maximum: `topology` has at most `getGPUNetworkLineGraphMaximumEdgeCount(device)` (16777216 on a default device) edges, or `getGPUNetworkLineGraphMaximumGeodesicEdgeCount(device)` (8388608) with a great-circle `spatialContext`, because the edge direction vectors take 8 or 16 bytes per edge.

Turn-restricted routing as a line graph in CSR form: one node per directed edge of the road network and
one arc per allowed turn. The arc cost is `weights[next]` plus a turn cost from the turn angle: a base
`turnCostPerRadian`, extra left and right costs, a U-turn cost or ban, and optional `bannedTurns` pairs. Props:
`topology` (with `nodePositions`), per-frame `parameters`
(`getGPUNetworkLineGraphParameterValues`), and `output`: a line-graph `topology` (`offsets`,
`neighbors`, `weights`, sized to the compile-time arc capacity, rows past the arc total hold
`0xffffffff` and -1), `arcCount` and the required `status.overflow`. Edge rows past `offsets[nodeCount]` get no arcs. `output.topology` is the `topology` of
`GPUNetworkReachability` and `GPUNetworkCostMatrix` unchanged; to route from an origin, start at the
out-edges of the origin node at their own weight. With a great-circle `spatialContext` positions are degrees and the turn
angle is measured between the great-circle arrival bearing of the incoming edge and the departure
bearing of the outgoing edge at the turn node, so turns are not skewed by the east-west stretch of
degrees. The active `bannedTurns` pairs are sorted by `fromEdge` on the GPU every frame and each turn
binary-searches them, so city-scale restriction sets cost `O(log bans)` per arc. The turn angle special-cases a
zero dot product because Metal returns the wrong sign for `atan2(y, -0.0)`. Start helpers and node
costs are not provided.

Pack the turn cost and angle thresholds with
`getGPUNetworkLineGraphParameterValues({turnCostPerRadian: 2, straightAngleRadians: 0.5, uTurnAngleRadians: 2.9})`.

The line-graph packer requires costs and angles finite after float32 conversion; ordinary costs
(`turnCostPerRadian`, `leftTurnCost`, `rightTurnCost`) and angle thresholds are nonnegative. Angles are
radians; costs use the same unit as `topology.weights` (`turnCostPerRadian` is cost per radian).
`bannedTurnCount` must be a uint32 integer exactly representable in float32, also no greater than
half the `bannedTurns` view length. Finite negative `uTurnCost` bans U-turns; accepted negative
float32 subnormal bans encode as the normal `-1` sentinel to survive devices that flush subnormals.
A negative value that rounds to zero is rejected.

Optional `output.turnPenalties` has one float32 row per arc-capacity slot, aligned with
`output.topology.neighbors`; padding is -1. It publishes the turn cost before adding the following
edge's base cost, preserving small penalties alongside large costs. Pass its read-back column to
`prepareGPUNetworkPointRoutingTurns` for fractional-edge routing. All requested penalty rows are
rewritten on each encoding, and the extra output requires its own disjoint buffer.

#### How it computes

{/* lens:GPUNetworkLineGraph */}

::lens{scenario=gpu-network.network-line-graph rung=datum bind=page datum=5 caption="Inspect this turn: its next edge is 1836, with cost about 44.8 seconds."}

::lens{scenario=gpu-network.network-line-graph rung=formula}

::lens{scenario=gpu-network.network-line-graph rung=kernel}

::lens{scenario=gpu-network.network-line-graph rung=graph}

{/* parameters: GPUNetworkLineGraph generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUNetworkLineGraph` parameters

Import from `@luma-contributors/analysis/gpu-network`: `GPUNetworkLineGraph`.

- Packer: `getGPUNetworkLineGraphParameterValues(settings?)`, writes `GPU_NETWORK_LINE_GRAPH_PARAMETER_LENGTH` (8) `float32` values.

Parameter-buffer settings packed by `getGPUNetworkLineGraphParameterValues`:

| Field | Type | Description |
|---|---|---|
| `turnCostPerRadian` (optional) | `number` | Cost per radian of absolute turn angle, so a right angle costs `turnCostPerRadian * pi / 2`. Defaults to 0. |
| `leftTurnCost` (optional) | `number` | Extra cost of a left turn (counter-clockwise, `angle > straightAngleRadians`). Defaults to 0. |
| `rightTurnCost` (optional) | `number` | Extra cost of a right turn (clockwise, `angle < -straightAngleRadians`). Defaults to 0. |
| `uTurnCost` (optional) | `number` | Cost of a U-turn (absolute angle at or above `uTurnAngleRadians`), replacing the angle cost. A negative value bans U-turns. Defaults to -1 (banned). |
| `straightAngleRadians` (optional) | `number` | Absolute angle in radians below which a turn counts as straight for left and right extras. Defaults to 0.5. |
| `uTurnAngleRadians` (optional) | `number` | Absolute angle in radians at or above which a turn is a U-turn. Defaults to 2.9 (about 166 degrees). |
| `bannedTurnCount` (optional) | `number` | Number of active banned turns, exactly representable in float32 and below 2^32; at most half the length of `bannedTurns`. Defaults to 0. |

{/* /parameters */}

### `GPUNetworkTimeRouting`

Compute earliest arrivals over directed transitions between expanded routing states. The
GPU route accepts 1–256 states, 0–4,096 transitions and 0–65,536 transition sweeps per solve.
The default sweep budget equals the state count. Use affine durations or 2–256 piecewise arrival
samples per transition for FIFO costs. Use `schedule` for departure windows or transit timetables.
Departure times, costs and arrivals use a consistent caller-chosen time unit.

For forbidden edge sequences, call `prepareGPUNetworkRestrictionStates({nodeCount, edges, restrictions})`
with directed `[source, target]` tuples and restrictions expressed as sequences of original edge
indices. Use `formats.stateVertices` (`uint32`) with `stateCount` rows and `formats.transitions`
(`uint32x2`) with `transitionCount` rows to upload the packed state and transition arrays as graph
views. Gather transition costs using `originalEdges` and choose the source state using
`initialStates[sourceVertex]`. See the [restriction-state column layouts](./network-movement-coverage.md#restriction-state-preparation).

For decoded Overture road geometry and static turn rules, see
[Overture transportation extracts](./overture-transportation-extract.md).

#### Routes with departure windows or timetables

Set `schedule` on `GPUNetworkTimeRouting`, `GPUNetworkTimeRoutingOperation`,
`CPUNetworkTimeRoutingOperation` or `computeNetworkTimeRoutingOnCPU`. Supply a
`schedule.temporalContext` with `encoding: 'float32-relative'`, a bigint `epoch`, a caller-chosen
`unit` and `axis: {kind: 'irregular'}`. Use the same clock for the query departure, both columns
of `costs` and the reported arrivals. Choose a local origin to keep adjacent event times
distinguishable in float32. Set `schedule.maximumIterations` to override the sweep budget.
Omit the FIFO options `costModel`, `samplesPerTransition`, `waitingPolicy` and `maximumRelaxations`
when supplying `schedule`.

| `schedule.kind` | Packed `float32x2` costs in transition order |
| --- | --- |
| `'time-windows'` | Two rows per transition, `[opening, arrivalIfOpening]` and `[closing, arrivalIfClosing]`. Boarding includes both endpoints. Arrival varies linearly within the window and can decrease with departure time. The solver compares the earliest boardable time with the closing time. A zero-width window is an exact departure and both arrivals must agree. |
| `'transit-timetable'` | One `[departure, arrival]` row per directed leg. Each row is an independent boarding option, in any order. A later service can arrive earlier. A rider can board if they reach its source state by departure, including a same-time transfer. |

Use parallel transitions for disjoint windows or multiple services. Zero-width windows let
discrete legs share a graph with continuous walking or road windows. Add caller-prepared states
and transitions to model transfer constraints. Times must be finite and nonnegative. Each
arrival must be at or after its departure, and each closing time must be at or after opening.

The solver permits waiting at every state and evaluates wait and travel arcs on demand.
An earlier arrival can wait for every departure available to a later arrival, so the solver
keeps one label per state. Equal-duration window endpoints at the backend's working precision
use boarding time plus duration directly. The GPU uses one cooperative 64-lane workgroup and
eight storage bindings for the solve. Transition scan order selects predecessors on strict
arrival improvements. Equal arrivals at the requested physical destination select the lowest
state index.

`output.arrivals` uses the original schedule clock. Optional `output.elapsedTimes` reports
duration from the query departure. Both use `+Infinity` for unreached states. Boarding compares
stored absolute labels with departures, using float32 on GPU and float64 on CPU. Interpolation
can round a mathematically late arrival to the departure time and admit that transfer on either
backend. Convergence certifies results at the backend's working precision. CPU output time
columns are published as float32.

Check the first two `summary` words, valid and converged, before treating an infinite arrival
as conclusive. The remaining words hold the best destination state and arrival bits. Invalid
schedule rows invalidate the query even when their departures were missed. Invalid input writes
missing outputs, `invalidCount = 1` and zero stopping flags. A valid budget exit publishes the
incumbents and sets `iterationLimitReached = 1`. The optional `iterationCount` includes the
final unchanged sweep. Buffer contents can change on each submission. Schedule settings,
view shapes and optional destinations are fixed at construction.

Supply prepared service legs and any walking or transfer rules. Pass the same schedule clock
and cost rows to [`GPUNetworkTravelTimePercentiles`](./network-time-geography.md#prepared-schedules)
to rank travel times over a regular window of departures.

For directed walking connections to scheduled rides, see
[walk access and egress for timetable routes](#walk-access-and-egress-for-timetable-routes).

#### Prepare a transit timetable

Import `prepareGPUNetworkTransitFeed` and the `NetworkTransitFeedProps` and
`NetworkTransitFeedResult` types from `@luma-contributors/analysis/gpu-network`. Pass parsed
GTFS-style `stopIds`, `trips` and `stopTimes`, with optional `serviceCalendars`,
`calendarExceptions` and `frequencies`. Select at least one service date in `serviceDays`.
Include an earlier service date if its after-midnight trips should appear. For each unique
`YYYYMMDD` date, provide `epoch` as signed 64-bit bigint UTC seconds at local noon minus 12
elapsed hours, using the agency time zone and its daylight-saving rules. Epochs must increase
in service date order. Weekly calendars use inclusive date ranges. A dated exception overrides
the weekly flag and can define service on its own. Each trip must name a service defined in
the calendar or exceptions.

Use whole seconds or time strings such as `25:05:10` for stop times. Each trip needs at least
two events with distinct `stopSequence` values and nondecreasing times in sequence order.
The helper emits one transition from each permitted boarding to every later permitted
alighting on the same trip instance. It uses departure time to board and arrival time to
alight. `pickupType` and `dropOffType` accept `0` (ordinary service, the default) and `1`
(prohibited). A rider can stay aboard through restricted stops.

Frequency windows require `exactTimes: 1` and a positive whole-second `headwaySeconds`.
Windows for a trip cannot overlap. Departures start at `startTime` and repeat strictly before
`endTime`, including when the end falls on the headway grid. Other stop events retain their
offsets from the template trip's first departure. Frequency windows replace the template's
standalone departure.

The result contains fresh `stateVertices` (`uint32`), `transitions` (`uint32x2`) and `costs`
(`float32x2`) arrays. Use `formats`, `stateCount` and `transitionCount` to upload the arrays,
and pass the returned `schedule` to the router. Each index in the lexicographically sorted
`stopIds` gives both a state and its physical vertex. The returned `schedule.temporalContext`
uses irregular `float32-relative` seconds with the earliest supplied service-day origin as its
epoch. Express query departures on that same clock. The helper accepts 1–256 stops and at most
4,096 transitions across all selected dates. The origin span and timetable labels are bounded
by `2^24` seconds, so every whole second in `[0, 2^24]` is representable. Invalid inputs or
capacity violations throw. A selection with no active trips still returns the declared stop
states and zero transitions.

The helper retains parallel rides and sorts rows by source state, destination state, departure
and arrival. An explicit timetable with the same ordered rows uses the same predecessor
indices. One state per stop allows zero-time same-stop transfers. Supply a separate routing
graph for walking connections, minimum transfer times or prohibited transfers. Feed acquisition,
CSV parsing, missing-time interpolation, request-based service, inexact headways and larger
routing graphs are outside this helper's scope.

The [Node spec](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-network/network-optimization/time-routing-schedule/transit-feed.node.spec.ts)
and [WebGPU spec](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-network/network-optimization/time-routing-schedule/transit-feed.spec.ts)
compare the packed input and routing outputs with a hand-expanded timetable and synthetic
cases for exceptions, overnight trips, overtaking and exact boarding boundaries.

#### Prepare a timetable from local GTFS text

Import `prepareGPUNetworkTransitFeedFromText` and the `NetworkTransitFeedTextProps` type from
`@luma-contributors/analysis/gpu-network`. Await `prepareGPUNetworkTransitFeedFromText({serviceDays, tables})`
with table filenames as keys and decoded CSV text as values.

| File | Columns used |
| --- | --- |
| `stops.txt` | `stop_id` |
| `trips.txt` | `trip_id`, `service_id` |
| `stop_times.txt` | `trip_id`, `stop_id`, `stop_sequence`, `arrival_time`, `departure_time`, optional `pickup_type` and `drop_off_type` |
| `calendar.txt` (optional) | `service_id`, `start_date`, `end_date`, `monday` through `sunday` |
| `calendar_dates.txt` (optional) | `service_id`, `date`, `exception_type` |
| `frequencies.txt` (optional) | `trip_id`, `start_time`, `end_time`, `headway_secs`, `exact_times` set to `1` on every row |

Headers are case-sensitive and can appear in any column order. Extra columns are ignored.
The loaders.gl reader handles comma-delimited records with quoted fields and supports LF and
CRLF record endings within the same table. IDs retain their text, including leading zeros.
An empty stop ID is invalid, including a quoted empty ID. A terminal line ending closes the
preceding record. Supply well-formed CSV because the synchronous reader exposes only some
syntax diagnostics.

Supply both arrival and departure times at every stop. Overnight labels such as `25:05:10`
stay on the service-day clock. Each trip needs at least two stop events and a service defined
by the weekly calendar or dated exceptions. Header-only optional tables supply zero rows.
Pickup and drop-off codes accept `0` or `1`, with blank or omitted fields defaulting to `0`.
Frequency headways must be positive whole seconds. The frequency end is exclusive, including
when the end falls on the headway grid.

Supply `serviceDays` with the signed 64-bit bigint UTC-second origins required by the structured
helper. The adapter uses the same packer and returns the same `NetworkTransitFeedResult` for
equivalent rows, including the stop order, packed transition and cost rows, and schedule clock.
The packer allows 1–256 stops, at most 4,096 transitions and whole-second labels through
`2^24`. The caller handles feed acquisition and timezone resolution. Missing-time interpolation,
request-based service, inexact headways and larger routing graphs are outside the adapter's scope.

#### Walk access and egress for timetable routes

Import `prepareGPUNetworkMultimodalTransfer`, `uploadGPUNetworkMultimodalTransfer` and
`readGPUNetworkMultimodalJourney` from `@luma-contributors/analysis/gpu-network`. Pass the
result of `prepareGPUNetworkTransitFeed` as `timetable` to the preparer. Supply `access`
links from the walking origin to boarding stops and `egress` links from alighting stops to
the walking destination. Optional `transfers` link `fromStopId` on the alighting side to
`toStopId` on the boarding side. All links are directed. Each link supplies `walkSeconds`
and can add `modeChangeSeconds`, which defaults to zero. A same-stop change of vehicle
requires an explicit link even when it takes zero seconds. A through ride retains one leg
across intermediate stops. Set `directWalkSeconds` to include a walk-only alternative,
which wins equal destination arrivals. Other ties keep the first improving predecessor.

The helper accepts one origin, one destination and 1–127 stops, with separate boarding and
alighting states for each stop. Include at most 4,096 transitions across rides and walking
links. Times and durations are whole seconds in `[0, 2^24]` on the timetable's irregular
relative clock. The sum of walking and mode-change seconds on each link must fit that range.
`maximumIterations` allows 0–65,536 sweeps and defaults to `stateCount`, including the final
unchanged sweep. The caller supplies static walking costs and permitted transfers.

The returned `stateVertices` and `endpoints` are `uint32`, `transitions` is `uint32x2`, and
`costs` has two `float32x2` rows per transition. The returned `schedule` uses `'time-windows'`.
Transit rows use exact departure windows and walking rows have constant duration through
the last feasible departure on the clock. Keep the packed arrays and `transitionDetails`
together through routing and readback.

Call `uploadGPUNetworkMultimodalTransfer(device, prepared)` to bind the four caller-owned GPU
vectors by name in `GPUNetworkTimeRoutingOperation`, or import their chunks as graph views
for `GPUNetworkTimeRouting`. Empty transition and cost columns retain zero logical rows over
one eight-byte backing row each. Supply `prepared.schedule` and a one-row `float32` departure
in seconds on the same clock. Call `destroy()` on the upload after its consumers finish.
For CPU-resident data, pass the packed arrays and departure directly to
`computeNetworkTimeRoutingOnCPU`.

Decode `arrivals`, `predecessorTransitions` and `summary` with
`readGPUNetworkMultimodalJourney(prepared, readback)`. A settled journey returns its legs
in traversal order with departure, arrival and pre-boarding wait. Transit legs retain their
input timetable row. The decoder checks the destination summary against its arrival label
and checks each settled predecessor against transition direction, boarding deadline,
scheduled arrival or walking duration. A complete unreachable result returns `Infinity`
and no legs. A valid budget exit reports `iterationLimitReached = 1` and leaves the legs
empty. A finite arrival in that case is an incumbent. Invalid routing input reports
`invalidCount = 1`.

Use the same graph to [rank travel times across a regular departure window](./network-time-geography.md#prepared-schedules).

### `GPUNetworkCostTable`

Search every node within a cost limit and store each reachable target and its cost in one sparse CSR table.

::lens{scenario=gpu-network.network-cost-table rung=result caption="Follow the start intersection's row of the 30-second table, which stores 23,449 entries network-wide."}

Precomputes a bounded all-pairs cost table of a static directed network, in the spirit of the UBODT
of fast map matching (Yang and Gidofalvi 2018). Row `u` lists every node `v` whose shortest-path cost
from `u` is finite and at most `costLimit`, `u` itself included at cost 0, as a CSR (`offsets`,
`targets`, `costs`) with ascending `targets`, so a consumer finds a cost by binary search of the row.
When `status.complete` is nonzero, the table is exact up to its limit: a target missing from a row
is farther than `costLimit` or unreachable.

To build and match in one graph, supply `output.builtCostLimit` and `output.status.complete` when
constructing `GPUNetworkCostTable`. Its `outputTable` getter provides the CSR, captured cutoff and
completion word as borrowed graph views when both destinations are supplied. Add the table producer
to the graph and pass `routeTable: table.outputTable` to `GPUMapMatching`.

Import the descriptor type `GPUNetworkCostTableResult` from `@luma-contributors/analysis/gpu-network`.

The contributor and both operation forms capture named budgets and port fields at construction.
Later changes to the caller's props do not change the validated command graph; buffer contents
remain per-frame inputs. Status words must occupy distinct storage even on class-instance bags.

- Props: `topology` (with `weights` as the travel cost), `costLimit` (one row, per frame), `laneCount`,
  `maximumIterations`, `localIterations` (default 16) and `output`: `offsets` (`nodeCount + 1` rows),
  `targets` (its length is the entry capacity), `costs` (same length) and optional
  `status.overflow`, `status.requiredCount`, `status.converged` and `status.complete`.
  The one-word `status.complete` is 1 only when every batch converged without capacity overflow;
  it can be requested alone and is the word to forward to map matching.
  Optional `status.iterationLimitReached` is `1 - converged` and can be requested alone. It reports
  round-budget exhaustion independently of capacity overflow. On a budget exit, retained CSR rows
  remain consistent, and `requiredCount` counts entries found so far; it is not a certificate of
  the full table size. The CPU twin searches to completion when `maximumIterations` is omitted;
  an explicit round budget binds the CPU search too. Local hops default to 16. On a budget exit it
  publishes its incumbents and sets `iterationLimitReached` when its frontier remains nonempty.
  CPU scheduling is deterministic per source; GPU lane packing and scheduling can change partial
  incumbents near the budget boundary. Both forms report convergence independently of capacity.
  Completeness also requires no capacity overflow: on the nine-node unit chain, capacity 3 after
  convergence gives `converged=1, overflow=1, complete=0`, while capacity 81 gives
  `converged=1, overflow=0, complete=1`.
  All scalar ports reset
  on each encoding and need separate physical buffers from inputs and other outputs.

- Method: source nodes are searched `laneCount` at a time with one lane-expanded
  `GPUNetworkReachability` per batch into one scratch block, then a per-lane count, a single-workgroup
  scan of the batch's lane counts on top of a GPU running entry cursor (which writes the batch's
  `offsets` rows), and a per-lane ordered fill. The batch index never reaches the shader, so every
  batch shares pipelines. Converged costs are the f32 fixpoint of reachability and are identical for
  every `laneCount`. Partial incumbents can vary before convergence. The CPU table rounds every
  path addition to float32 by default before the inclusive cutoff test, preserving membership when a CPU
  table feeds GPU matching; for example, float32 `0.1 + 0.4` is admitted at cutoff `0.5`.
- Capacity: entries past `output.targets.length` are dropped and `offsets` are clamped, so a reader
  always sees a consistent, possibly truncated CSR. `status.overflow` is 1 and `status.requiredCount`
  is the exact entry count (saturating at `0xffffffff`) for the grow loop. `GPUMapMatching` uses bounded A* whenever
  `routeTable.status.complete` is zero or absent. Bounded A* reports its own route-budget limits.
- Scaling: each batch sweeps its `laneCount x nodeCount` scratch block, so work and memory traffic are
  `O(laneCount * nodeCount)` words per batch and
  `O(ceil(nodeCount / laneCount) * laneCount * nodeCount)` words per build including padding,
  plus the searches (quadratic overall because `laneCount <= nodeCount`).
  Build once and reuse while topology and distance weights are static; the table holds only
  entries within the horizon recorded by optional `output.builtCostLimit` (one float32 word).
  For a replay graph, import the retained word as `routeTable.builtCostLimit` alongside the CSR
  and completion word.
  Rebuild after changing topology, edge lengths, or increasing the certified horizon. The CPU
  result also returns `builtCostLimit`, captured for that build. In pure CPU matching,
  `routeTable.builtCostLimit` takes precedence over legacy `routeTable.costLimit` when both
  are supplied, including when a table result is spread into the input. If a table was built
  at limit 1 and the live search request is later raised to 10, its captured coverage remains 1:
  a hop allowance above 1 uses fallback A*, until a new table is built and certified. Editing
  the request cannot create the entries omitted by the earlier build.
  The largest scratch binding is the two frontier queues: `8 * laneCount * nodeCount` bytes.
  Every topology and output view must also fit its storage binding.
- Compile cost: every round of every batch is an unrolled command node, `2 + batchCount * (6 + maximumIterations)`
  nodes, plus one per batch when `status.converged`, `status.iterationLimitReached` or `status.complete`
  is requested, plus one fixed command when `output.builtCostLimit` is requested. Thus the
  retained-horizon example with two nodes, two lanes, three rounds and complete tracking needs
  13 commands (12 without horizon capture). The command budget is 32,768 nodes. Include this
  capture command when checking the budget; reserve one additional command if an older
  `estimatedCommandNodeCount` omits it. For example, 50,000 nodes with 128 lanes and 64 rounds
  use 27,764 commands with completeness tracking and built-horizon capture and 51,200,000 frontier bytes, below a 128 MiB binding.
  Lane count must be supplied explicitly for this example. At 100,000 nodes and 64 rounds, no lane count
  fits both limits: at most 167 lanes fit the frontier, but at least 217 are needed for commands with
  completeness tracking. Lowering the rounds may produce an incomplete table; check `status.complete`.

```ts
import {GPUNetworkCostTable, GPUMapMatching} from '@luma-contributors/analysis/gpu-network';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import type {GPUCommandGraph} from '@luma.gl/graph/api';

// Build and replay are separate graphs. Import the SAME retained table allocations once per graph.
declare const tableGraph: GPUCommandGraph;
declare const matchingGraph: GPUCommandGraph;
declare const tableInputs: ConstructorParameters<typeof GPUNetworkCostTable>[0]; // tableGraph views
declare const matchingInputs: ConstructorParameters<typeof GPUMapMatching>[0]; // matchingGraph views
declare const retainedTable: Pick<NonNullable<typeof matchingInputs.routeTable>, 'offsets' | 'targets' | 'costs'>;
const builtLimit = new GPUParameterBuffer(tableGraph.device, {id: 'table-built-limit', format: 'float32', length: 1});
const tableComplete = new GPUParameterBuffer(tableGraph.device, {id: 'table-complete', format: 'uint32', length: 1});
tableGraph.add(new GPUNetworkCostTable({...tableInputs, id: 'street-table',
  output: {...tableInputs.output, builtCostLimit: builtLimit.importToGraph(tableGraph),
    status: {...tableInputs.output.status, complete: tableComplete.importToGraph(tableGraph)}}}));
matchingGraph.add(new GPUMapMatching({...matchingInputs, routeTable: {...retainedTable,
  builtCostLimit: builtLimit.importToGraph(matchingGraph),
  status: {complete: tableComplete.importToGraph(matchingGraph)}
}}));
// Submit/await tableGraph first; retain its buffers while replaying matchingGraph.
// tableInputs.topology.weights must equal the lengths matchingInputs measures, in the same units.
// Rebuild for changed topology/lengths or an increased certified horizon; changing the request
// alone cannot enlarge a retained table's guarantee. Missing entries are definitive only at complete=1.
```

#### How it computes

{/* lens:GPUNetworkCostTable */}

::lens{scenario=gpu-network.network-cost-table rung=datum bind=page datum=1088 caption="Inspect the start row: offsets 21,357 to 21,373 delimit 16 entries."}

::lens{scenario=gpu-network.network-cost-table rung=formula}

::lens{scenario=gpu-network.network-cost-table rung=kernel}

::lens{scenario=gpu-network.network-cost-table rung=graph}

### `GPUMapMatching`

Rows are bounded by min(floor(bindingBytes / 12), 16,777,215). Optional
output.status.candidateOverflow mirrors intermediate-table overflow; routeOverflow counts dropped
route nodes. Fixed matched-row output `overflow` is always zero. Check intermediate loss before
treating a route as complete.

Match noisy GPS tracks to directed road edges with candidate edges, bounded route searches and a Viterbi decode.

In a great-circle context, both CPU and GPU matching project onto the same wrapped start-to-end
longitude arc and compare the projected candidate with both endpoints. A rounded distance tie
preserves an interior projection; ties between endpoint candidates select the start. The selected
fraction and snap distance therefore describe the same point, including for remote antimeridian
queries. Long edges still use the documented local projection approximation.

::lens{scenario=gpu-network.map-matching rung=result caption="Compare 3 simulated GPS tracks with their road-snapped runs; 137 of 139 fixes matched."}

Pass optional `spatialContext` in the settings of `getGPUMapMatchingParameterValues` to warn when finite positive `sigma` or `searchRadius` is below `10·Q` (16.97 m with the default sphere); see [Precision of longitude/latitude positions](../gpu-spatial-analysis/concepts.md#precision-of-longitudelatitude-positions).


The matching packer validates the **packed float32** values: all five settings must remain
finite, `sigma` and `beta` must be strictly positive after float32 packing, and `searchRadius`,
`routeFactor` and `routeSlack` must be nonnegative after packing. A finite JavaScript number
that packs to infinity, or a positive scale that underflows to zero, is rejected. The eight-word
record and its padding remain unchanged. Distances (`sigma`, `beta`, `searchRadius`, `routeSlack`)
use the context's length unit; `routeFactor` is dimensionless.

Maximums: `topology` has at most `getGPUMapMatchingMaximumEdgeCount(device)` (11184810 on a default device) edges and `entryCapacity` is at most `getGPUMapMatchingMaximumEntryCapacity(device)` (33554432); the default `entryCapacity` is capped there and `status.candidateOverflow` reports lost entries. The per-point scratch (candidates 12 bytes per candidate, the route table `candidateCount * (candidateCount + 1) * 4` bytes) must fit one storage binding: `positions` has at most `getGPUMapMatchingMaximumPointCount(device, candidateCount, hasTraversedEdges)` rows (466033 at 8 candidates on a default device, with `output.traversedEdges` the 20-byte hop table per point binds only at one candidate), and `getCommandNodes` throws a `positions rows must be at most ...` error past it. Lower `candidateCount` or split the tracks into several `GPUMapMatching` instances.

Hidden Markov model map matching of GPS tracks to a directed network (Newson and Krumm 2009). Per point,
up to `candidateCount` (at most 8, default 8: a directed edge row is one candidate, so the default keeps the
4 nearest two-way roads) distinct directed edges within `searchRadius` come from an edge grid
rebuilt every encoding (`cellSize` and `bounds` are compile-time). The emission is Gaussian on the
perpendicular distance (`sigma`) and the transition exponential on `|straight - route|` (`beta`). The route
is the rest of the current edge, a bounded A* search (it stops at `routeFactor * straight + routeSlack`,
exits early once every target is settled, and uses a `routeNodeBudget` node table) and the start of the
next edge; a route longer than `routeFactor * straight + routeSlack`, partial end edges included, is
infeasible. Viterbi runs one thread per track.

- Props: `positions`, `trackOffsets`, the network `topology` (`offsets`, `neighbors`, `nodePositions`;
  weights unused), `parameters` (`getGPUMapMatchingParameterValues`: `sigma`, `beta`, `searchRadius`, `routeFactor`, `routeSlack`, per
  frame), `candidateCount`, `cellSize`, `bounds`, `entryCapacity`, `routeNodeBudget`,
  `minimumFixSpacingSigmas`, `traversedEdgeCapacity` and `spatialContext`.
  The contributor, both operation forms and the track-quality recipe capture named model fields,
  bounds and port/status maps once, including inherited getters. Later props mutation does not
  alter compiled budgets; input buffer contents remain per-frame values.
- Local geographic snaps retain an interior projection when its haversine term ties the endpoint terms
  in float32. Local candidates are compared before converting those terms to distances, so inverse
  trigonometric rounding does not move a midpoint snap onto an endpoint. Distant queries retain
  central-angle comparisons to preserve resolution near antipodes.
- Fix spacing (`minimumFixSpacingSigmas`, compile-time, off by default): Newson and Krumm drop a fix
  within 2 `sigma` of the previous retained fix, so stationary or backward jitter does not look like a
  move. Pass 2 to do the same, measured with the frame's `sigma` and the context's distance. Without it
  a fix that jitters backward along a one-way edge has no feasible transition (the route would have to
  leave the edge and return within `routeFactor * straight + routeSlack`) and breaks the track. The
  first fix of a track is always kept and each later fix is measured from the last retained one. A
  dropped fix is never a candidate source or target and is unmatched in every output
  (`matchedEdges` is `GPU_MAP_MATCHING_NONE`, `breaks` is 0, it is not in `matchedCount`). Dropped fixes
  are not matched to the edge of their neighbors, so resample or interpolate them yourself if you need a
  value per fix.
- Score renormalization: the forward pass subtracts the best score of each step from every score of that
  step. This moves all candidates of a step equally, so the chosen path is unchanged, and it keeps the
  `float32` scores small over a track of any length (unnormalized, a 100000-fix track reaches 1e5 to 1e6,
  where one `float32` step is 0.008 to 0.06 and close candidates tie). `trackLogLikelihoods` adds the
  subtracted amounts back, as a whole part and a fraction, so it stays accurate to one `float32` rounding of
  its own magnitude; there is no option to set.
- Geodesic: with `spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}` positions
  and nodes are degrees and every distance (emission, straight line, edge and route lengths, and the
  distance parameters) is in the context's length unit (meters or kilometers); the A* heuristic stays consistent. `cellSize` and `bounds` stay in
  degrees, the candidate window widens in longitude by `1 / cos` of its highest latitude, and longitudes
  are unwrapped around the grid center, so give bounds across the antimeridian (for example 179.9 to
  180.1) for a network that crosses it.
- Outputs (`output`): `matchedEdges` (a directed CSR edge slot per point; `GPU_MAP_MATCHING_NONE` when unmatched),
  `matchedFractions` (unitless 0–1), `matchedOffsets` (physical distance from the start of each
  matched directed edge, in the context's length unit: planar coordinate units, or meters/kilometers
  for great-circle contexts; these are not compact row boundaries), `snapDistances`, `snappedPositions`, `breaks`,
  `trackLogLikelihoods`, `matchedCount`, `breakCount`, `traversedEdges`, `status.candidateOverflow`, `status.overflow` and `status.routeOverflow`. A break restarts
  the model where no transition is feasible or a point has no candidate (`breaks` value 1). A break
  where a route search into the point dropped nodes is a budget break (value 2): the route may exist
  but did not fit the table. `status.candidateOverflow` is 1 when the edge grid, route search or traversal recovery lost candidates; fixed matched rows fit, so `status.overflow` is zero, and
  `status.routeOverflow` counts the dropped route nodes (saturating at `0xffffffff`).
- Traversed route (`output.traversedEdges`, needs `traversedEdgeCapacity`): `matchedEdges` is the edge each
  fix snaps to; the route is the edges passed between fixes, including edges that no fix lands on. The
  caller owns `{edges, counts, status?: {overflow?, candidateOverflow?}}`: `edges` has `trackCount * traversedEdgeCapacity` rows and track
  `t` writes its list, in travel order, from row `t * traversedEdgeCapacity`; `counts[t]` is the number of
  entries the track needs, so a value above `traversedEdgeCapacity` tells how much capacity to allocate and
  rows past the capacity are not stored; traversal `status.overflow` is 1 only when a track's list
  exceeds capacity. Traversal `status.candidateOverflow` inherits grid/scoring loss and is also 1
  when recovery drops nodes or cannot reconstruct a hop; an unrecovered hop writes a
  `GPU_MAP_MATCHING_NONE` separator before its end
  edge. The list holds the first matched edge, then for each recovered hop the shortest-route edges followed by the
  next fix's edge, and nothing for a fix that stays on its edge ahead of the previous fix. One
  `GPU_MAP_MATCHING_NONE` entry separates sub-tracks after a break or an unmatched fix, so counting
  traversals skips it and invents no adjacency across the break. Each hop repeats the bounded search of the
  route kernel for the chosen candidates only, one thread per track in sequence, so it costs about one more
  route pass over the matched hops; it needs 20 bytes per point of scratch.
  [`GPUMapMatchedEdgeVolumes`](/docs/api/gpu-network/map-matched-edge-volumes) counts edge volumes over
  these lists. Forward both traversal status words; its required `output.status.candidateOverflow`
  marks retained volumes/movements as incomplete, and a requested nested transition candidate flag
  includes that loss. Missing matching completeness is refused; only fixed external sequences may
  assert `completeness: 'known-complete'`. With grid/scoring loss the counts are conditional on the
  retained match, not lower bounds on an exact match's per-edge counts. Without `traversedEdges`
  nothing changes.
- `routeTable` (optional): a `GPUNetworkCostTable` of the same network, built with `weights` equal to the
  edge lengths this contributor measures from the node positions (in the context's length unit), passed as `{offsets, targets, costs, builtCostLimit, status?: {complete}}`. A route search whose
  allowance (`routeFactor * straight + routeSlack` minus the tail of the source edge) is within the table's
  `builtCostLimit` reads its network costs by binary search of the source node's row, with no search and no node
  budget, so it is exact and never counted in `status.routeOverflow`. Searches above the limit, or all of
  them while the table's `complete` flag is zero or omitted, run the bounded A* search as before, so there is no cliff and
  no extra flag. Matched edges equal the A*-only results where A* is exact; route lengths differ only by f32
  rounding of the summed costs (about `2^-24` relative per hop). The table is built once and reused, which
  pays off for large track batches. Without `routeTable` nothing changes.
  In the build graph use `table.outputTable`. In a replay graph, import the retained horizon
  allocation as `routeTable.builtCostLimit` alongside the CSR views and `complete`. For the
  standalone CPU matcher, a supplied `routeTable.builtCostLimit` takes precedence over
  `routeTable.costLimit`.
- Route budget: a full node table keeps the open nodes with the best A* keys and drops the rest. A
  search needs about as many nodes as the street blocks between two samples. On a 100 m street grid the
  default 64 covers samples up to about 800 m apart and 128 up to about 1.1 km. At 1 km and 64 it still
  misses routes (80 of 227 in a mimic, 171 under the old drop-in-discovery-order policy, which reported
  nothing). Each miss is reported, so sample more densely or raise `routeNodeBudget` when `status.candidateOverflow` is
  set. CSR rows past `offsets[nodeCount]` are not part of the network.
- CPU twin: an explicitly supplied `routeNodeBudget` binds fallback and traversal-recovery searches,
  including dropped-node counts, budget breaks and traversal separators. Certified-table lookups
  binary-search only the source CSR row, independent of spare capacity. Without a budget CPU searches
  remain uncapped. A complete cost table within the hop allowance bypasses fallback search in
  both backends; traversal reconstruction still needs its own bounded search. CPU arithmetic is
  float64 outside the precomputed table, so boundary and tie differences remain documented.
- The route passes run per `(point, previous candidate)` work item, so Viterbi is a cheap recursion: on a
  New York scene the matching graph went from 923 to 30 ms at a budget of 64 (20 ms at 40), with identical
  results.
- Limits: distances are planar unless a great-circle `spatialContext` is given, and edges are straight
  segments in the coordinates, so on longitude/latitude they should be road-length. The bounded search is
  an approximation that can overestimate or miss routes when samples are far apart for the budget
  (always reported, see above), and the route table is `pointCount * k * (k + 1)` floats (checked against the storage binding limit, see Maximums). A two-way road needs both directions, and each takes a candidate slot.
  Exact routes and time-aware transitions are not provided.

#### How it computes

{/* lens:GPUMapMatching */}

::lens{scenario=gpu-network.map-matching rung=datum bind=page datum=40 caption="Inspect this GPS fix: it snaps about 25.05 metres to edge 418 without a break."}

::lens{scenario=gpu-network.map-matching rung=kernel}

::lens{scenario=gpu-network.map-matching rung=graph}

{/* parameters: GPUMapMatching generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUMapMatching` parameters

Import from `@luma-contributors/analysis/gpu-network`: `GPUMapMatching`.

- Packer: `getGPUMapMatchingParameterValues(settings)`, writes `GPU_MAP_MATCHING_PARAMETER_LENGTH` (8) `float32` values.

Parameter-buffer settings packed by `getGPUMapMatchingParameterValues`:

| Field | Type | Description |
|---|---|---|
| `spatialContext` (optional) | `GPUSpatialContext` | Spatial context of the positions; when it is longitude/latitude, a distance under 10 float32 quanta (about 17 m) logs a warning (see Precision of longitude/latitude positions). Does not change the packed values. |
| `sigma` | `number` | GPS noise standard deviation in the context's length unit. Must be positive. |
| `beta` | `number` | Scale in the context's length unit of `exp(-\|straight - route\| / beta)`. Must be positive. |
| `searchRadius` | `number` | Candidate search radius in the context's length unit. Edges farther away are not candidates. Values above `2 * cellSize` are clamped to `2 * cellSize` (on longitude/latitude, to the context's length unit equivalent of `2 * cellSize` degrees of latitude). |
| `routeFactor` (optional) | `number` | A route, including the partial edges at both ends, may be at most `routeFactor * straightDistance + routeSlack` long; longer routes are infeasible. Defaults to 3. |
| `routeSlack` (optional) | `number` | Additive route allowance in the context's length unit, see `routeFactor`. Defaults to 50 (50 m in meters; pass for example 0.05 with a kilometer context). |

{/* /parameters */}

### `GPUNetworkKFunction`

At most 92,682 events (`GPU_NETWORK_K_FUNCTION_MAXIMUM_EVENT_COUNT`), so that the uint32 unordered-pair counts cannot wrap.

Optional output.status.converged is one only when every shortest-path batch reaches a fixpoint;
iterationLimitReached is one if any batch exhausts its round budget. Snapping overflow remains a
separate status.

Count crash pairs by network distance band and return the network K value at each distance threshold.

::lens{scenario=gpu-network.network-k-function rung=result caption="Compare K for 58 snapped crashes against the seeded simulation minimum, mean and maximum."}

For `maximumSnapDistance` and `maximumDistance`, no warning is possible because the distance is a GPU view; see [Precision of longitude/latitude positions](../gpu-spatial-analysis/concepts.md#precision-of-longitudelatitude-positions).

Maximum: `rowsPerBlock * events` is at most 4294967295 (one 1-D dispatch), checked under the contributor's own ID. Each row block unrolls `maximumIterations + 6` command nodes; the read-only `estimatedCommandNodeCount` (an upper bound within 192 of the true count, which covers the snapping, reduction and scan primitives) must be at most 32,768, so raise `rowsPerBlock` or lower `simulationCount` or `maximumIterations` for large pattern counts.

Network-constrained Ripley K function (Okabe and Yamada; spaghetti `GlobalAutoK`). Events are snapped with
`GPUNetworkSnapping`, then multi-source reachability searches limited to `maximumDistance` run in blocks of
`rowsPerBlock` rows (which bounds scratch memory). The lane-expanded CSR is built once for all rows and
shared by every block, so `rowsPerBlock` trades only the node count of the relax and initialize passes
against scratch memory. Unordered pairs below each of `bandCount`
thresholds are counted with integer atomics and `K = 2 * pairs * L / n^2` (spaghetti's normalization;
multiply by `n / (n - 1)` for the Okabe-Yamada ratio form), with `L` the per-frame `networkLength`.
Optional envelope: `simulationCount` random patterns (Philox, an edge drawn proportional to its length
in two integer levels: edge lengths are quantized to 2^24 units of the longest live edge, a GPU
maximum, and summed inside chunks of 128 slots; the chunk totals, scaled against the largest chunk
total, get a second prefix sum; a draw picks a chunk and then an edge of it. Short edges keep their
share on large networks, and a wrong `networkLength` changes K but never the draw). Only the live CSR rows `0..offsets[nodeCount]` are snapped
to or drawn; `networkLength` is half the sum of their weights. Blocks and batches run at a fixed shape on
64-element-aligned sub-views and read their first row from a per-block info word, so every block
shares one set of pipelines.

- Props: `positions`, the network `topology` (with `nodePositions`), `maximumDistance`,
  `networkLength`, `maximumSnapDistance`, `parameters` (`getGPUNetworkKFunctionParameterValues`: seed and
  active simulations), `bandCount` (at most `GPU_NETWORK_K_FUNCTION_MAXIMUM_BAND_COUNT`), `simulationCount`,
  `rowsPerBlock`, `candidateCapacity`. For many events pass `candidateCapacity` (with `maximumSnapDistance`) so
  snapping uses the BVH join instead of scanning every edge per event; `output.status.overflow` is then required and
  is set when the snap candidates overflow (K is then inexact). `spatialContext` is passed to
  `GPUNetworkSnapping`: a great-circle context snaps longitude/latitude events in the context's length unit (give
  `weights`, `maximumDistance`, `maximumSnapDistance` and `networkLength` in that unit too).
  `kValues` and `envelope` are also in the context's length unit.
- Outputs (`output`): `kValues`, optional `pairCounts`, `envelope` (min, mean and max per band), `snappedEventCount`,
  `status.overflow` and `status.converged`.
- Counts and K are pinned to spaghetti 1.7.6. Parallel edges between the same two nodes count as one road,
  and the envelope is the plain min, mean and max (spaghetti scales the extremes by the threshold).
  192 events with 20 patterns on 97,000 edges took about 61 ms (181 ms before the shared CSR expansion
  and BVH snapping), of which about 41 ms is relaxation. Cross-K between two patterns is not provided.
  Open: a block of 192 rows produced no result in one explorer capture (not investigated, so keep
  `rowsPerBlock` near the 128 MB lane budget of `recommendLaneCount`), and snap-candidate overflow is
  reported only through `status.overflow`.


Prefer the instance-bound packer when updating an existing contributor: it enforces that
instance's actual compiled `simulationCount` before writing the destination. The standalone
form takes an optional third `simulationCount` bound (and fourth diagnostic `id`); without it,
it checks only the uint32 range, not the capacity of a particular compiled instance.
`activeSimulations` must be an integer in `[0, 4294967295]` and no greater than the supplied
compiled bound. Zero disables simulations, including for a zero-simulation instance; unused
simulation counts and K values are zero. It does not disable the observed-pattern result.

```ts
import {getGPUNetworkKFunctionParameterValues} from '@luma-contributors/analysis/gpu-network';
import type {GPUNetworkKFunction} from '@luma-contributors/analysis/gpu-network';

declare const contributor: GPUNetworkKFunction; // constructed with simulationCount >= 4
const settings = {seed: 2 ** 32 + 1, activeSimulations: 4};
const target = new Uint32Array(4);
const instanceValues = contributor.getParameterValues(settings, target);
const standaloneValues = getGPUNetworkKFunctionParameterValues(settings, undefined, 4);
// Both packets are exactly [1, 1, 4, 0]: seedLow, seedHigh, activeSimulations, padding.
const disabled = getGPUNetworkKFunctionParameterValues(
  {seed: 2 ** 32 + 1, activeSimulations: 0}, undefined, 0); // [1, 1, 0, 0]
```

Seeds are safe nonnegative integers below `2^53`; the low word is `seed % 2^32` and the high
word is `floor(seed / 2^32)`. Splitting before uint32 conversion preserves both words exactly.
A count above the compiled bound or uint32 range is rejected before modifying `target`.

#### How it computes

{/* lens:GPUNetworkKFunction */}

::lens{scenario=gpu-network.network-k-function rung=datum bind=page datum=7 caption="Inspect the 1,000-metre threshold: 278 unordered crash pairs give K of about 35,210.9 metres."}

::lens{scenario=gpu-network.network-k-function rung=formula}

::lens{scenario=gpu-network.network-k-function rung=kernel}

::lens{scenario=gpu-network.network-k-function rung=graph}

{/* parameters: GPUNetworkKFunction generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUNetworkKFunction` parameters

Import from `@luma-contributors/analysis/gpu-network`: `GPUNetworkKFunction`.

- Packer: `getGPUNetworkKFunctionParameterValues(settings, target?, simulationCount?, id?)`, writes `GPU_NETWORK_K_FUNCTION_PARAMETER_LENGTH` (4) `uint32` values.
  - `target` (`Uint32Array`): Optional destination of at least 4 elements.
  - `simulationCount` (`number`): Optional compiled maximum, checked before writing.
  - `id` (`string`): Instance ID for validation diagnostics.
- Packer: `instance.getParameterValues(settings)`, writes the `uint32` parameter view.

Parameter-buffer settings packed by `getGPUNetworkKFunctionParameterValues`:

| Field | Type | Description |
|---|---|---|
| `seed` | `number` | Random seed of the simulated patterns, an integer in `[0, 2^53)`. |
| `activeSimulations` | `number` | Number of simulated patterns evaluated, at most the compile-time `simulationCount`. The remaining patterns are skipped (their K values and counts are 0). |

{/* /parameters */}

### Rendering network contributor outputs

Node-aligned and edge-aligned outputs are plain `GraphDataView`s, so any renderer that binds
storage buffers can draw them without readback. Typical pairings are `GPUNetworkAnalyticsColumns`
normalized degree or component labels for color and size, `GPUNetworkReachability` `output.bands`
for isochrone color, `GPUNetworkNeighborhood` `output.nodeMask` for highlighting, and
`GPUNetworkPathExtraction` compact `ids` for path ranks. Rendering layers are not part of this
library; see the deck.gl and luma.gl documentation for GPU-buffer-backed layers.

### `GPUEdgeBundling`

Bend origin-destination lines toward shared corridors by iterating a density field, keeping both endpoints fixed.

::lens{scenario=gpu-network.edge-bundling rung=result caption="Compare 150 straight taxi flows with their bundled paths after 8 density iterations; endpoints stay fixed."}

Kernel-density edge bundling (KDEEB) as WebGPU compute, producing renderable polylines. Each edge
starts as a straight subdivision. Every iteration does four things:

1. Splats Epanechnikov weights of all control points into a fixed-point `atomic<u32>` density
   buffer.
2. Advects interior points one kernel radius along the bilinearly sampled normalized gradient.
3. Resamples each edge to uniform arc length and applies one Laplacian smoothing pass.
4. Anneals the radius by `lambda`.

Endpoints are pinned. Density is a storage buffer, so there is no float-renderable texture
requirement and no texture size cap.

Lengths are relative to a square work box computed on the GPU every encoding from live-edge
endpoints, so results are scale invariant. Dead edges (masked, out-of-range or non-finite) do not
bundle, and their path collapses onto the source position. Outputs (`output`):

- `paths`: `edgeCount * pointsPerEdge` `float32x2` rows, edge-major, in caller coordinates.
- `lineOffsets` (optional): for PathLayer binary attributes.
- `drawRecord` (optional): a four-word `drawIndirect` record `[pointsPerEdge, edgeCount, 0, 0]`
  for instanced line strips.

`pointsPerEdge` (2 to 64), `maximumIterations` (1 to 64) and `densityResolution` are
compile-time. When `parameters` is given, one gate node writes the indirect dispatches of every
iteration, so iterations beyond `activeIterations` dispatch nothing (the graph has `5 + 3 * maximumIterations`
nodes, plus one gate with `parameters` and one for `indices`). Each iteration reads its index from a
256-byte aligned iteration-info slot, so all iterations share one splat and one update pipeline. With a longitude/latitude `spatialContext`
`nodePositions` are longitude and latitude in degrees and longitude is
scaled by the cosine of the mid-latitude of the live endpoints (computed on the GPU, clamped at 0.01); the
output stays in degrees and endpoints are exact. Bundling measures nothing in physical units, so the
context's metric is not used, and data spanning the antimeridian is not supported. The per-frame
`parameters` view holds `[activeIterations, kernelRadius, lambda,
smoothing, stepScale]`; pack it with `getGPUEdgeBundlingParameterValues`. The edge list is
`sourceNodes` and `targetNodes` into `nodePositions`.

```ts
import {GPUEdgeBundling, getGPUEdgeBundlingParameterValues}
  from '@luma-contributors/analysis/gpu-network';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';

// inputs binds nodePositions, sourceNodes, targetNodes and caller-owned paths/lineOffsets/drawRecord.
declare const inputs: Omit<ConstructorParameters<typeof GPUEdgeBundling>[0], 'parameters'>;
const parameters = new GPUParameterBuffer(device, {id: 'bundling', format: 'uint32', length: 5,
  values: getGPUEdgeBundlingParameterValues({kernelRadius: 0.03}, 'uint32')});
graph.add(new GPUEdgeBundling({...inputs, pointsPerEdge: 16, maximumIterations: 15,
  densityResolution: 256, parameters: parameters.importToGraph(graph)}));
parameters.write(getGPUEdgeBundlingParameterValues({activeIterations: 6, kernelRadius: 0.05}, 'uint32'));
```


The packer's required `format` accepts exactly `'uint32' | 'float32'` and must match the
parameter buffer's format. `'uint32'` returns `Uint32Array`: word 0 is an integer iteration
count and words 1–4 hold float bit patterns. `'float32'` returns `Float32Array`, with all five
entries represented as floats. Literal arguments retain those precise return types; a
union-typed format returns `Uint32Array | Float32Array`:

```ts
import {getGPUEdgeBundlingParameterValues} from '@luma-contributors/analysis/gpu-network';

function packBundling(format: 'uint32' | 'float32') {
  return getGPUEdgeBundlingParameterValues({activeIterations: 6, kernelRadius: 0.05}, format);
}
const integerPacket: Uint32Array = getGPUEdgeBundlingParameterValues({kernelRadius: 0.03}, 'uint32');
const floatPacket: Float32Array = getGPUEdgeBundlingParameterValues({kernelRadius: 0.03}, 'float32');
```

Unknown runtime format values are rejected during host packing, before contributor construction;
the error lists both accepted formats. Do not use an unknown string to select a default branch.

The normalized-gradient schedule is chaotic in f32. The f32 CPU oracle matches below 1e-5 of the
box after one iteration, and only statistically after that. Gradients below four fixed-point
quanta are treated as zero so a lone edge does not drift.

#### How it computes

{/* lens:GPUEdgeBundling */}

::lens{scenario=gpu-network.edge-bundling rung=datum bind=page datum=10 caption="Inspect this flow: origin zone 5 connects to destination zone 2; its path starts at vertex 160."}

::lens{scenario=gpu-network.edge-bundling rung=iterations caption="Step through 5 key frames: the straight start, rounds 1, 2, 4, and the final output."}

::lens{scenario=gpu-network.edge-bundling rung=kernel}

::lens{scenario=gpu-network.edge-bundling rung=graph}

{/* parameters: GPUEdgeBundling generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUEdgeBundling` parameters

Import from `@luma-contributors/analysis/gpu-network`: `GPUEdgeBundling`.

- Packer: `getGPUEdgeBundlingParameterValues(settings, format)`, writes `GPU_EDGE_BUNDLING_PARAMETER_LENGTH` (5) `uint32` values.
  - `format` (`'uint32'`)
- Packer: `getGPUEdgeBundlingParameterValues(settings, format)`, writes `GPU_EDGE_BUNDLING_PARAMETER_LENGTH` (5) `float32` values.
  - `format` (`'float32'`)
- Packer: `getGPUEdgeBundlingParameterValues(settings, format)`, writes `GPU_EDGE_BUNDLING_PARAMETER_LENGTH` (5) `uint32 | float32` values.
  - `format` (`'uint32' | 'float32'`)

Parameter-buffer settings packed by `getGPUEdgeBundlingParameterValues(settings, format)` for `GPUEdgeBundlingSettings`:

| Field | Type | Description |
|---|---|---|
| `activeIterations` (optional) | `number` | Iterations to run, clamped to the compiled `maximumIterations`. Default: the compiled maximum. |
| `kernelRadius` (optional) | `number` | Initial kernel radius as a fraction of the work box side. Default 0.03. |
| `lambda` (optional) | `number` | Radius decay per iteration, clamped to `[0.5, 0.9]`. Default 0.85. |
| `smoothing` (optional) | `number` | Laplacian smoothing strength, clamped to `[0, 1]`. Default 0.5. |
| `stepScale` (optional) | `number` | Advection step multiplier. Default 1. |

{/* /parameters */}

### `GPUFlowAggregation`

Group origin-destination records by zone pair and rank the pairs by summed trips, with record counts per pair.

Construction captures only the active zone variant's literals, including lattice bounds and grid
dimensions for grid/hexagon zones, plus time-window, output and nested status maps. Later object
mutation cannot replace these settings or bindings. Writes to originally bound views remain live
across submissions, including view-backed bounds and active grid dimensions.

Use `getCommandNodes(graph)` to build the contributor. Binding and scratch preflight runs before
it declares resources. The former internal `validateBindings` class method is no longer exposed;
map-matched transition composition uses a private module helper with the same allocation-free
checks. Output layouts and command nodes are unchanged.

::lens{scenario=gpu-network.flow-aggregation rung=result caption="Compare 450 taxi records with the top 32 of 150 zone pairs; the highlight is the busiest pair."}

Maximum: `rows * maximumProbeCount` is at most 4294967295, so inputs above 2^24 rows need a `maximumProbeCount` below the default.

Origin–destination aggregation for flow maps. Each row's origin and destination are assigned to
square-grid cells, hexagons, or caller zone IDs. Rows are then grouped by zone pair through a
compile-time-capacity `GPUHashIndex`, counted and weighted with `GPUGroupAggregation`, and ranked by
two stable `GPUSort` passes. The result is a deterministic top-K list (weight descending, ties by
origin then destination zone) with zone columns, counts, and weights for an `ArcLayer`, plus
per-zone outgoing and incoming totals. An optional caller mask and per-frame time window
(`getGPUTimeWindowFilterParameterValues`) gate rows without recompiling. All results are in
`output` (a `GPUCompactOutput` plus the flow and zone columns). `output.status.pairOverflow` reports a full
pair table, also published as optional `status.candidateOverflow`. `status.overflow` reports only
top-K truncation (`requiredCount > ids.length`). `requiredCount` counts pairs retained in the table,
so it is a lower bound on the full requirement after pair-table loss.
For at most 65,535 zones, `output.ids` packs the origin/destination pair; above 65,535 zones it is
the lowest accepted source row for that pair, not a packed endpoint key. Always obtain endpoint
zone identities from `flowOriginZoneIds` and `flowDestinationZoneIds`, aligned to the compact prefix.

Filter source rows with `mask`; a zero weight still contributes an accepted row and can create a
zero-weight pair. The commute-flow website applies its minimum-workers threshold through this
mask. Its hover count describes retained pairs as “displayed flows” when the 160-pair display
capacity truncates the top list; the outgoing jobs total still covers all accepted rows. Pair-table
loss is reported separately as incomplete aggregation, and no rejected input creates a displayed
arrow. The hover shows “pending aggregation” until its count, both loss flags and displayed columns
have arrived; an unread status is never interpreted as loss or a zero flow count.

For grid and hexagon zones, `zones.activeGridSize` is a per-frame packed `uint32` `[columns, rows]`
clamped to `1..gridSize`, so `gridSize` becomes the compile-time capacity: zone IDs are row-major in the
active size, zone outputs keep capacity length with zeros past `columns * rows`, and pair keys use the
capacity zone count (`GPUFlowAggregationActiveGridSize`). Pair it with the per-frame hexagon `radius`.
`zoneOutCountExtent` and `zoneInCountExtent` (two `float32` rows `[min, max]`) hold the extent of the
nonzero per-zone counts (both 0 when none), usable directly as a layer extent buffer.

The time gate accepts the same three timestamp forms as `GPUTimeWindowFilter`, including exact
`Int64` words with a `uint32` word window. `sumOrder` defaults to `'sorted'`: rows are sorted by pair and by zone and each group is summed in a
fixed tree, so `output.flowWeights`, `output.zoneOutWeights` and `output.zoneInWeights` are bitwise reproducible, at the
cost of three sorts and scans per encoding (38 instead of 22 nodes). `'atomic'` uses float
compare-exchange addition and serializes when rows share a pair (1M rows on one pair: 12-17 s against
22 ms sorted); it is faster only when nearly every row has its own pair. The sorted pair sum runs one
256-lane workgroup per stored pair, dispatched indirectly from the stored-pair count, so with weights and
`'sorted'` `pairCapacity` is at most 2^23.

```ts
import {GPUFlowAggregation} from '@luma-contributors/analysis/gpu-network';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';

// inputs binds origins/destinations, optional weights/timeWindow and all compact/zone outputs.
declare const inputs: ConstructorParameters<typeof GPUFlowAggregation>[0];
declare const bounds: GraphDataView<'float32'>;
graph.add(new GPUFlowAggregation({...inputs,
  zones: {kind: 'hexagon', bounds, gridSize: [64, 48], radius: 250},
  pairCapacity: 8192, excludeSelfFlows: true}));
// Require successfully read count/overflow/pairOverflow before exposing the count-prefix columns.
```

#### How it computes

{/* lens:GPUFlowAggregation */}

::lens{scenario=gpu-network.flow-aggregation rung=datum bind=page datum=0 caption="Inspect the busiest pair: 3 records sum to 54,331 trips."}

::lens{scenario=gpu-network.flow-aggregation rung=formula}

::lens{scenario=gpu-network.flow-aggregation rung=kernel}

::lens{scenario=gpu-network.flow-aggregation rung=graph}

{/* parameters: GPUFlowAggregation generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

#### `GPUFlowAggregation` parameters

Import from `@luma-contributors/analysis/gpu-network`: `GPUFlowAggregation`.

- Packer: `getGPUTimeWindowFilterParameterValues(settings)`, writes `GPU_TIME_WINDOW_FILTER_PARAMETER_LENGTH` (8) `float32` values.
  - Import `getGPUTimeWindowFilterParameterValues` from `@luma-contributors/analysis/dataframe-analysis`.
  - Input port: `timeWindow.window`.
- Packer: `getGPUTimeWindowFilterWordParameterValues(settings)`, writes `GPU_TIME_WINDOW_FILTER_WORD_PARAMETER_LENGTH` (8) `uint32` values.
  - Import `getGPUTimeWindowFilterWordParameterValues` from `@luma-contributors/analysis/dataframe-analysis`.
  - Input port: `timeWindow.window`.

Parameter-buffer settings packed by `getGPUTimeWindowFilterParameterValues`:

| Field | Type | Description |
|---|---|---|
| `start` | `number` | Inclusive window start. |
| `end` | `number` | Inclusive window end. A window with `end < start` accepts nothing. |
| `startFadeDuration` (optional) | `number` | Ramp from 0 to 1 after `start`. Zero disables it, and a positive duration must pack to at least 2^-126. |
| `endFadeDuration` (optional) | `number` | Ramp from 1 to 0 before `end`. Zero disables it, and a positive duration must pack to at least 2^-126. |

Parameter-buffer settings packed by `getGPUTimeWindowFilterWordParameterValues`:

| Field | Type | Description |
|---|---|---|
| `start` | `number \| bigint` | Inclusive window start. |
| `end` | `number \| bigint` | Inclusive window end. A window with `end < start` accepts nothing. |
| `startFadeDuration` (optional) | `number` | Ramp from 0 to 1 after `start`. Zero disables it, and a positive duration must pack to at least 2^-126. |
| `endFadeDuration` (optional) | `number` | Ramp from 1 to 0 before `end`. Zero disables it, and a positive duration must pack to at least 2^-126. |

{/* /parameters */}
