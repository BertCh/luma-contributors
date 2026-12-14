// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
import {
  createTransientView,
  getViewBindingRange,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  type GPUNetworkTopology,
  validateGPUNetworkTopology,
  getGPUNetworkTopologyViews
} from '../../analysis-core/contracts/network-topology';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  validateSinglePackedView,
  validateGraphViewsBelongToGraph,
  validateGraphOutputsDisjointFromInputs,
  validateCapacity,
  validateViewLength,
  validateGPUStorageBindingByteLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';

import {
  decodeRouteColumns,
  sliceRouteColumns,
  readRouteWords,
  type GPUKShortestPathsByteReadback,
  type RouteReadbackWords
} from '../k-shortest-paths/k-shortest-paths-output';
/** Two private vertex/edge arrays bound the reference search's per-invocation memory. */
export const GPU_ALTERNATIVE_ROUTES_MAXIMUM_NODE_COUNT = 256;
/** Bounds the per-query output initialization and retained exact routes. */
export const GPU_ALTERNATIVE_ROUTES_MAXIMUM_ROUTE_COUNT = 32;
/** Bounds the storage-backed heap and its serial insertion/removal work per query. */
export const GPU_ALTERNATIVE_ROUTES_MAXIMUM_FRONTIER_SIZE = 65536;
/** Bounds edge examinations in the exhaustive simple-path reference search. */
export const GPU_ALTERNATIVE_ROUTES_MAXIMUM_EXPANSIONS = 10000000;

export type GPUAlternativeRoutesProps = {
  id?: string;
  topology: GPUNetworkTopology;
  sources: GraphDataView<'uint32'>;
  targets: GraphDataView<'uint32'>;
  routeCount: number;
  /** Edge examinations per query. Default 100000; incomplete results are explicitly flagged. */
  maximumExpansions?: number;
  /** Pending simple paths per query. Default 1024; overflow stops with complete = 0. */
  maximumFrontierSize?: number;
  output: {
    /** query × routeCount × nodeCount, padded with 0xffffffff. */
    vertices: GraphDataView<'uint32'>;
    /** query × routeCount × nodeCount, CSR edge IDs padded with 0xffffffff. Last slot is padding. */
    edges: GraphDataView<'uint32'>;
    /** Number of vertices per route, zero for missing routes. */
    lengths: GraphDataView<'uint32'>;
    /** Path cost, infinity for missing routes. */
    costs: GraphDataView<'float32'>;
    /** Number of discovered routes retained, per query. */
    counts: GraphDataView<'uint32'>;
    /** 1 iff the requested top-k is certified or all routes exhausted; 0 means search stopped early. */
    complete: GraphDataView<'uint32'>;
  };
};

const ALTERNATIVE_ROUTES_OUTPUT_FIELDS = [
  'vertices',
  'edges',
  'lengths',
  'costs',
  'counts',
  'complete'
] as const;

function snapshotAlternativeRoutesProps(originalProps: GPUAlternativeRoutesProps) {
  const props = captureConstructionFields(originalProps, [
    'id',
    'topology',
    'sources',
    'targets',
    'routeCount',
    'maximumExpansions',
    'maximumFrontierSize',
    'output'
  ]);
  return Object.freeze({
    ...props,
    topology:
      props.topology &&
      captureConstructionFields(props.topology, [
        'offsets',
        'neighbors',
        'weights',
        'nodePositions'
      ]),
    output: captureConstructionFields(props.output, ALTERNATIVE_ROUTES_OUTPUT_FIELDS)
  });
}

/** Bounded reference-tier uniform-cost search over simple edge paths, independent queries on the GPU.
 * A storage-buffer min heap orders prefixes by float32 cost then lexicographic CSR edge IDs.
 * Nonnegative finite weights make each popped destination the next shortest simple route.
 * Search stops after k destinations, avoiding enumeration of more expensive alternatives.
 * The worst case remains exponential; maximumExpansions and maximumFrontierSize bound it.
 * Parallel edges are distinct routes; repeated vertices are prohibited, including zero-cost cycles.
 * Invalid endpoints yield an empty certified result; invalid weights/neighbors are impassable.
 * Source == destination returns the zero-edge route. Overflowed float32 path sums are impassable.
 * No CPU result readback or fallback is used. Scratch is 4 * queries * frontier * (2 + 2 * nodes).
 *
 * Cap rationale: 256 nodes bounds the two private reconstruction arrays; 65536 frontier entries
 * bounds the serial heap and its full-path copies per query; 32 retained routes and 10000000 examinations
 * bound the exhaustive reference work. Raising these does not provide a parallel traversal.
 * GPUKShortestPaths is the large-graph alternative, but cannot silently replace this route:
 * Yen/reachability does not promise this class's global lexicographic edge order for tied costs,
 * and its batch status cannot reproduce independent per-query certification. The CPU twin keeps
 * the exact ordering without the GPU private-memory and binding bounds.
 *
 * Per query per encoding, `maximumExpansions` bounds examined outgoing CSR slots (including
 * rejected slots), 1..10000000, default 100000. `maximumFrontierSize` bounds simultaneously
 * pending simple-path prefixes, 1..65536, default 1024. These are independent of hop length
 * and of `routeCount` (1..32). Each query's `output.complete` is 0 on either stop, and 1
 * after k routes or exhaustive search. Only the first `output.counts[query]` routes are usable;
 * they remain a certified prefix ordered by cost then lexicographic CSR edge slots.
 */
export class GPUAlternativeRoutes implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: ReturnType<typeof snapshotAlternativeRoutesProps>;
  readonly nodeCount: number;
  readonly maximumExpansions: number;
  readonly maximumFrontierSize: number;
  constructor(originalProps: GPUAlternativeRoutesProps) {
    const props = snapshotAlternativeRoutesProps(originalProps);
    this.props = props;
    this.id = props.id ?? 'alternative-routes';
    this.nodeCount = validateGPUNetworkTopology(this.id, props.topology, {weights: true}).nodeCount;
    validateCapacity(
      this.id,
      'nodeCount',
      this.nodeCount,
      1,
      GPU_ALTERNATIVE_ROUTES_MAXIMUM_NODE_COUNT
    );
    validateCapacity(
      this.id,
      'routeCount',
      props.routeCount,
      1,
      GPU_ALTERNATIVE_ROUTES_MAXIMUM_ROUTE_COUNT
    );
    this.maximumFrontierSize = props.maximumFrontierSize ?? 1024;
    validateCapacity(
      this.id,
      'maximumFrontierSize',
      this.maximumFrontierSize,
      1,
      GPU_ALTERNATIVE_ROUTES_MAXIMUM_FRONTIER_SIZE
    );
    this.maximumExpansions = props.maximumExpansions ?? 100000;
    validateCapacity(
      this.id,
      'maximumExpansions',
      this.maximumExpansions,
      1,
      GPU_ALTERNATIVE_ROUTES_MAXIMUM_EXPANSIONS
    );
    for (const [name, view] of [
      ['sources', props.sources],
      ['targets', props.targets]
    ] as const)
      validateSinglePackedView(view, ['uint32'], `${this.id} ${name}`);
    validateCapacity(this.id, 'sources rows', props.sources.length, 0);
    validateViewLength(this.id, 'targets', props.targets, props.sources.length);
    const routes = props.sources.length * props.routeCount;
    for (const [name, length] of Object.entries({
      'output path rows': routes * this.nodeCount,
      metadataWords: props.sources.length * (4 + props.routeCount * 2),
      frontierWords: props.sources.length * this.maximumFrontierSize * (2 + 2 * this.nodeCount)
    }))
      validateCapacity(this.id, name, length, 0);
    for (const name of ALTERNATIVE_ROUTES_OUTPUT_FIELDS) {
      const view = props.output[name];
      validateSinglePackedView(
        view,
        [name === 'costs' ? 'float32' : 'uint32'],
        `${this.id} output.${name}`
      );
      const expected =
        name === 'vertices' || name === 'edges'
          ? routes * this.nodeCount
          : name === 'counts' || name === 'complete'
            ? props.sources.length
            : routes;
      validateViewLength(this.id, `output.${name}`, view, expected);
    }
    validateDisjointWritableViews(this.id, props.output);
    validateGraphOutputsDisjointFromInputs(this.id, Object.values(props.output), [
      ...getGPUNetworkTopologyViews(props.topology),
      props.sources,
      props.targets
    ]);
  }
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    if (this.props.sources.length === 0) return [];
    const {id, props, nodeCount} = this;
    validateGraphViewsBelongToGraph(id, graph, [
      ...getGPUNetworkTopologyViews(props.topology),
      props.sources,
      props.targets,
      ...Object.values(props.output)
    ]);
    const frontierWords = props.sources.length * this.maximumFrontierSize * (2 + 2 * nodeCount);
    validateGraphChunkBindingRanges(
      graph,
      id,
      Object.fromEntries(
        [
          ...getGPUNetworkTopologyViews(props.topology),
          props.sources,
          props.targets,
          ...Object.values(props.output)
        ].map((view, index) => [`view ${index}`, view])
      )
    );
    for (const [name, byteLength] of Object.entries({
      metadata: props.sources.length * (4 + props.routeCount * 2) * 4,
      frontier: frontierWords * 4,
      ...Object.fromEntries(
        [
          ...getGPUNetworkTopologyViews(props.topology),
          props.sources,
          props.targets,
          ...Object.values(props.output)
        ]
          .filter(view => view !== undefined)
          .map((view, index) => [`view ${index}`, getViewBindingRange(view).size])
      )
    }))
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        name,
        byteLength,
        'reduce query count or maximumFrontierSize'
      );
    // Pack query endpoints and output metadata to keep the traversal within eight storage bindings.
    // Metadata outputs are separated by a second pass, while path arrays are caller-owned.
    const metadata = createTransientView(
      graph,
      `${id}-metadata`,
      'uint32',
      props.sources.length * (4 + props.routeCount * 2)
    );
    const frontier = createTransientView(graph, `${id}-frontier`, 'uint32', frontierWords);
    const stride = 4 + props.routeCount * 2;
    const constants = `const NODE_COUNT: u32 = ${nodeCount}u; const EDGE_COUNT: u32 = ${props.topology.neighbors.length}u; const ROUTE_COUNT: u32 = ${props.routeCount}u; const STRIDE: u32 = ${stride}u; const NONE: u32 = 0xffffffffu;`;
    return [
      createWGSLKernelNode(graph, {
        id: `${id}-queries`,
        operation: 'GPUAlternativeRoutes',
        variant: 'queries',
        invocationCount: props.sources.length,
        bindings: [
          {name: 'sources', view: props.sources, type: 'u32', access: 'read'},
          {name: 'targets', view: props.targets, type: 'u32', access: 'read'},
          {name: 'metadata', view: metadata, type: 'u32', access: 'read_write'}
        ],
        declarations: constants,
        body: `metadata[metadataOffset + index * STRIDE] = sources[sourcesOffset + index]; metadata[metadataOffset + index * STRIDE + 1u] = targets[targetsOffset + index];`
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-search`,
        operation: 'GPUAlternativeRoutes',
        variant: 'search',
        invocationCount: props.sources.length,
        bindings: [
          {name: 'offsets', view: props.topology.offsets, type: 'u32', access: 'read'},
          {name: 'neighbors', view: props.topology.neighbors, type: 'u32', access: 'read'},
          {name: 'weights', view: props.topology.weights, type: 'f32', access: 'read'},
          {name: 'metadata', view: metadata, type: 'u32', access: 'read_write'},
          {name: 'vertices', view: props.output.vertices, type: 'u32', access: 'read_write'},
          {name: 'edges', view: props.output.edges, type: 'u32', access: 'read_write'},
          {name: 'frontier', view: frontier, type: 'u32', access: 'read_write'}
        ],
        declarations:
          constants +
          `
const RECORD_SIZE: u32 = ${2 + 2 * nodeCount}u;
const FRONTIER_SIZE: u32 = ${this.maximumFrontierSize}u;
fn precedes(first: u32, second: u32) -> bool {
  let firstCost = bitcast<f32>(frontier[first]);
  let secondCost = bitcast<f32>(frontier[second]);
  if (firstCost != secondCost) { return firstCost < secondCost; }
  let firstLength = frontier[first + 1u]; let secondLength = frontier[second + 1u];
  for (var slot = 0u; slot + 1u < min(firstLength, secondLength); slot++) {
    let firstEdge = frontier[first + 2u + NODE_COUNT + slot];
    let secondEdge = frontier[second + 2u + NODE_COUNT + slot];
    if (firstEdge != secondEdge) { return firstEdge < secondEdge; }
  }
  return firstLength < secondLength;
}
fn swapRecords(first: u32, second: u32) {
  for (var slot = 0u; slot < RECORD_SIZE; slot++) {
    let temporary = frontier[first + slot];
    frontier[first + slot] = frontier[second + slot]; frontier[second + slot] = temporary;
  }
}`,
        body: `let base = metadataOffset + index * STRIDE;
  let source = metadata[base]; let destination = metadata[base + 1u];
  let pathBase = index * ROUTE_COUNT * NODE_COUNT;
  for (var slot = 0u; slot < ROUTE_COUNT * NODE_COUNT; slot++) { vertices[verticesOffset + pathBase + slot] = NONE; edges[edgesOffset + pathBase + slot] = NONE; }
  for (var route = 0u; route < ROUTE_COUNT; route++) { metadata[base + 4u + route * 2u] = 0u; metadata[base + 5u + route * 2u] = 0x7f800000u; }
  metadata[base + 2u] = 0u; metadata[base + 3u] = 1u;
  if (source >= NODE_COUNT || destination >= NODE_COUNT) { return; }
  var path: array<u32, ${nodeCount}>; var pathEdges: array<u32, ${nodeCount}>;
  let frontierBase = frontierOffset + index * FRONTIER_SIZE * RECORD_SIZE;
  frontier[frontierBase] = 0u; frontier[frontierBase + 1u] = 1u;
  frontier[frontierBase + 2u] = source;
  var pending = 1u; var count = 0u; var expansions = 0u; var stopped = false;
  loop {
    if (pending == 0u || count == ROUTE_COUNT || stopped) { break; }
    let cost = bitcast<f32>(frontier[frontierBase]);
    let length = frontier[frontierBase + 1u];
    for (var slot = 0u; slot < length; slot++) {
      path[slot] = frontier[frontierBase + 2u + slot];
      if (slot + 1u < length) { pathEdges[slot] = frontier[frontierBase + 2u + NODE_COUNT + slot]; }
    }
    pending--;
    if (pending > 0u) {
      swapRecords(frontierBase, frontierBase + pending * RECORD_SIZE);
      var parent = 0u;
      loop {
        var child = parent * 2u + 1u;
        if (child >= pending) { break; }
        if (child + 1u < pending && precedes(frontierBase + (child + 1u) * RECORD_SIZE, frontierBase + child * RECORD_SIZE)) { child++; }
        if (!precedes(frontierBase + child * RECORD_SIZE, frontierBase + parent * RECORD_SIZE)) { break; }
        swapRecords(frontierBase + child * RECORD_SIZE, frontierBase + parent * RECORD_SIZE); parent = child;
      }
    }
    let vertex = path[length - 1u];
    if (vertex == destination) {
      metadata[base + 4u + count * 2u] = length;
      metadata[base + 5u + count * 2u] = bitcast<u32>(cost);
      for (var slot = 0u; slot < length; slot++) {
        vertices[verticesOffset + pathBase + count * NODE_COUNT + slot] = path[slot];
        if (slot + 1u < length) { edges[edgesOffset + pathBase + count * NODE_COUNT + slot] = pathEdges[slot]; }
      }
      count++; continue;
    }
    for (var edge = min(offsets[offsetsOffset + vertex], EDGE_COUNT); edge < min(offsets[offsetsOffset + vertex + 1u], EDGE_COUNT); edge++) {
      if (expansions >= ${this.maximumExpansions}u) { stopped = true; break; }
      expansions++;
      let neighbor = neighbors[neighborsOffset + edge]; let weight = weights[weightsOffset + edge];
      if (neighbor >= NODE_COUNT || !(weight >= 0.0) || (bitcast<u32>(weight) & 0x7f800000u) == 0x7f800000u) { continue; }
      var repeated = false;
      for (var slot = 0u; slot < length; slot++) { if (path[slot] == neighbor) { repeated = true; break; } }
      if (repeated || length == NODE_COUNT) { continue; }
      let nextCost = cost + weight;
      if ((bitcast<u32>(nextCost) & 0x7f800000u) == 0x7f800000u) { continue; }
      if (pending == FRONTIER_SIZE) { stopped = true; break; }
      let record = frontierBase + pending * RECORD_SIZE;
      frontier[record] = bitcast<u32>(nextCost); frontier[record + 1u] = length + 1u;
      for (var slot = 0u; slot < length; slot++) {
        frontier[record + 2u + slot] = path[slot];
        if (slot + 1u < length) { frontier[record + 2u + NODE_COUNT + slot] = pathEdges[slot]; }
      }
      frontier[record + 2u + length] = neighbor;
      frontier[record + 2u + NODE_COUNT + length - 1u] = edge;
      var child = pending; pending++;
      loop {
        if (child == 0u) { break; }
        let parent = (child - 1u) / 2u;
        if (!precedes(frontierBase + child * RECORD_SIZE, frontierBase + parent * RECORD_SIZE)) { break; }
        swapRecords(frontierBase + child * RECORD_SIZE, frontierBase + parent * RECORD_SIZE); child = parent;
      }
    }
  }
  if (stopped) { metadata[base + 3u] = 0u; }
  metadata[base + 2u] = count;`
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-publish`,
        operation: 'GPUAlternativeRoutes',
        variant: 'publish',
        invocationCount: props.sources.length,
        bindings: [
          {name: 'metadata', view: metadata, type: 'u32', access: 'read'},
          {name: 'lengths', view: props.output.lengths, type: 'u32', access: 'read_write'},
          {name: 'costs', view: props.output.costs, type: 'f32', access: 'read_write'},
          {name: 'counts', view: props.output.counts, type: 'u32', access: 'read_write'},
          {name: 'complete', view: props.output.complete, type: 'u32', access: 'read_write'}
        ],
        declarations: constants,
        body: `let base = metadataOffset + index * STRIDE;
  counts[countsOffset + index] = metadata[base + 2u]; complete[completeOffset + index] = metadata[base + 3u];
  for (var route = 0u; route < ROUTE_COUNT; route++) {
    lengths[lengthsOffset + index * ROUTE_COUNT + route] = metadata[base + 4u + route * 2u];
    costs[costsOffset + index * ROUTE_COUNT + route] = bitcast<f32>(metadata[base + 5u + route * 2u]);
  }`
      })
    ];
  }
}

/** Alternative routes use nodeCount vertex slots per route and per-query completion. */
export function getGPUAlternativeRoutesOutputLayout(options: {
  id?: string;
  queryCount: number;
  routeCount: number;
  nodeCount: number;
}) {
  const id = options.id ?? 'getGPUAlternativeRoutesOutputLayout';
  validateCapacity(id, 'queryCount', options.queryCount, 0);
  validateCapacity(id, 'routeCount', options.routeCount);
  validateCapacity(id, 'nodeCount', options.nodeCount, 0);
  const routeRows = options.queryCount * options.routeCount;
  const pathRows = routeRows * options.nodeCount;
  validateCapacity(id, 'queryCount * routeCount', routeRows, 0);
  validateCapacity(id, 'queryCount * routeCount * nodeCount', pathRows, 0);
  const unsigned = (length: number) => ({format: 'uint32' as const, length});
  return {
    vertices: unsigned(pathRows),
    edges: unsigned(pathRows),
    lengths: unsigned(routeRows),
    costs: {format: 'float32' as const, length: routeRows},
    counts: unsigned(options.queryCount),
    complete: unsigned(options.queryCount)
  };
}
/** Retained route rows with independent query certificates, including zero-route queries. */
export function decodeGPUAlternativeRoutes(
  output: Omit<GPUKShortestPathsByteReadback, 'status'> & {complete: RouteReadbackWords},
  options: {id?: string; queryCount: number; routeCount: number; nodeCount: number}
) {
  getGPUAlternativeRoutesOutputLayout(options);
  const id = options.id ?? 'decodeGPUAlternativeRoutes';
  const columns = decodeRouteColumns(
    output,
    options.queryCount,
    options.routeCount,
    options.nodeCount,
    id
  );
  const complete = readRouteWords(output.complete, 'uint32', options.queryCount, id);
  const queries = sliceRouteColumns(
    columns,
    options.queryCount,
    options.routeCount,
    options.nodeCount,
    id
  );
  return {
    queries: queries.map((query, row) => {
      validateCapacity(id, `complete[${row}]`, complete[row], 0, 1);
      return {...query, complete: complete[row] !== 0};
    })
  };
}
