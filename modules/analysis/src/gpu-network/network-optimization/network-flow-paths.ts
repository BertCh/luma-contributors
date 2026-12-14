// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {
  GPUInvalidStatusPort,
  GPUIterationStatusPort,
  GPUOverflowStatusPort
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields,
  type WritableStatusDestinations
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  NETWORK_FLOW_REFERENCE_MAXIMUM_NODE_COUNT,
  NETWORK_FLOW_REFERENCE_MAXIMUM_EDGE_COUNT
} from './network-flow-limits';
import type {NetworkFlowPathDecompositionSchedule} from './network-flow-path-decomposition-parameters';

const REQUIRED_PATH_STATUS = [
  'count',
  'requiredCount',
  'overflow',
  'invalidCount',
  'converged',
  'iterationLimitReached'
] as const;

/** Bounded source-to-sink decomposition of the final feasible flow, not the augmentation history.
 * Each row has nodeCount - 1 edge slots, padded with 0xffffffff; lengths holds used-slot counts.
 * volumes holds one integral volume per path. Capacity is volumes.length.
 * Cyclic circulation is omitted. Status propagates solver validity and iteration limits.
 * status.count counts published paths, requiredCount counts extracted paths before capacity
 * truncation, and overflow reports dropped paths. When decomposition exhausts a budget,
 * requiredCount is a lower bound; converged is zero and iterationLimitReached is one.
 * Invalid solves set invalidCount and clear both iteration flags. An overflow can coexist
 * with convergence; convergence here certifies the computation independent of output capacity.
 */
export type GPUNetworkFlowPathOutput = {
  edgeRows: GraphDataView<'uint32'>;
  lengths: GraphDataView<'uint32'>;
  volumes: GraphDataView<'uint32'>;
  status: {
    count: GraphDataView<'uint32'>;
    requiredCount: GraphDataView<'uint32'>;
    /** Optional count of committed extractions, equal to requiredCount even after overflow. */
    iterationCount?: GraphDataView<'uint32'>;
  } & Required<GPUOverflowStatusPort> &
    Required<GPUInvalidStatusPort> &
    Required<Pick<GPUIterationStatusPort, 'converged' | 'iterationLimitReached'>>;
};

/** CPU rows matching GPUNetworkFlowPathOutput. The named operation can also publish requiredCount
 * as iterationCount. */
export type CPUNetworkFlowPaths = {
  edgeRows: Uint32Array;
  lengths: Uint32Array;
  volumes: Uint32Array;
  status: Record<(typeof REQUIRED_PATH_STATUS)[number], Uint32Array>;
};

/** Validate the reference decomposer's fixed limits, independently of the flow solver. @internal */
export function validateNetworkFlowPathShape(
  id: string,
  nodeCount: number,
  edgeCount: number,
  pathCapacity: number
): void {
  validateCapacity(
    id,
    'nodeCount with output.paths',
    nodeCount,
    2,
    NETWORK_FLOW_REFERENCE_MAXIMUM_NODE_COUNT
  );
  validateCapacity(
    id,
    'edgeCount with output.paths',
    edgeCount,
    0,
    NETWORK_FLOW_REFERENCE_MAXIMUM_EDGE_COUNT
  );
  validateCapacity(id, 'pathCapacity', pathCapacity, 1, NETWORK_FLOW_REFERENCE_MAXIMUM_EDGE_COUNT);
}

/** @internal */
export function getNetworkFlowPathViews(
  paths?: GPUNetworkFlowPathOutput
): GraphDataView<'uint32'>[] {
  return paths
    ? [
        paths.edgeRows,
        paths.lengths,
        paths.volumes,
        ...REQUIRED_PATH_STATUS.map(name => paths.status[name]),
        ...(paths.status.iterationCount ? [paths.status.iterationCount] : [])
      ]
    : [];
}

/** @internal */
export function snapshotNetworkFlowPaths<
  Paths extends {
    edgeRows: unknown;
    lengths: unknown;
    volumes: unknown;
    status: {
      count: unknown;
      requiredCount: unknown;
      overflow: unknown;
      invalidCount: unknown;
      converged: unknown;
      iterationLimitReached: unknown;
      iterationCount?: unknown;
    };
  }
>(paths?: Paths, id = 'network-flow', destinations: WritableStatusDestinations = 'views') {
  if (!paths) return undefined;
  validateRequirement(id, typeof paths === 'object', 'output.paths must be an object');
  const snapshot = captureConstructionFields(paths, ['edgeRows', 'lengths', 'volumes', 'status']);
  validateRequirement(
    id,
    typeof snapshot.status === 'object' && snapshot.status !== null,
    'output.paths.status is required'
  );
  const output = Object.freeze({
    ...snapshot,
    status: captureWritableStatusFields(
      id,
      snapshot.status,
      [...REQUIRED_PATH_STATUS, 'iterationCount'] as const,
      'output.paths.status',
      destinations
    )
  });
  validateNetworkFlowPathFields(id, output);
  return output;
}

/** Check required path objects before snapshotting or dereferencing a view's length. @internal */
export function validateNetworkFlowPathFields(
  id: string,
  paths: {
    edgeRows?: unknown;
    lengths?: unknown;
    volumes?: unknown;
    status?: {
      count?: unknown;
      requiredCount?: unknown;
      overflow?: unknown;
      invalidCount?: unknown;
      converged?: unknown;
      iterationLimitReached?: unknown;
    };
  }
): void {
  validateRequirement(id, typeof paths === 'object' && paths !== null, 'output.paths is required');
  validateRequirement(
    id,
    typeof paths.status === 'object' && paths.status !== null,
    'output.paths.status is required'
  );
  for (const name of ['edgeRows', 'lengths', 'volumes'] as const)
    validateRequirement(
      id,
      paths[name] !== undefined && paths[name] !== null,
      `output.paths.${name} is required`
    );
  for (const name of REQUIRED_PATH_STATUS)
    validateRequirement(
      id,
      paths.status?.[name] !== undefined && paths.status?.[name] !== null,
      `output.paths.status.${name} is required`
    );
}

/** @internal */
export function validateNetworkFlowPaths(
  id: string,
  nodeCount: number,
  edgeCount: number,
  paths?: GPUNetworkFlowPathOutput,
  schedule?: NetworkFlowPathDecompositionSchedule
): void {
  if (!paths) return;
  validateNetworkFlowPathFields(id, paths);
  if (!schedule) validateNetworkFlowPathShape(id, nodeCount, edgeCount, paths.volumes.length);
  const lengths = {
    edgeRows: paths.volumes.length * (nodeCount - 1),
    lengths: paths.volumes.length,
    volumes: paths.volumes.length,
    count: 1,
    requiredCount: 1,
    overflow: 1,
    invalidCount: 1,
    converged: 1,
    iterationLimitReached: 1
  };
  const views = {...paths, ...paths.status};
  for (const [name, length] of Object.entries(lengths)) {
    const view = views[name as keyof typeof lengths];
    const path = `output.paths.${name in paths.status ? 'status.' : ''}${name}`;
    validateRequirement(id, Boolean(view), `${path} is required`);
    validateSinglePackedView(view, ['uint32'], id);
    validateRequirement(id, view.length === length, `${path} must hold ${length} rows`);
  }
  if (paths.status.iterationCount !== undefined) {
    validateSinglePackedView(
      paths.status.iterationCount,
      ['uint32'],
      {id, contributor: 'GPUNetworkFlow'},
      'output.paths.status.iterationCount'
    );
    validateRequirement(
      id,
      paths.status.iterationCount.length === 1,
      'output.paths.status.iterationCount must hold 1 row'
    );
  }
}

/** Decompose a validated solver result using the selected reference or parallel-route tie rule.
 * @internal */
export function computeNetworkFlowPaths(
  nodeCount: number,
  edges: Uint32Array,
  flow: Uint32Array,
  parameters: Uint32Array,
  summary: Uint32Array,
  pathCapacity: number,
  schedule?: NetworkFlowPathDecompositionSchedule
): CPUNetworkFlowPaths {
  const stride = nodeCount - 1;
  const edgeRows = new Uint32Array(pathCapacity * stride).fill(0xffffffff);
  const lengths = new Uint32Array(pathCapacity);
  const volumes = new Uint32Array(pathCapacity);
  const remaining = flow.slice();
  let requiredCount = 0;
  let remainingValue = summary[2];
  let valid = summary[0] !== 0;
  const [source, sink] = parameters;
  while (
    valid &&
    remainingValue > 0 &&
    (schedule === undefined || requiredCount < schedule.maximumIterations)
  ) {
    const parents = new Int32Array(nodeCount).fill(-1);
    parents[source] = -2;
    if (schedule) {
      const outcome = findParallelDecompositionParents(
        edges,
        remaining,
        source,
        sink,
        parents,
        schedule.maximumSearchDepth
      );
      if (outcome !== 'found') {
        valid = outcome === 'depth-limit';
        break;
      }
    } else {
      const queue = [source];
      for (let head = 0; head < queue.length && parents[sink] === -1; head++) {
        for (let edge = 0; edge < remaining.length; edge++) {
          const destination = edges[edge * 2 + 1];
          if (
            edges[edge * 2] === queue[head] &&
            remaining[edge] > 0 &&
            parents[destination] === -1
          ) {
            parents[destination] = edge;
            queue.push(destination);
          }
        }
      }
      // Feasibility guarantees a source-to-sink path while any net flow remains.
      if (parents[sink] < 0) throw new Error('computeNetworkFlowPaths: flow is not feasible');
    }
    const path: number[] = [];
    let volume = remainingValue;
    for (let vertex = sink; vertex !== source; vertex = edges[parents[vertex] * 2]) {
      const edge = parents[vertex];
      path.push(edge);
      volume = Math.min(volume, remaining[edge]);
    }
    path.reverse();
    for (const edge of path) remaining[edge] -= volume;
    if (requiredCount < pathCapacity) {
      edgeRows.set(path, requiredCount * stride);
      lengths[requiredCount] = path.length;
      volumes[requiredCount] = volume;
    }
    remainingValue -= volume;
    requiredCount++;
  }
  const converged = summary[1] && remainingValue === 0;
  return {
    edgeRows,
    lengths,
    volumes,
    status: {
      count: Uint32Array.of(Math.min(requiredCount, pathCapacity)),
      requiredCount: Uint32Array.of(requiredCount),
      overflow: Uint32Array.of(Number(requiredCount > pathCapacity)),
      invalidCount: Uint32Array.of(Number(!valid)),
      converged: Uint32Array.of(Number(valid && converged)),
      iterationLimitReached: Uint32Array.of(Number(valid && !converged))
    }
  };
}

/** FIFO determines hop distance only. A second walk picks input-row minima at each depth. */
function findParallelDecompositionParents(
  edges: Uint32Array,
  remaining: Uint32Array,
  source: number,
  sink: number,
  parents: Int32Array,
  maximumSearchDepth: number
): 'found' | 'depth-limit' | 'frontier-empty' {
  const outgoing: number[][] = Array.from({length: parents.length}, () => []);
  for (let edge = 0; edge < remaining.length; edge++) {
    if (remaining[edge] > 0) outgoing[edges[2 * edge]].push(edge);
  }
  const distances = new Int32Array(parents.length).fill(-1);
  distances[source] = 0;
  const queue = [source];
  for (let head = 0; head < queue.length && distances[sink] < 0; head++) {
    const vertex = queue[head];
    if (distances[vertex] === maximumSearchDepth) return 'depth-limit';
    for (const edge of outgoing[vertex]) {
      const destination = edges[2 * edge + 1];
      if (distances[destination] >= 0) continue;
      distances[destination] = distances[vertex] + 1;
      queue.push(destination);
    }
  }
  if (distances[sink] < 0) return 'frontier-empty';
  for (let edge = 0; edge < remaining.length; edge++) {
    if (remaining[edge] === 0) continue;
    const origin = edges[2 * edge];
    const destination = edges[2 * edge + 1];
    if (
      parents[destination] === -1 &&
      distances[origin] >= 0 &&
      distances[destination] === distances[origin] + 1
    ) {
      parents[destination] = edge;
    }
  }
  return 'found';
}

/** Two passes keep each kernel within eight storage bindings. @internal */
export function createNetworkFlowPathNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  nodeCount: number,
  edges: GraphDataView<'uint32x2'>,
  flow: GraphDataView<'uint32'>,
  parameters: GraphDataView<'uint32'>,
  summary: GraphDataView<'uint32'>,
  paths: GPUNetworkFlowPathOutput
) {
  const edgeCount = flow.length;
  const pathCapacity = paths.volumes.length;
  const requiredCount = createTransientView(graph, `${id}-path-required-count`, 'uint32', 1);
  return [
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-paths`,
      operation: 'GPUNetworkFlow',
      variant: 'reference-path-decomposition',
      // contract-allow: single-invocation -- optional reference decomposition: construction enforces NETWORK_FLOW_REFERENCE_MAXIMUM_NODE_COUNT = 128 and NETWORK_FLOW_REFERENCE_MAXIMUM_EDGE_COUNT = 1024; the edge bound also caps path capacity and extracted paths because each path saturates at least one edge.
      invocationCount: 1,
      workgroupSize: 2,
      bindings: [
        {name: 'edges', view: edges, type: 'u32', access: 'read'},
        {name: 'flow', view: flow, type: 'u32', access: 'read'},
        {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
        {name: 'summary', view: summary, type: 'u32', access: 'read'},
        {name: 'edgeRows', view: paths.edgeRows, type: 'u32', access: 'read_write'},
        {name: 'lengths', view: paths.lengths, type: 'u32', access: 'read_write'},
        {name: 'volumes', view: paths.volumes, type: 'u32', access: 'read_write'},
        {name: 'requiredCount', view: requiredCount, type: 'u32', access: 'read_write'}
      ],
      body: `
requiredCount[requiredCountOffset] = 0u;
for (var row = 0u; row < ${pathCapacity}u; row++) {
  lengths[lengthsOffset + row] = 0u;
  volumes[volumesOffset + row] = 0u;
}
for (var slot = 0u; slot < ${paths.edgeRows.length}u; slot++) { edgeRows[edgeRowsOffset + slot] = 0xffffffffu; }
if (summary[summaryOffset] == 0u) { return; }
let source = parameters[parametersOffset];
let sink = parameters[parametersOffset + 1u];
var remainingValue = summary[summaryOffset + 2u];
// Runtime bounds prevent constant-loop integer-array initialization miscompilation on Metal.
let vertexLimit = select(0u, ${nodeCount}u, summary[summaryOffset] != 0u);
let edgeLimit = min(${edgeCount}u, arrayLength(&flow) - flowOffset);
var remaining: array<u32, ${Math.max(1, edgeCount)}>;
var parents: array<u32, ${nodeCount}>;
var queue: array<u32, ${nodeCount}>;
for (var edge = 0u; edge < edgeLimit; edge++) { remaining[edge] = flow[flowOffset + edge]; }
for (var path = 0u; path < edgeLimit && remainingValue > 0u; path++) {
  for (var vertex = 0u; vertex < vertexLimit; vertex++) { parents[vertex] = 0xffffffffu; }
  parents[source] = 0xfffffffeu;
  queue[0] = source;
  var tail = 1u;
  for (var head = 0u; head < tail && parents[sink] == 0xffffffffu; head++) {
    let sourceVertex = queue[head];
    for (var edge = 0u; edge < edgeLimit; edge++) {
      let destinationVertex = edges[edgesOffset + edge * 2u + 1u];
      if (edges[edgesOffset + edge * 2u] == sourceVertex && remaining[edge] > 0u && parents[destinationVertex] == 0xffffffffu) {
        parents[destinationVertex] = edge;
        queue[tail] = destinationVertex;
        tail++;
      }
    }
  }
  var volume = remainingValue;
  var length = 0u;
  var vertex = sink;
  loop {
    if (vertex == source) { break; }
    let edge = parents[vertex];
    volume = min(volume, remaining[edge]);
    vertex = edges[edgesOffset + edge * 2u];
    length++;
  }
  vertex = sink;
  var slot = length;
  loop {
    if (vertex == source) { break; }
    let edge = parents[vertex];
    remaining[edge] -= volume;
    slot--;
    if (path < ${pathCapacity}u) { edgeRows[edgeRowsOffset + path * ${nodeCount - 1}u + slot] = edge; }
    vertex = edges[edgesOffset + edge * 2u];
  }
  if (path < ${pathCapacity}u) {
    lengths[lengthsOffset + path] = length;
    volumes[volumesOffset + path] = volume;
  }
  remainingValue -= volume;
  requiredCount[requiredCountOffset] = path + 1u;
}`
    }),
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-path-status`,
      operation: 'GPUNetworkFlow',
      variant: 'path-status',
      invocationCount: 1,
      workgroupSize: 2,
      bindings: [
        {name: 'required', view: requiredCount, type: 'u32', access: 'read'},
        {name: 'summary', view: summary, type: 'u32', access: 'read'},
        ...REQUIRED_PATH_STATUS.map(name => ({
          name,
          view: paths.status[name],
          type: 'u32' as const,
          access: 'read_write' as const
        }))
      ],
      body: `
count[countOffset] = min(required[requiredOffset], ${pathCapacity}u);
requiredCount[requiredCountOffset] = required[requiredOffset];
overflow[overflowOffset] = select(0u, 1u, required[requiredOffset] > ${pathCapacity}u);
invalidCount[invalidCountOffset] = 1u - summary[summaryOffset];
converged[convergedOffset] = summary[summaryOffset] * summary[summaryOffset + 1u];
iterationLimitReached[iterationLimitReachedOffset] = summary[summaryOffset] * (1u - summary[summaryOffset + 1u]);`
    })
  ];
}

/** @internal */
export function createNetworkFlowPathIterationCountNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  requiredCount: GraphDataView<'uint32'>,
  iterationCount: GraphDataView<'uint32'>
) {
  return createWGSLKernelNode(graph, {
    id: `${id}-path-iteration-count`,
    operation: 'GPUNetworkFlow',
    variant: 'path-iteration-count',
    invocationCount: 1,
    bindings: [
      {name: 'requiredCount', view: requiredCount, type: 'u32', access: 'read'},
      {name: 'iterationCount', view: iterationCount, type: 'u32', access: 'read_write'}
    ],
    body: 'iterationCount[iterationCountOffset] = requiredCount[requiredCountOffset];'
  });
}
