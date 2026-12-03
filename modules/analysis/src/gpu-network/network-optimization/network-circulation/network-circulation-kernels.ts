// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandNode
} from '@luma.gl/graph/gpu-core';
import {
  validateGPUStorageBindingByteLength,
  validateMaximumCount
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {UINT64_WGSL} from '../../../analysis-core/kernels/uint64-wgsl';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  preflightWGSLKernelNode,
  type WGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  NETWORK_CIRCULATION_MAXIMUM_TOTAL_CAPACITY,
  NETWORK_CIRCULATION_MAXIMUM_UNIT_COST,
  NETWORK_CIRCULATION_STATUS_FIELDS,
  type GPUNetworkCirculationProps,
  type GPUNetworkCirculationStatus
} from './network-circulation-parameters';

const OPERATION = 'GPUNetworkCirculation';
const STATE_HEADER_WORD_COUNT = 5;
const WORKGROUP_SIZE = 2;

const STATE_DECLARATIONS = /* wgsl */ `
const VALID_INPUT: u32 = stateOffset;
const REMAINING: u32 = stateOffset + 1u;
const COMPLETE: u32 = stateOffset + 2u;
const ITERATION_COUNT: u32 = stateOffset + 3u;
const INCIDENT_VERTEX_COUNT: u32 = stateOffset + 4u;
const FLOW_START: u32 = stateOffset + ${STATE_HEADER_WORD_COUNT}u;
`;

export function getNetworkCirculationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUNetworkCirculationProps,
  maximumIterations: number
): GPUCommandNode<Parameters>[] {
  const {nodeCount, edges, capacities, costs, lowerBounds, output} = props;
  const edgeCount = edges.length;
  const statusBindings = NETWORK_CIRCULATION_STATUS_FIELDS.flatMap<WGSLKernelBinding>(name => {
    const view = output.status[name];
    return view ? [{name, view, type: 'u32', access: 'read_write'}] : [];
  });
  const objectiveBinding: WGSLKernelBinding = {
    name: 'exactCost',
    view: output.exactCost,
    type: 'u32',
    access: 'read_write'
  };
  const validityBinding: WGSLKernelBinding = {
    name: 'validity',
    view: output.validity,
    type: 'u32',
    access: 'read_write'
  };
  const scalarDispatch = {operation: OPERATION, workgroupSize: WORKGROUP_SIZE};

  if (edgeCount === 0) {
    return [
      createWGSLKernelNode(graph, {
        ...scalarDispatch,
        id: `${id}-empty`,
        variant: 'empty',
        invocationCount: 1,
        bindings: [objectiveBinding, validityBinding, ...statusBindings],
        body: `exactCost[exactCostOffset] = 0u;
exactCost[exactCostOffset + 1u] = 0u;
validity[validityOffset] = 1u;
${statusBindings
  .map(
    ({name}) =>
      `${name}[${name}Offset] = ${name === 'complete' || name === 'converged' ? '1u' : '0u'};`
  )
  .join('\n')}`
      })
    ];
  }

  const stateWordCount = STATE_HEADER_WORD_COUNT + edgeCount + 2 * nodeCount;
  const stateByteLength = stateWordCount * Uint32Array.BYTES_PER_ELEMENT;
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'circulation state',
    stateByteLength,
    'reduce nodeCount or edges rows'
  );
  validateMaximumCount(
    id,
    'circulation state byteLength',
    stateByteLength,
    graph.device.limits.maxBufferSize,
    'maxBufferSize'
  );
  // The three-word dispatch binding is smaller than state and obeys the same byte limits.
  // Use an existing packed view for the storage slots until all selected kernels pass
  // preflight, then replace only those slots with the checked scratch views.
  const stateWrite: WGSLKernelBinding = {
    name: 'state',
    view: output.validity,
    type: 'u32',
    access: 'read_write'
  };
  const stateRead: WGSLKernelBinding = {...stateWrite, access: 'read'};
  const dispatchBinding: WGSLKernelBinding = {...stateWrite, name: 'dispatch'};
  const costsBinding: WGSLKernelBinding = {name: 'costs', view: costs, type: 'i32', access: 'read'};
  const inputBindings: WGSLKernelBinding[] = [
    {name: 'edges', view: edges, type: 'u32', access: 'read'},
    {name: 'capacities', view: capacities, type: 'u32', access: 'read'},
    costsBinding
  ];
  if (lowerBounds) {
    inputBindings.push({name: 'lowerBounds', view: lowerBounds, type: 'u32', access: 'read'});
  }
  const initializeBindings = [...inputBindings, stateWrite, dispatchBinding];
  const searchBindings = [...inputBindings, stateWrite];
  const gateBindings = [stateRead, dispatchBinding];
  const publishBindings: WGSLKernelBinding[] = [
    stateRead,
    costsBinding,
    {name: 'flow', view: output.flow, type: 'u32', access: 'read_write'},
    objectiveBinding,
    validityBinding
  ];
  const namedStatusBindings = [stateRead, ...statusBindings];
  for (const [suffix, bindings] of Object.entries({
    initialize: initializeBindings,
    'search-0': searchBindings,
    ...(maximumIterations > 0 ? {'gate-0': gateBindings} : {}),
    publish: publishBindings,
    status: namedStatusBindings
  })) {
    preflightWGSLKernelNode(graph, {
      ...scalarDispatch,
      id: `${id}-${suffix}`,
      invocationCount: 1,
      bindings
    });
  }
  const state = createCirculationScratch(`${id}-state`, resourceId =>
    createTransientView(graph, resourceId, 'uint32', stateWordCount)
  );
  const gate = createCirculationScratch(`${id}-dispatch`, resourceId =>
    createWGSLDispatchGate(graph, {
      id: resourceId,
      operation: OPERATION,
      shapes: [[1, WORKGROUP_SIZE]]
    })
  );
  stateWrite.view = state;
  stateRead.view = state;
  dispatchBinding.view = gate.view;

  const edgeDeclarations = /* wgsl */ `
${STATE_DECLARATIONS}
const EDGE_COUNT: u32 = ${edgeCount}u;
const MAXIMUM_TOTAL_CAPACITY: u32 = ${NETWORK_CIRCULATION_MAXIMUM_TOTAL_CAPACITY}u;
`;
  const problemDeclarations = /* wgsl */ `
${edgeDeclarations}
const NODE_COUNT: u32 = ${nodeCount}u;
const BALANCE_START: u32 = FLOW_START + EDGE_COUNT;
const INCIDENT_VERTICES_START: u32 = BALANCE_START + NODE_COUNT;
fn getLowerBound(edge: u32) -> u32 {
  return ${lowerBounds ? 'lowerBounds[lowerBoundsOffset + edge]' : '0u'};
}
fn getBalance(vertex: u32) -> i32 {
  return bitcast<i32>(state[BALANCE_START + vertex]);
}
fn setBalance(vertex: u32, balance: i32) {
  state[BALANCE_START + vertex] = bitcast<u32>(balance);
}
`;

  const nodes = [
    createWGSLKernelNode(graph, {
      ...scalarDispatch,
      id: `${id}-initialize`,
      variant: 'initialize-lower-bounds',
      // contract-allow: single-invocation -- reference tier, constructor bounds vertices and original edges to 128 and 1024.
      invocationCount: 1,
      bindings: initializeBindings,
      declarations: problemDeclarations,
      body: /* wgsl */ `
state[VALID_INPUT] = 0u;
state[COMPLETE] = 0u;
state[REMAINING] = 0u;
state[ITERATION_COUNT] = 0u;
state[INCIDENT_VERTEX_COUNT] = 0u;
${gate.armWGSL}

for (var vertex = 0u; vertex < NODE_COUNT; vertex++) {
  setBalance(vertex, 0);
}
var totalCapacity = 0u;
var incidentVertexCount = 0u;
var incidentSeen: array<bool, NODE_COUNT>;
for (var edge = 0u; edge < EDGE_COUNT; edge++) {
  let edgeTail = edges[edgesOffset + 2u * edge];
  let edgeHead = edges[edgesOffset + 2u * edge + 1u];
  let upper = capacities[capacitiesOffset + edge];
  let lower = getLowerBound(edge);
  let unitCost = costs[costsOffset + edge];
  if (edgeTail >= NODE_COUNT || edgeHead >= NODE_COUNT || lower > upper ||
      upper > MAXIMUM_TOTAL_CAPACITY - totalCapacity ||
      unitCost < -${NETWORK_CIRCULATION_MAXIMUM_UNIT_COST}i ||
      unitCost > ${NETWORK_CIRCULATION_MAXIMUM_UNIT_COST}i) {
    ${gate.disarmWGSL}
    return;
  }
  totalCapacity += upper;
  state[FLOW_START + edge] = lower;
  setBalance(edgeTail, getBalance(edgeTail) - i32(lower));
  setBalance(edgeHead, getBalance(edgeHead) + i32(lower));
  for (var endpointIndex = 0u; endpointIndex < 2u; endpointIndex++) {
    let vertex = select(edgeTail, edgeHead, endpointIndex == 1u);
    if (!incidentSeen[vertex]) {
      incidentSeen[vertex] = true;
      state[INCIDENT_VERTICES_START + incidentVertexCount] = vertex;
      incidentVertexCount++;
    }
  }
}
var remaining = 0u;
for (var vertex = 0u; vertex < NODE_COUNT; vertex++) {
  remaining += u32(max(0, getBalance(vertex)));
}
state[REMAINING] = remaining;
state[INCIDENT_VERTEX_COUNT] = incidentVertexCount;
state[VALID_INPUT] = 1u;
`
    })
  ];

  for (let iteration = 0; iteration <= maximumIterations; iteration++) {
    nodes.push(
      createWGSLKernelNode(graph, {
        ...scalarDispatch,
        id: `${id}-search-${iteration}`,
        variant: 'find-and-augment-residual',
        // contract-allow: single-invocation -- reference tier, constructor bounds each search to 128 vertices and 1024 original edges and the schedule to 256 mutations plus one probe.
        invocationCount: 1,
        bindings: searchBindings,
        declarations: `${problemDeclarations}
const MAXIMUM_ITERATIONS: u32 = ${maximumIterations}u;
${SEARCH_DECLARATIONS}`,
        body: SEARCH_BODY,
        ...gate.getGate(0)
      })
    );
    if (iteration < maximumIterations) {
      nodes.push(
        createWGSLKernelNode(graph, {
          ...scalarDispatch,
          id: `${id}-gate-${iteration}`,
          variant: 'update-dispatch',
          invocationCount: 1,
          bindings: gateBindings,
          declarations: STATE_DECLARATIONS,
          body: `if (state[COMPLETE] != 0u || state[VALID_INPUT] == 0u) { ${gate.disarmWGSL} }`
        })
      );
    }
  }

  const statusExpressions: Record<keyof GPUNetworkCirculationStatus, string> = {
    complete: 'state[COMPLETE]',
    converged: 'state[COMPLETE]',
    iterationCount: 'state[ITERATION_COUNT]',
    invalidCount: '1u - state[VALID_INPUT]',
    iterationLimitReached: 'state[VALID_INPUT] * (1u - state[COMPLETE])'
  };
  nodes.push(
    createWGSLKernelNode(graph, {
      ...scalarDispatch,
      id: `${id}-publish`,
      variant: 'edge-flow-and-exact-objective',
      // contract-allow: single-invocation -- reference tier, exact objective accumulation scans at most 1024 original edges, bounded at construction.
      invocationCount: 1,
      bindings: publishBindings,
      declarations: `${edgeDeclarations}
${UINT64_WGSL}`,
      body: PUBLISH_BODY
    }),
    createWGSLKernelNode(graph, {
      ...scalarDispatch,
      id: `${id}-status`,
      variant: 'named-status',
      invocationCount: 1,
      bindings: namedStatusBindings,
      declarations: STATE_DECLARATIONS,
      body: statusBindings
        .map(
          ({name}) =>
            `${name}[${name}Offset] = ${statusExpressions[name as keyof GPUNetworkCirculationStatus]};`
        )
        .join('\n')
    })
  );
  return nodes;
}

function createCirculationScratch<Resource>(
  label: string,
  create: (id: string) => Resource
): Resource {
  for (let suffix = 0; ; suffix++) {
    const id = suffix === 0 ? label : `${label}-${suffix}`;
    try {
      return create(id);
    } catch (error) {
      // The public graph creation methods reject a duplicate ID before registering a resource.
      if (
        !(error instanceof Error) ||
        error.message !== `GPUCommandGraph resource id "${id}" is already in use`
      ) {
        throw error;
      }
    }
  }
}

const SEARCH_DECLARATIONS = /* wgsl */ `
const ARC_COUNT: u32 = 2u * EDGE_COUNT;
const NO_VERTEX: u32 = 0xffffffffu;
const BROKEN_SEARCH: u32 = 0xfffffffeu;
const ROOT: u32 = 0xffffffffu;
// Zero is unseen. Any other non-root value encodes the residual arc plus one.
var<private> predecessors: array<u32, NODE_COUNT>;

fn getArcTail(arc: u32) -> u32 {
  return edges[edgesOffset + arc];
}
fn getArcHead(arc: u32) -> u32 {
  return edges[edgesOffset + (arc ^ 1u)];
}
fn getArcCapacity(arc: u32) -> u32 {
  let edge = arc / 2u;
  let amount = state[FLOW_START + edge];
  return select(capacities[capacitiesOffset + edge] - amount, amount - getLowerBound(edge), (arc & 1u) != 0u);
}
fn getArcCost(arc: u32) -> i32 {
  let unitCost = costs[costsOffset + arc / 2u];
  return select(unitCost, -unitCost, (arc & 1u) != 0u);
}

// Positive balances are reachable from the virtual source. Negative balances have arcs to
// the virtual sink. Reverse arcs at the two virtual vertices cannot lie on a simple BFS path.
fn findFeasibilityPath() -> u32 {
  var queue: array<u32, NODE_COUNT>;
  var queueLength = 0u;
  for (var vertex = 0u; vertex < NODE_COUNT; vertex++) {
    if (getBalance(vertex) > 0) {
      predecessors[vertex] = ROOT;
      queue[queueLength] = vertex;
      queueLength++;
    }
  }
  for (var queueIndex = 0u; queueIndex < queueLength; queueIndex++) {
    let vertex = queue[queueIndex];
    if (getBalance(vertex) < 0) { return vertex; }
    for (var arc = 0u; arc < ARC_COUNT; arc++) {
      if (getArcTail(arc) != vertex || getArcCapacity(arc) == 0u) { continue; }
      let neighbor = getArcHead(arc);
      if (predecessors[neighbor] == 0u) {
        predecessors[neighbor] = arc + 1u;
        queue[queueLength] = neighbor;
        queueLength++;
      }
    }
  }
  return NO_VERTEX;
}

fn findNegativeCycle() -> u32 {
  // Every incident vertex starts at zero, equivalent to a virtual source in each component.
  // Isolated vertices cannot participate, so they do not add sweeps or distance copies.
  let incidentVertexCount = state[INCIDENT_VERTEX_COUNT];
  var distances: array<i32, NODE_COUNT>;
  var nextDistances: array<i32, NODE_COUNT>;
  var updatedVertex = NO_VERTEX;
  for (var sweep = 0u; sweep < incidentVertexCount; sweep++) {
    updatedVertex = NO_VERTEX;
    for (var arc = 0u; arc < ARC_COUNT; arc++) {
      if (getArcCapacity(arc) == 0u) { continue; }
      let neighbor = getArcHead(arc);
      let candidate = distances[getArcTail(arc)] + getArcCost(arc);
      if (candidate < nextDistances[neighbor]) {
        nextDistances[neighbor] = candidate;
        predecessors[neighbor] = arc + 1u;
        updatedVertex = neighbor;
      }
    }
    if (updatedVertex == NO_VERTEX) { return NO_VERTEX; }
    for (var incidentIndex = 0u; incidentIndex < incidentVertexCount; incidentIndex++) {
      let vertex = state[INCIDENT_VERTICES_START + incidentIndex];
      distances[vertex] = nextDistances[vertex];
    }
  }
  // An improvement on the last incident-vertex sweep reaches a negative cycle.
  // Walk back far enough to be on the cycle itself.
  var vertex = updatedVertex;
  for (var hop = 0u; hop < incidentVertexCount; hop++) {
    let predecessor = predecessors[vertex];
    if (predecessor == 0u) { return BROKEN_SEARCH; }
    vertex = getArcTail(predecessor - 1u);
  }
  return vertex;
}
`;

const SEARCH_BODY = /* wgsl */ `
let needsFeasibility = state[REMAINING] != 0u;
var endpoint = NO_VERTEX;
if (needsFeasibility) {
  endpoint = findFeasibilityPath();
} else {
  endpoint = findNegativeCycle();
}
if (endpoint == NO_VERTEX) {
  // No balancing path proves infeasibility; no negative cycle proves minimum cost.
  state[COMPLETE] = 1u;
  return;
}
if (endpoint == BROKEN_SEARCH) {
  state[VALID_INPUT] = 0u;
  return;
}
// One read-only terminal probe distinguishes a solved final iteration from a budget exit.
if (state[ITERATION_COUNT] >= MAXIMUM_ITERATIONS) { return; }

var increment = MAXIMUM_TOTAL_CAPACITY;
var cursor = endpoint;
var arcCount = 0u;
loop {
  let predecessor = predecessors[cursor];
  if ((needsFeasibility && predecessor == ROOT) ||
      (!needsFeasibility && arcCount != 0u && cursor == endpoint)) {
    break;
  }
  if (arcCount >= state[INCIDENT_VERTEX_COUNT] || predecessor == 0u) {
    state[VALID_INPUT] = 0u;
    return;
  }
  let arc = predecessor - 1u;
  increment = min(increment, getArcCapacity(arc));
  cursor = getArcTail(arc);
  arcCount++;
}
if (needsFeasibility) {
  increment = min(increment, u32(min(getBalance(cursor), -getBalance(endpoint))));
  setBalance(cursor, getBalance(cursor) - i32(increment));
  setBalance(endpoint, getBalance(endpoint) + i32(increment));
  state[REMAINING] -= increment;
}
cursor = endpoint;
for (var hop = 0u; hop < arcCount; hop++) {
  let arc = predecessors[cursor] - 1u;
  let edge = arc / 2u;
  if ((arc & 1u) == 0u) {
    state[FLOW_START + edge] += increment;
  } else {
    state[FLOW_START + edge] -= increment;
  }
  cursor = getArcTail(arc);
}
state[ITERATION_COUNT] += 1u;
`;

const PUBLISH_BODY = /* wgsl */ `
let validInput = state[VALID_INPUT] != 0u;
validity[validityOffset] = select(0u, 1u, validInput && state[REMAINING] == 0u);
var objective = vec2<u32>(0u, 0u);
for (var edge = 0u; edge < EDGE_COUNT; edge++) {
  var amount = 0u;
  if (validInput) {
    amount = state[FLOW_START + edge];
    let unitCost = costs[costsOffset + edge];
    let product = multiplyUint32Wide(amount, u32(abs(unitCost)));
    if (unitCost < 0) {
      objective = subtractUint64(objective, product);
    } else {
      objective = addUint64(objective, product);
    }
  }
  flow[flowOffset + edge] = amount;
}
// Shared arithmetic uses (high, low); the public port stores [low, high].
exactCost[exactCostOffset] = objective.y;
exactCost[exactCostOffset + 1u] = objective.x;
`;
