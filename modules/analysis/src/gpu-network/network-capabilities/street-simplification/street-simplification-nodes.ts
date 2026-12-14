// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUScan} from '@luma.gl/graph/gpu-primitives';
import {validateGraphViewsBelongToGraph} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  createFillNode,
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {validateNetworkViewBindings} from '../../network-view-utils';
import type {GPUStreetSimplificationProps} from './gpu-street-simplification';
import {
  COUNT_STREET_HEADS_DECLARATIONS,
  COUNT_STREET_HEADS_WGSL,
  JUMP_STREET_CYCLES_WGSL,
  JUMP_STREET_PATHS_DECLARATIONS,
  JUMP_STREET_PATHS_WGSL,
  REGISTER_STREET_INCIDENCE_DECLARATIONS,
  REGISTER_STREET_INCIDENCE_WGSL,
  SCATTER_STREET_BEARINGS_DECLARATIONS,
  SCATTER_STREET_BEARINGS_WGSL,
  SCATTER_STREET_CHAINS_DECLARATIONS,
  SCATTER_STREET_CHAINS_WGSL,
  SCATTER_STREET_SOURCES_DECLARATIONS,
  SCATTER_STREET_SOURCES_WGSL,
  SEED_STREET_CYCLES_DECLARATIONS,
  SEED_STREET_CYCLES_WGSL,
  SEED_STREET_PATHS_DECLARATIONS,
  SEED_STREET_PATHS_WGSL
} from './street-simplification-kernels';
import {CYCLE_STATE_WORD_COUNT, PATH_STATE_WORD_COUNT} from './street-simplification-parameters';

export const STREET_SIMPLIFICATION_OPERATION = 'GPUStreetSimplification';

export function getStreetSimplificationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUStreetSimplificationProps,
  maximumIterations: number
): GPUCommandNode<Parameters>[] {
  const operation = STREET_SIMPLIFICATION_OPERATION;
  const {edgeNodes, edgeIds, weights: edgeCosts, nodePositions, preservedNodes, output} = props;
  const {status, ids, chainNodes, chainCosts, endpointBearings, chainOffsets} = output;
  const {sourceEdgeIds, sourceEdgeRows, sourceEdgeDirections} = output;
  const edgeCount = edgeNodes.length;
  const halfEdgeCount = edgeCount * 2;
  const nodeCount = nodePositions.length;
  const chainCapacity = ids.length;
  const views = [
    edgeNodes,
    edgeIds,
    edgeCosts,
    nodePositions,
    preservedNodes,
    ids,
    chainNodes,
    chainCosts,
    endpointBearings,
    chainOffsets,
    sourceEdgeIds,
    sourceEdgeRows,
    sourceEdgeDirections,
    ...Object.values(status)
  ];
  validateGraphViewsBelongToGraph(id, graph, views);
  validateNetworkViewBindings(
    id,
    graph,
    views.filter(view => view && view.length !== 0),
    edgeCount === 0
      ? {}
      : {
          'street node incidence table': nodeCount * 4,
          'street cycle jump table': halfEdgeCount * CYCLE_STATE_WORD_COUNT * 4,
          'street path jump table': halfEdgeCount * PATH_STATE_WORD_COUNT * 4
        }
  );

  const statusBindings = [
    getWGSLKernelBinding('count', status.count, 'read_write'),
    getWGSLKernelBinding('requiredCount', status.requiredCount, 'read_write'),
    getWGSLKernelBinding('overflow', status.overflow, 'read_write'),
    getWGSLKernelBinding('complete', status.complete, 'read_write'),
    getWGSLKernelBinding('chainOffsets', chainOffsets, 'read_write')
  ];
  if (edgeCount === 0) {
    return [
      createWGSLKernelNode(graph, {
        id: `${id}-publish-empty`,
        operation,
        variant: 'publish-empty',
        bindings: [
          ...statusBindings,
          getWGSLKernelBinding('invalidCount', status.invalidCount, 'read_write')
        ],
        invocationCount: 1,
        body: `
  count[countOffset] = 0u;
  requiredCount[requiredCountOffset] = 0u;
  overflow[overflowOffset] = 0u;
  complete[completeOffset] = 1u;
  chainOffsets[chainOffsetsOffset] = 0u;
  invalidCount[invalidCountOffset] = 0u;`
      })
    ];
  }

  const scratch = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', length);
  const degree = scratch('degree', nodeCount);
  const incidence = scratch('incidence', nodeCount);
  const edgeValidity = scratch('edge-validity', edgeCount);
  const links = scratch('links', halfEdgeCount);
  const cycleState = scratch('cycle-state', halfEdgeCount * CYCLE_STATE_WORD_COUNT);
  const pathState = scratch('path-state', halfEdgeCount * PATH_STATE_WORD_COUNT);
  const headCounts = scratch('head-counts', halfEdgeCount);
  const sourceCounts = scratch('source-counts', halfEdgeCount);
  const headStarts = scratch('head-starts', halfEdgeCount);
  const sourceStarts = scratch('source-starts', halfEdgeCount);
  const nodes: GPUCommandNode<Parameters>[] = [
    ...(
      [
        ['degree', degree],
        ['incidence', incidence],
        ['invalid-count', status.invalidCount]
      ] as const
    ).map(([name, view]) =>
      createFillNode(graph, {id: `${id}-clear-${name}`, operation, view, type: 'u32', value: '0u'})
    ),
    createWGSLKernelNode(graph, {
      id: `${id}-register-incidence`,
      operation,
      variant: 'register-incidence',
      bindings: [
        getWGSLKernelBinding('edgeNodes', edgeNodes),
        getWGSLKernelBinding('edgeIds', edgeIds),
        getWGSLKernelBinding('edgeCosts', edgeCosts),
        // Read raw coordinate words here so subnormal inputs cannot flush before validation.
        {name: 'nodePositions', view: nodePositions, type: 'u32', access: 'read'},
        getWGSLKernelBinding('edgeValidity', edgeValidity, 'read_write'),
        getWGSLKernelBinding('degree', degree, 'atomic'),
        getWGSLKernelBinding('incidence', incidence, 'atomic'),
        getWGSLKernelBinding('invalidCount', status.invalidCount, 'atomic')
      ],
      invocationCount: edgeCount,
      declarations: `const NODE_COUNT: u32 = ${nodeCount}u;
${REGISTER_STREET_INCIDENCE_DECLARATIONS}`,
      body: REGISTER_STREET_INCIDENCE_WGSL
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-seed-cycles`,
      operation,
      variant: 'seed-cycles',
      bindings: [
        getWGSLKernelBinding('edgeNodes', edgeNodes),
        getWGSLKernelBinding('edgeCosts', edgeCosts),
        getWGSLKernelBinding('degree', degree),
        getWGSLKernelBinding('incidence', incidence),
        getWGSLKernelBinding('edgeValidity', edgeValidity),
        getWGSLKernelBinding('links', links, 'read_write'),
        getWGSLKernelBinding('state', cycleState, 'read_write'),
        ...(preservedNodes ? [getWGSLKernelBinding('preservedNodes', preservedNodes)] : [])
      ],
      invocationCount: halfEdgeCount,
      declarations: `
fn isPreservedNode(node: u32) -> bool {
  return ${preservedNodes ? 'preservedNodes[preservedNodesOffset + node] != 0u' : 'false'};
}
${SEED_STREET_CYCLES_DECLARATIONS}`,
      body: SEED_STREET_CYCLES_WGSL
    }),
    ...getJumpNodes(graph, {
      id: `${id}-cycle`,
      state: cycleState,
      wordCount: CYCLE_STATE_WORD_COUNT,
      halfEdgeCount,
      maximumIterations,
      declarations: 'const NONE: u32 = 0xffffffffu;',
      body: JUMP_STREET_CYCLES_WGSL
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-seed-paths`,
      operation,
      variant: 'seed-paths',
      bindings: [
        getWGSLKernelBinding('edgeNodes', edgeNodes),
        getWGSLKernelBinding('edgeCosts', edgeCosts),
        getWGSLKernelBinding('nodePositions', nodePositions),
        getWGSLKernelBinding('edgeValidity', edgeValidity),
        getWGSLKernelBinding('links', links),
        getWGSLKernelBinding('cycleState', cycleState),
        getWGSLKernelBinding('state', pathState, 'read_write')
      ],
      invocationCount: halfEdgeCount,
      declarations: SEED_STREET_PATHS_DECLARATIONS,
      body: SEED_STREET_PATHS_WGSL
    }),
    ...getJumpNodes(graph, {
      id: `${id}-path`,
      state: pathState,
      wordCount: PATH_STATE_WORD_COUNT,
      halfEdgeCount,
      maximumIterations,
      declarations: `const NONE: u32 = 0xffffffffu;\n${JUMP_STREET_PATHS_DECLARATIONS}`,
      body: JUMP_STREET_PATHS_WGSL
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-count-heads`,
      operation,
      variant: 'count-heads',
      bindings: [
        getWGSLKernelBinding('pathState', pathState),
        getWGSLKernelBinding('headCounts', headCounts, 'read_write'),
        getWGSLKernelBinding('sourceCounts', sourceCounts, 'read_write')
      ],
      invocationCount: halfEdgeCount,
      declarations: COUNT_STREET_HEADS_DECLARATIONS,
      body: COUNT_STREET_HEADS_WGSL
    }),
    ...new GPUScan({
      id: `${id}-head-scan`,
      input: headCounts,
      output: headStarts
    }).getCommandNodes(graph),
    ...new GPUScan({
      id: `${id}-source-scan`,
      input: sourceCounts,
      output: sourceStarts
    }).getCommandNodes(graph)
  ];

  const capacityDeclarations = `const CHAIN_CAPACITY: u32 = ${chainCapacity}u;`;
  if (chainCapacity !== 0) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-scatter-chains`,
        operation,
        variant: 'scatter-chains',
        bindings: [
          getWGSLKernelBinding('edgeNodes', edgeNodes),
          getWGSLKernelBinding('pathState', pathState),
          getWGSLKernelBinding('headStarts', headStarts),
          getWGSLKernelBinding('sourceCounts', sourceCounts),
          getWGSLKernelBinding('ids', ids, 'read_write'),
          getWGSLKernelBinding('chainNodes', chainNodes, 'read_write'),
          getWGSLKernelBinding('chainCosts', chainCosts, 'read_write')
        ],
        invocationCount: halfEdgeCount,
        declarations: `${capacityDeclarations}\n${SCATTER_STREET_CHAINS_DECLARATIONS}`,
        body: SCATTER_STREET_CHAINS_WGSL
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-scatter-bearings`,
        operation,
        variant: 'scatter-bearings',
        bindings: [
          getWGSLKernelBinding('edgeNodes', edgeNodes),
          getWGSLKernelBinding('nodePositions', nodePositions),
          getWGSLKernelBinding('pathState', pathState),
          getWGSLKernelBinding('headStarts', headStarts),
          getWGSLKernelBinding('sourceCounts', sourceCounts),
          getWGSLKernelBinding('sourceStarts', sourceStarts),
          getWGSLKernelBinding('endpointBearings', endpointBearings, 'read_write'),
          getWGSLKernelBinding('chainOffsets', chainOffsets, 'read_write')
        ],
        invocationCount: halfEdgeCount,
        declarations: `${capacityDeclarations}\n${SCATTER_STREET_BEARINGS_DECLARATIONS}`,
        body: SCATTER_STREET_BEARINGS_WGSL
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-scatter-sources`,
        operation,
        variant: 'scatter-sources',
        bindings: [
          getWGSLKernelBinding('edgeIds', edgeIds),
          getWGSLKernelBinding('pathState', pathState),
          getWGSLKernelBinding('headStarts', headStarts),
          getWGSLKernelBinding('sourceStarts', sourceStarts),
          getWGSLKernelBinding('sourceEdgeIds', sourceEdgeIds, 'read_write'),
          getWGSLKernelBinding('sourceEdgeRows', sourceEdgeRows, 'read_write'),
          getWGSLKernelBinding('sourceEdgeDirections', sourceEdgeDirections, 'read_write')
        ],
        invocationCount: edgeCount,
        declarations: `${capacityDeclarations}\n${SCATTER_STREET_SOURCES_DECLARATIONS}`,
        body: SCATTER_STREET_SOURCES_WGSL
      })
    );
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish-status`,
      operation,
      variant: 'publish-status',
      bindings: [
        ...statusBindings,
        getWGSLKernelBinding('headCounts', headCounts),
        getWGSLKernelBinding('headStarts', headStarts),
        getWGSLKernelBinding('invalidCount', status.invalidCount)
      ],
      invocationCount: 1,
      declarations: `${capacityDeclarations}\nconst LAST_HALF_EDGE: u32 = ${halfEdgeCount - 1}u;`,
      body: `
  let required = headStarts[headStartsOffset + LAST_HALF_EDGE] +
    headCounts[headCountsOffset + LAST_HALF_EDGE];
  count[countOffset] = min(required, CHAIN_CAPACITY);
  requiredCount[requiredCountOffset] = required;
  overflow[overflowOffset] = select(0u, 1u, required > CHAIN_CAPACITY);
  complete[completeOffset] = select(0u, 1u,
    required <= CHAIN_CAPACITY && invalidCount[invalidCountOffset] == 0u);
  chainOffsets[chainOffsetsOffset] = 0u;`
    })
  );
  return nodes;
}

/** Commits synchronously from a disjoint table so the final state never depends on gate parity. */
function getJumpNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    state: GraphDataView<'uint32'>;
    wordCount: number;
    halfEdgeCount: number;
    maximumIterations: number;
    declarations: string;
    body: string;
  }
): GPUCommandNode<Parameters>[] {
  const {id, state, wordCount, halfEdgeCount, maximumIterations, declarations, body} = props;
  if (maximumIterations === 0) return [];

  const operation = STREET_SIMPLIFICATION_OPERATION;
  const nextState = createTransientView(graph, `${id}-next-state`, 'uint32', state.length);
  const pending = createTransientView(graph, `${id}-pending`, 'uint32', 1);
  const gate = createWGSLDispatchGate(graph, {
    id: `${id}-gate`,
    operation,
    shapes: [[halfEdgeCount]]
  });
  const wordCountDeclaration = `const STATE_WORDS: u32 = ${wordCount}u;`;
  const markPending = `
  if (successor != 0xffffffffu && atomicLoad(&pending[pendingOffset]) == 0u) {
    atomicOr(&pending[pendingOffset], 1u);
  }`;
  const updateGate = (stage: number) =>
    createWGSLKernelNode(graph, {
      id: `${id}-update-${stage}`,
      operation,
      variant: 'update-jump-gate',
      bindings: [getWGSLKernelBinding('pending', pending, 'atomic'), gate.binding],
      invocationCount: 1,
      body: `
  let remaining = atomicExchange(&pending[pendingOffset], 0u);
  ${gate.armWGSL}
  if (remaining == 0u) { ${gate.disarmWGSL} }`
    });
  const nodes: GPUCommandNode<Parameters>[] = [
    createFillNode(graph, {
      id: `${id}-clear-pending`,
      operation,
      view: pending,
      type: 'u32',
      value: '0u'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-initial-pending`,
      operation,
      variant: 'initial-jump-pending',
      bindings: [
        getWGSLKernelBinding('state', state),
        getWGSLKernelBinding('pending', pending, 'atomic')
      ],
      invocationCount: halfEdgeCount,
      declarations: wordCountDeclaration,
      body: `let successor = state[stateOffset + index * STATE_WORDS];\n${markPending}`
    }),
    updateGate(0)
  ];
  const copyFields = Array.from(
    {length: wordCount},
    (_, word) =>
      `state[stateOffset + base + ${word}u] = nextState[nextStateOffset + base + ${word}u];`
  ).join('\n  ');
  for (let iteration = 0; iteration < maximumIterations; iteration++) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-jump-${iteration}`,
        operation,
        variant: 'jump-streets',
        bindings: [
          getWGSLKernelBinding('state', state),
          getWGSLKernelBinding('nextState', nextState, 'read_write')
        ],
        invocationCount: halfEdgeCount,
        declarations: `${wordCountDeclaration}\n${declarations}`,
        body,
        ...gate.getGate(0)
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-commit-${iteration}`,
        operation,
        variant: 'commit-street-jump',
        bindings: [
          getWGSLKernelBinding('nextState', nextState),
          getWGSLKernelBinding('state', state, 'read_write'),
          getWGSLKernelBinding('pending', pending, 'atomic')
        ],
        invocationCount: halfEdgeCount,
        declarations: wordCountDeclaration,
        body: `
  let base = index * STATE_WORDS;
  ${copyFields}
  let successor = nextState[nextStateOffset + base];
  ${markPending}`,
        ...gate.getGate(0)
      })
    );
    if (iteration + 1 < maximumIterations) nodes.push(updateGate(iteration + 1));
  }
  return nodes;
}
