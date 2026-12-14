// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUGraphCoarsening} from './gpu-graph-coarsening';
import {
  addCoarseningContractionNodes,
  type CoarseningContractionScratch
} from './graph-coarsening-contraction';
import {
  CAN_MATCH_WGSL,
  COARSENING_STAGE_WORD_COUNT,
  COARSENING_STATE_WGSL,
  COARSENING_STATE_WORD_COUNT,
  type CoarseningKernel,
  type CoarseningRoundInput
} from './graph-coarsening-kernels';
import {addCoarseningMatchingNodes, type CoarseningMatchScratch} from './graph-coarsening-matching';
import {
  GPU_GRAPH_COARSENING_MAXIMUM_INPUT_WEIGHT,
  GPU_GRAPH_COARSENING_MINIMUM_POSITIVE_INPUT_WEIGHT,
  GRAPH_COARSENING_STATUS_FIELDS
} from './graph-coarsening-parameters';

const OPERATION = 'GPUGraphCoarsening';
const VALID_WEIGHT_WGSL = `
fn isValidWeight(value: f32) -> bool {
  let bits = bitcast<u32>(value);
  let minimum = bitcast<u32>(f32(${GPU_GRAPH_COARSENING_MINIMUM_POSITIVE_INPUT_WEIGHT}));
  let maximum = bitcast<u32>(f32(${GPU_GRAPH_COARSENING_MAXIMUM_INPUT_WEIGHT}));
  return (bits & 0x7fffffffu) == 0u || (bits >= minimum && bits <= maximum);
}
`;

export function getGraphCoarseningNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  contributor: GPUGraphCoarsening,
  targetParameter: Uint32Array | GraphDataView<'uint32'>
): readonly GPUCommandNode<Parameters>[] {
  const {id, props, nodeCount, edgeCapacity, maximumMatchingIterations} = contributor;
  const {topology, output} = props;
  const initialTarget = createSpatialStatisticsParameterNodes(
    graph,
    `${id}-target-node-count`,
    targetParameter
  );
  const nodes: GPUCommandNode<Parameters>[] = initialTarget.nodes;
  const bind = getWGSLKernelBinding;
  const createWordView = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', length);
  const createFloatView = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'float32', length);
  const state = createWordView('state', COARSENING_STATE_WORD_COUNT);
  const addKernel = (settings: CoarseningKernel<Parameters>, prefix = id) => {
    nodes.push(
      createWGSLKernelNode(graph, {
        ...settings,
        id: `${prefix}-${settings.id}`,
        operation: OPERATION,
        variant: settings.id
      })
    );
  };
  addKernel({
    id: 'initialize',
    bindings: [bind('parameters', initialTarget.parameters), bind('state', state, 'read_write')],
    invocationCount: 1,
    declarations: COARSENING_STATE_WGSL,
    body: `let requested = parameters[parametersOffset];
  state[stateOffset + INVALID_COUNT] = select(0u, 1u, requested == 0u || requested > ${nodeCount}u);
  state[stateOffset + LIVE_NODE_COUNT] = ${nodeCount}u;
  state[stateOffset + TARGET_NODE_COUNT] = requested;
  state[stateOffset + LEVEL_COUNT] = 0u;
  state[stateOffset + ITERATION_COUNT] = 0u;
  state[stateOffset + STALLED] = 0u;
  state[stateOffset + MATCHING_LIMIT_REACHED] = 0u;
  state[stateOffset + CANDIDATE_OVERFLOW] = 0u;`
  });
  addKernel({
    id: 'validate-offsets',
    bindings: [bind('offsetsIn', topology.offsets), bind('state', state, 'atomic')],
    invocationCount: nodeCount + 1,
    declarations: COARSENING_STATE_WGSL,
    body: `let offset = offsetsIn[offsetsInOffset + index];
  var bad = offset > ${edgeCapacity}u;
  if (index == 0u) {
    bad = bad || offset != 0u;
  } else {
    bad = bad || offset < offsetsIn[offsetsInOffset + index - 1u];
  }
  if (bad) { atomicAdd(&state[stateOffset + INVALID_COUNT], 1u); }`
  });
  if (props.nodeWeights) {
    addKernel({
      id: 'validate-node-weights',
      bindings: [bind('valuesIn', props.nodeWeights), bind('state', state, 'atomic')],
      invocationCount: nodeCount,
      declarations: COARSENING_STATE_WGSL + VALID_WEIGHT_WGSL,
      body: `if (!isValidWeight(valuesIn[valuesInOffset + index])) {
    atomicAdd(&state[stateOffset + INVALID_COUNT], 1u);
  }`
    });
  }
  if (topology.weights && edgeCapacity > 0) {
    addKernel({
      id: 'validate-edge-weights',
      bindings: [
        bind('offsetsIn', topology.offsets),
        bind('neighborsIn', topology.neighbors),
        bind('valuesIn', topology.weights),
        bind('state', state, 'atomic')
      ],
      invocationCount: edgeCapacity,
      declarations: COARSENING_STATE_WGSL + VALID_WEIGHT_WGSL,
      body: `if (index < offsetsIn[offsetsInOffset + ${nodeCount}u] &&
      neighborsIn[neighborsInOffset + index] < ${nodeCount}u &&
      !isValidWeight(valuesIn[valuesInOffset + index])) {
    atomicAdd(&state[stateOffset + INVALID_COUNT], 1u);
  }`
    });
  }

  if (props.maximumIterations > 0 && edgeCapacity > 0) {
    const initializeUnits = (name: string, length: number) => {
      const unitWeights = createFloatView(name, length);
      addKernel({
        id: `initialize-${name}`,
        bindings: [bind('weightsOut', unitWeights, 'read_write')],
        invocationCount: length,
        body: 'weightsOut[weightsOutOffset + index] = 1.0;'
      });
      return unitWeights;
    };
    let source: CoarseningRoundInput = {
      topology: {
        offsets: topology.offsets,
        neighbors: topology.neighbors,
        weights: topology.weights ?? initializeUnits('edge-units', edgeCapacity)
      },
      nodeWeights: props.nodeWeights ?? initializeUnits('node-units', nodeCount)
    };
    const matching: CoarseningMatchScratch = {
      state,
      stage: createWordView('level-state', COARSENING_STAGE_WORD_COUNT),
      choices: createWordView('choices', 2 * nodeCount),
      partners: createWordView('partners', nodeCount),
      edgeSources: createWordView('edge-sources', edgeCapacity),
      edgeStrengths: createWordView('edge-strengths', edgeCapacity),
      pairFlags: createWordView('pair-flags', nodeCount),
      pairRanks: createWordView('pair-ranks', nodeCount),
      nodeMask: createWordView('node-mask', nodeCount)
    };
    const contraction: CoarseningContractionScratch = {
      quotientSources: createWordView('quotient-sources', edgeCapacity),
      quotientEdgeCounts: createWordView('quotient-arc-counts', edgeCapacity),
      quotientCount: createWordView('quotient-count', 1),
      quotientOverflow: createWordView('quotient-overflow', 1),
      quotientGroupCounts: createWordView('quotient-group-counts', nodeCount),
      crossingNeighbors: createWordView('crossing-neighbors', edgeCapacity),
      bridgeCosts: createWordView('bridge-costs', nodeCount),
      edgeBounds: createWordView('edge-bounds', 2 * edgeCapacity)
    };
    const matchingGate = createWGSLDispatchGate(graph, {
      id: `${id}-matching-gate`,
      operation: OPERATION,
      shapes: [[nodeCount], [edgeCapacity], [1]]
    });
    const contractionGate = createWGSLDispatchGate(graph, {
      id: `${id}-contraction-gate`,
      operation: OPERATION,
      shapes: [[nodeCount], [edgeCapacity], [nodeCount + 1]]
    });
    for (const [index, level] of output.levels.entries()) {
      const levelId = `${id}-level-${index}`;
      const addLevelKernel = (settings: CoarseningKernel<Parameters>) =>
        addKernel(settings, levelId);
      addCoarseningMatchingNodes(
        graph,
        nodes,
        addLevelKernel,
        levelId,
        source,
        level,
        matching,
        matchingGate,
        contractionGate,
        maximumMatchingIterations
      );
      addCoarseningContractionNodes(
        graph,
        nodes,
        addLevelKernel,
        levelId,
        source,
        level,
        matching,
        contraction,
        contractionGate
      );
      source = level;
    }
  } else if (props.maximumIterations > 0) {
    // A physically empty CSR stalls on its first requested level.
    addKernel({
      id: 'no-edge-slots',
      bindings: [bind('state', state, 'read_write')],
      invocationCount: 1,
      declarations: COARSENING_STATE_WGSL + CAN_MATCH_WGSL,
      body: `if (canMatch()) {
    state[stateOffset + STALLED] = 1u;
    state[stateOffset + ITERATION_COUNT] = 1u;
  }`
    });
    for (const [index, level] of output.levels.entries()) {
      addKernel({
        id: `level-${index}-empty`,
        bindings: [
          bind('nodeCountOut', level.nodeCount, 'read_write'),
          bind('edgeCountOut', level.edgeCount, 'read_write')
        ],
        invocationCount: 1,
        body: `nodeCountOut[nodeCountOutOffset] = 0u;
  edgeCountOut[edgeCountOutOffset] = 0u;`
      });
    }
  }

  addKernel({
    id: 'publish-status',
    bindings: [
      bind('state', state),
      ...GRAPH_COARSENING_STATUS_FIELDS.map(name =>
        bind(`${name}Out`, output.status[name], 'read_write')
      )
    ],
    invocationCount: 1,
    declarations: COARSENING_STATE_WGSL,
    body: `let invalidRows = state[stateOffset + INVALID_COUNT];
  let valid = invalidRows == 0u;
  let reached = valid && state[stateOffset + LIVE_NODE_COUNT] == state[stateOffset + TARGET_NODE_COUNT];
  let degreeExceeded = state[stateOffset + CANDIDATE_OVERFLOW] != 0u;
  let exhausted = valid && !reached && state[stateOffset + STALLED] == 0u && !degreeExceeded;
  countOut[countOutOffset] = state[stateOffset + LEVEL_COUNT];
  iterationCountOut[iterationCountOutOffset] = state[stateOffset + ITERATION_COUNT];
  convergedOut[convergedOutOffset] = select(0u, 1u, reached);
  iterationLimitReachedOut[iterationLimitReachedOutOffset] = select(0u, 1u, exhausted);
  candidateOverflowOut[candidateOverflowOutOffset] = select(0u, 1u, degreeExceeded);
  invalidCountOut[invalidCountOutOffset] = invalidRows;
  completeOut[completeOutOffset] = select(0u, 1u, reached);`
  });
  return nodes;
}
