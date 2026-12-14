// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {fp64arithmetic} from '@luma.gl/shaders';
import {
  GPU_POSE_RECORD_LAYOUT,
  GPU_QUATERNION_POSE_RECORD_LAYOUT
} from '../../analysis-core/contracts/camera-geometry';
import {
  GPUPoseRecordConvert,
  type GPUPoseRecordConvertMode
} from '../../analysis-core/contracts/gpu-pose-record-convert';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {getFixedPointHeadroomBits} from '../../analysis-core/kernels/fixed-point-accumulator';
import {
  getGLMFieldReductionDispatchShape,
  getGLMFieldReductionLevelSizes,
  getGLMFieldReductionNodes
} from '../../analysis-core/kernels/glm-field-reduction';
import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {validateGPUStorageBindingByteLength} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createFillNode,
  createWGSLDispatchGate,
  createWGSLKernelNode,
  type WGSLDispatchGate,
  type WGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUPoseGraphOptimization} from './gpu-pose-graph-optimization';
import {
  CONTROL_WORDS,
  EDGE_BLOCK_WORDS,
  EDGE_TERM_WORDS,
  NODE_ITERATE_WORDS,
  NODE_SYSTEM_WORDS,
  NODE_TERM_WORDS,
  POSE_GRAPH_CONTROL_WGSL,
  POSE_GRAPH_FINITE_WGSL,
  POSE_GRAPH_INITIALIZE_BODY,
  POSE_GRAPH_INITIAL_OBJECTIVE_BODY,
  POSE_GRAPH_INITIAL_OBJECTIVE_WGSL,
  POSE_GRAPH_LINEARIZE_BODY,
  POSE_GRAPH_LINEARIZE_WGSL,
  POSE_GRAPH_PARAMETER_WGSL,
  POSE_GRAPH_REACH_BODY,
  POSE_GRAPH_REACH_WGSL,
  POSE_GRAPH_TOPOLOGY_WGSL,
  POSE_GRAPH_TRIAL_LOSS_BODY,
  POSE_GRAPH_TRIAL_LOSS_WGSL,
  POSE_GRAPH_VALIDATE_EDGES_BODY,
  POSE_GRAPH_VALIDATE_EDGES_WGSL,
  POSE_GRAPH_VALIDATE_NODES_BODY,
  POSE_GRAPH_VALIDATE_NODES_WGSL,
  TOPOLOGY_STATE_WORDS
} from './pose-graph-optimization-kernels';
import {
  POSE_GRAPH_ADVANCE_BODY,
  POSE_GRAPH_ASSEMBLE_BODY,
  POSE_GRAPH_ASSEMBLE_WGSL,
  POSE_GRAPH_BEGIN_BODY,
  POSE_GRAPH_CURVATURE_BODY,
  POSE_GRAPH_DECISION_WGSL,
  POSE_GRAPH_FACTOR_WGSL,
  POSE_GRAPH_LINEAR_UPDATE_BODY,
  POSE_GRAPH_NEXT_DIRECTION_BODY,
  POSE_GRAPH_NODE_TOTALS_BODY,
  POSE_GRAPH_PCG_LAYOUT_WGSL,
  POSE_GRAPH_PCG_WGSL,
  POSE_GRAPH_PRODUCT_BODY,
  POSE_GRAPH_PROPOSAL_BODY,
  POSE_GRAPH_PROPOSAL_WGSL,
  POSE_GRAPH_TRIAL_DECISION_BODY
} from './pose-graph-pcg-kernels';

import {
  getPoseGraphLossDigitWGSL,
  getPoseGraphLossSignWGSL,
  POSE_GRAPH_LOSS_SCALE_WGSL,
  POSE_GRAPH_TRIAL_FIELD_COUNT
} from './pose-graph-loss-reduction';

const OPERATION = 'GPUPoseGraphOptimization';

/** Upper bound with room for the published initial-loss reduction's hierarchical passes. */
export function estimatePoseGraphOptimizationNodes(
  nodeCount: number,
  maximumIterations: number,
  maximumLinearIterations: number
): number {
  return (
    39 +
    (maximumIterations > 0 ? 2 : 0) +
    2 * (nodeCount - 1) +
    maximumIterations * (15 + 10 * maximumLinearIterations)
  );
}

function read(
  name: string,
  view: GraphDataView,
  type: WGSLKernelBinding['type'] = 'u32'
): WGSLKernelBinding {
  return {name, view, type, access: 'read'};
}

function write(
  name: string,
  view: GraphDataView,
  type: WGSLKernelBinding['type'] = 'u32'
): WGSLKernelBinding {
  return {name, view, type, access: 'read_write'};
}

export function getPoseGraphOptimizationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUPoseGraphOptimization['props']
): readonly GPUCommandNode<Parameters>[] {
  const {nodeCount, edgeCount, maximumIterations, maximumLinearIterations, output} = props;
  const nodeLevels = getGLMFieldReductionLevelSizes(nodeCount);
  const edgeLevels = getGLMFieldReductionLevelSizes(edgeCount);
  const largestGateWordCount =
    3 *
    Math.max(
      2 * Math.ceil((nodeCount - 1) / 2),
      (3 + nodeLevels.length + 2 * edgeLevels.length) *
        Math.max(1, Math.ceil(maximumIterations / 2)),
      (2 + nodeLevels.length) *
        Math.max(1, Math.ceil((maximumIterations * maximumLinearIterations) / 2))
    );
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'round gate storage',
    largestGateWordCount * 4,
    'reduce nodeCount, maximumIterations or maximumLinearIterations'
  );
  const scratch = <Format extends 'uint32' | 'float32'>(
    name: string,
    format: Format,
    length: number
  ) => createContributorTransientView(graph, `${id}-internal-${name}`, format, length);
  const control = scratch('control', 'uint32', CONTROL_WORDS);
  const topologyState = scratch('topology-state', 'uint32', TOPOLOGY_STATE_WORDS);
  const reach = scratch('reach', 'uint32', 2 * nodeCount);
  const poseWords = GPU_POSE_RECORD_LAYOUT.wordCount;
  const quaternionWords = GPU_QUATERNION_POSE_RECORD_LAYOUT.wordCount;
  const poseMatrices = scratch('pose-matrices', 'float32', poseWords * nodeCount);
  const poses = scratch('poses', 'float32', quaternionWords * nodeCount);
  const trialPoses = scratch('trial-poses', 'float32', quaternionWords * nodeCount);
  const relativeQuaternions = scratch(
    'relative-quaternions',
    'float32',
    quaternionWords * edgeCount
  );
  const nodeConversionStatus = scratch('node-conversion-status', 'uint32', nodeCount);
  const edgeConversionStatus = scratch('edge-conversion-status', 'uint32', edgeCount);
  const informationFactors = scratch('information-factors', 'float32', 36 * edgeCount);
  const edgeBlocks = scratch('edge-blocks', 'float32', EDGE_BLOCK_WORDS * edgeCount);
  const initialLoss = scratch('initial-loss', 'float32', edgeCount);
  const totalInitialLoss = scratch('total-initial-loss', 'float32', 1);
  const system = scratch('system', 'float32', NODE_SYSTEM_WORDS * nodeCount);
  const vectors = scratch('vectors', 'float32', NODE_ITERATE_WORDS * nodeCount);
  const nodeTerms = scratch('node-terms', 'float32', NODE_TERM_WORDS * nodeCount);
  const edgeTerms = scratch('edge-terms', 'float32', EDGE_TERM_WORDS * edgeCount);
  const nodePartials = nodeLevels.map((size, level) =>
    scratch(`node-partials-${level}`, 'float32', size * NODE_TERM_WORDS)
  );
  const exponentPartials = edgeLevels.map((size, level) =>
    scratch(`loss-exponents-${level}`, 'float32', size)
  );
  const lossPartials = edgeLevels.map((size, level) =>
    scratch(`loss-partials-${level}`, 'float32', size * POSE_GRAPH_TRIAL_FIELD_COUNT)
  );
  const nodeReductionShapes = nodeLevels.map(size =>
    getGLMFieldReductionDispatchShape(size, NODE_TERM_WORDS)
  );

  const nodes: GPUCommandNode<Parameters>[] = [];

  // Each round's indirect slots start at zero on replay and have exactly one producer.
  // Consecutive decisions alternate banks so a decision can enable its successor
  // without binding the current indirect buffer for storage writes.
  const roundGates = (
    name: string,
    count: number,
    shapes: readonly (readonly [number, number?])[]
  ) => {
    const template = createWGSLDispatchGate(graph, {
      id: `${id}-internal-${name}-template`,
      operation: OPERATION,
      shapes
    });
    const banks = [0, 1].map(parity => {
      const slots = Math.max(1, Math.ceil((count - parity) / 2));
      const dispatch = createWGSLDispatchGate(graph, {
        id: `${id}-internal-${name}-${parity}`,
        operation: OPERATION,
        shapes: Array.from({length: slots}, () => shapes).flat()
      });
      nodes.push(
        createFillNode(graph, {
          id: `${id}-clear-${name}-${parity}`,
          operation: OPERATION,
          view: dispatch.view,
          type: 'u32',
          value: '0u'
        })
      );
      return dispatch;
    });
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-initialize-${name}-template`,
        operation: OPERATION,
        invocationCount: 1,
        bindings: [template.binding],
        body: template.armWGSL
      })
    );
    function round(roundIndex: number) {
      const dispatch = banks[roundIndex % 2];
      const firstSlot = Math.floor(roundIndex / 2) * shapes.length;
      return {
        dispatch,
        firstSlot,
        gate(slot: number) {
          return dispatch.getGate(firstSlot + slot);
        }
      };
    }
    function arm(roundIndex: number) {
      const {dispatch, firstSlot} = round(roundIndex);
      return {
        bindings: [dispatch.binding, read('dispatchTemplate', template.view)],
        declarations: 'override ROUND_GATE_FIRST_WORD: u32;',
        constants: {ROUND_GATE_FIRST_WORD: firstSlot * 3},
        body: Array.from(
          {length: shapes.length * 3},
          (_, word) =>
            `dispatch[dispatchOffset + ROUND_GATE_FIRST_WORD + ${word}u] = dispatchTemplate[dispatchTemplateOffset + ${word}u];`
        ).join('\n')
      };
    }
    return {round, arm};
  };

  const reachGates = roundGates('reach', nodeCount - 1, [[nodeCount], [1]]);
  const outerNodeReductionSlot = 3;
  const outerExponentSlot = outerNodeReductionSlot + nodeLevels.length;
  const outerLossSlot = outerExponentSlot + edgeLevels.length;
  const outerGates = roundGates('outer', maximumIterations, [
    [edgeCount],
    [nodeCount],
    [1],
    ...nodeReductionShapes,
    ...edgeLevels.map(size => getGLMFieldReductionDispatchShape(size, 1)),
    ...edgeLevels.map(size => getGLMFieldReductionDispatchShape(size, POSE_GRAPH_TRIAL_FIELD_COUNT))
  ]);
  const linearGates = roundGates('linear', maximumIterations * maximumLinearIterations, [
    [nodeCount],
    [1],
    ...nodeReductionShapes
  ]);

  const add = (
    name: string,
    props: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation' | 'variant'>
  ) => {
    nodes.push(
      createWGSLKernelNode(graph, {
        ...props,
        id: `${id}-${name}`,
        operation: OPERATION
      })
    );
  };
  const controlRead = read('control', control);
  const controlWrite = write('control', control);
  const topology = write('topologyState', topologyState, 'atomic<u32>');
  const rowOffsets = read('rowOffsets', props.rowOffsets);
  const incidences = read('incidences', props.incidences);
  const edgeNodes = read('edgeNodes', props.edgeNodes);
  const parameters = read('parameters', props.parameters);
  const relativePoses = read('relativePoses', relativeQuaternions);

  const convert = (
    name: string,
    mode: GPUPoseRecordConvertMode,
    records: GraphDataView<'float32'>,
    destination: GraphDataView<'float32'>,
    rowStatus: GraphDataView<'uint32'>
  ) => {
    nodes.push(
      ...new GPUPoseRecordConvert({
        id: `${id}-internal-${name}`,
        mode,
        records,
        poseCount: rowStatus.length,
        output: {records: destination, rowStatus}
      }).getCommandNodes(graph)
    );
  };

  add('initialize', {
    bindings: [controlWrite, topology, parameters],
    invocationCount: 1,
    declarations:
      POSE_GRAPH_CONTROL_WGSL +
      POSE_GRAPH_PARAMETER_WGSL +
      POSE_GRAPH_FINITE_WGSL +
      POSE_GRAPH_TOPOLOGY_WGSL,
    body: POSE_GRAPH_INITIALIZE_BODY
  });
  // The solver works in camera-to-world internally. Public absolute records
  // follow odometry's world-to-camera path convention.
  convert(
    'invert-initial-poses',
    'invert',
    props.initialWorldToCamera,
    poseMatrices,
    nodeConversionStatus
  );
  convert('initial-quaternions', 'matrixToQuaternion', poseMatrices, poses, nodeConversionStatus);
  let relativeMatrices = props.measurement.records;
  if (props.measurement.port === 'sourceToDestination') {
    relativeMatrices = scratch('inverted-measurements', 'float32', poseWords * edgeCount);
    convert(
      'invert-measurements',
      'invert',
      props.measurement.records,
      relativeMatrices,
      edgeConversionStatus
    );
  }
  convert(
    'measurement-quaternions',
    'matrixToQuaternion',
    relativeMatrices,
    relativeQuaternions,
    edgeConversionStatus
  );
  // The converter replaces an unusable row with NaNs. Validation below
  // folds that per-row result into the graph's invalid-input status.
  add('validate-nodes', {
    bindings: [
      read('poses', poses),
      rowOffsets,
      incidences,
      edgeNodes,
      write('reach', reach),
      topology
    ],
    invocationCount: nodeCount,
    constants: {EDGE_COUNT: edgeCount},
    declarations: POSE_GRAPH_VALIDATE_NODES_WGSL,
    body: POSE_GRAPH_VALIDATE_NODES_BODY
  });
  add('validate-edges', {
    bindings: [
      edgeNodes,
      relativePoses,
      read('information', props.information),
      write('informationFactors', informationFactors, 'f32'),
      topology
    ],
    invocationCount: edgeCount,
    constants: {NODE_COUNT: nodeCount},
    declarations: POSE_GRAPH_VALIDATE_EDGES_WGSL,
    body: POSE_GRAPH_VALIDATE_EDGES_BODY
  });
  add('initial-objective', {
    bindings: [
      edgeNodes,
      read('poses', poses),
      relativePoses,
      read('informationFactors', informationFactors, 'f32'),
      read('initialRecords', props.initialWorldToCamera, 'f32'),
      write('initialLoss', initialLoss, 'f32'),
      parameters,
      topology
    ],
    invocationCount: edgeCount,
    declarations: POSE_GRAPH_INITIAL_OBJECTIVE_WGSL,
    body: POSE_GRAPH_INITIAL_OBJECTIVE_BODY,
    modules: [fp64arithmetic]
  });
  nodes.push(
    ...new GPUReduction({
      id: `${id}-internal-initial-objective`,
      input: initialLoss,
      output: totalInitialLoss,
      operation: 'sum'
    }).getCommandNodes(graph)
  );

  const firstReach = reachGates.arm(0);
  add('start-reachability', {
    bindings: [topology, ...firstReach.bindings],
    invocationCount: 1,
    declarations: POSE_GRAPH_TOPOLOGY_WGSL + firstReach.declarations,
    constants: firstReach.constants,
    body: `if (atomicLoad(&topologyState[topologyStateOffset + TOPOLOGY_INVALID]) == 0u) { ${firstReach.body} }`
  });
  for (let round = 0; round < nodeCount - 1; round++) {
    const current = reachGates.round(round);
    add(`reach-${round}`, {
      ...current.gate(0),
      bindings: [rowOffsets, incidences, edgeNodes, write('reach', reach), topology],
      invocationCount: nodeCount,
      constants: {READ_SIDE: round % 2},
      declarations: POSE_GRAPH_REACH_WGSL,
      body: POSE_GRAPH_REACH_BODY
    });
    if (round + 1 < nodeCount - 1) {
      const next = reachGates.arm(round + 1);
      add(`check-reach-${round}`, {
        ...current.gate(1),
        bindings: [topology, ...next.bindings],
        invocationCount: 1,
        declarations: POSE_GRAPH_TOPOLOGY_WGSL + next.declarations + 'override NODE_COUNT: u32;',
        constants: {...next.constants, NODE_COUNT: nodeCount},
        body: `let reached = atomicLoad(&topologyState[topologyStateOffset + REACHED_COUNT]);
          let previous = atomicExchange(&topologyState[topologyStateOffset + PREVIOUS_REACHED_COUNT], reached);
          if (previous != reached && reached < NODE_COUNT) { ${next.body} }`
      });
    }
  }
  const firstOuter = maximumIterations > 0 ? outerGates.arm(0) : undefined;
  add('finish-validation', {
    bindings: [
      topology,
      controlWrite,
      read('totalInitialLoss', totalInitialLoss, 'f32'),
      ...(firstOuter?.bindings ?? [])
    ],
    invocationCount: 1,
    constants: {...firstOuter?.constants, NODE_COUNT: nodeCount},
    declarations:
      POSE_GRAPH_CONTROL_WGSL +
      POSE_GRAPH_FINITE_WGSL +
      POSE_GRAPH_TOPOLOGY_WGSL +
      'override NODE_COUNT: u32;' +
      (firstOuter?.declarations ?? ''),
    body: `let loss = totalInitialLoss[totalInitialLossOffset];
      if (atomicLoad(&topologyState[topologyStateOffset + TOPOLOGY_INVALID]) != 0u) {
        control[controlOffset + OUTCOME] = INVALID_INPUT;
      } else if (atomicLoad(&topologyState[topologyStateOffset + INITIAL_NUMERICAL_FAILURE]) != 0u || !isFiniteValue(loss)) {
        control[controlOffset + OUTCOME] = DIVERGED;
      } else {
        control[controlOffset + OBJECTIVE] = bitcast<u32>(loss);
        if (atomicLoad(&topologyState[topologyStateOffset + REACHED_COUNT]) != NODE_COUNT) {
          control[controlOffset + OUTCOME] = SINGULAR;
        }
      }
      ${firstOuter ? `if (control[controlOffset + OUTCOME] == WORKING) { ${firstOuter.body} }` : ''}`
  });

  type Round = {
    dispatch: WGSLDispatchGate<Parameters>;
    firstSlot: number;
    gate(slot: number): ReturnType<WGSLDispatchGate<Parameters>['getGate']>;
  };
  const reduceNodesAndDecide = (
    name: string,
    round: Round,
    reductionSlot: number,
    decisionSlot: number,
    decision: string,
    useParameters = false
  ) => {
    nodes.push(
      ...getGLMFieldReductionNodes(graph, {
        id: `${id}-${name}-fields`,
        operation: OPERATION,
        rowCount: nodeCount,
        fieldCount: NODE_TERM_WORDS,
        partials: nodePartials,
        leafBindings: [read('nodeTerms', nodeTerms, 'f32')],
        leafDeclarations: '',
        leafExpression: `nodeTerms[nodeTermsOffset + row * ${NODE_TERM_WORDS}u + field]`,
        reduction: 'sum',
        neutralValue: '0.0',
        gate: {dispatch: round.dispatch, firstSlot: round.firstSlot + reductionSlot}
      })
    );
    add(name, {
      ...round.gate(decisionSlot),
      bindings: [
        read('terms', nodePartials[nodePartials.length - 1], 'f32'),
        controlWrite,
        ...(useParameters ? [parameters] : [])
      ],
      invocationCount: 1,
      declarations: POSE_GRAPH_DECISION_WGSL + (useParameters ? POSE_GRAPH_PARAMETER_WGSL : ''),
      body: POSE_GRAPH_NODE_TOTALS_BODY + decision
    });
  };
  const proposalGuard = `if (control[controlOffset + OUTCOME] != WORKING ||
      (control[controlOffset + LINEAR_OUTCOME] != WORKING &&
       control[controlOffset + LINEAR_OUTCOME] != CONVERGED)) { return; }`;

  for (let iteration = 0; iteration < maximumIterations; iteration++) {
    const prefix = `iterate-${iteration}`;
    const outer = outerGates.round(iteration);
    add(`${prefix}-linearize`, {
      ...outer.gate(0),
      bindings: [
        edgeNodes,
        read('poses', poses),
        relativePoses,
        parameters,
        read('informationFactors', informationFactors, 'f32'),
        write('edgeBlocks', edgeBlocks, 'f32')
      ],
      invocationCount: edgeCount,
      declarations: POSE_GRAPH_LINEARIZE_WGSL,
      body: POSE_GRAPH_LINEARIZE_BODY,
      modules: [fp64arithmetic]
    });
    add(`${prefix}-assemble`, {
      ...outer.gate(1),
      bindings: [
        rowOffsets,
        incidences,
        read('edgeBlocks', edgeBlocks, 'f32'),
        write('system', system, 'f32'),
        write('vectors', vectors, 'f32'),
        write('nodeTerms', nodeTerms, 'f32'),
        controlRead
      ],
      invocationCount: nodeCount,
      declarations: POSE_GRAPH_ASSEMBLE_WGSL,
      body: POSE_GRAPH_ASSEMBLE_BODY
    });
    reduceNodesAndDecide(
      `${prefix}-begin`,
      outer,
      outerNodeReductionSlot,
      2,
      POSE_GRAPH_BEGIN_BODY,
      true
    );
    const linearStart = iteration * maximumLinearIterations;
    const firstLinear = linearGates.arm(linearStart);
    add(`${prefix}-start-linear`, {
      ...outer.gate(2),
      bindings: [controlRead, ...firstLinear.bindings],
      invocationCount: 1,
      declarations: POSE_GRAPH_CONTROL_WGSL + firstLinear.declarations,
      constants: firstLinear.constants,
      body: `if (control[controlOffset + OUTCOME] == WORKING &&
          control[controlOffset + LINEAR_OUTCOME] == WORKING) { ${firstLinear.body} }`
    });
    for (let linearIteration = 0; linearIteration < maximumLinearIterations; linearIteration++) {
      const linearPrefix = `${prefix}-linear-${linearIteration}`;
      const linear = linearGates.round(linearStart + linearIteration);
      add(`${linearPrefix}-product`, {
        ...linear.gate(0),
        bindings: [
          rowOffsets,
          incidences,
          edgeNodes,
          read('edgeBlocks', edgeBlocks, 'f32'),
          read('system', system, 'f32'),
          write('vectors', vectors, 'f32'),
          write('nodeTerms', nodeTerms, 'f32')
        ],
        invocationCount: nodeCount,
        declarations: POSE_GRAPH_PCG_LAYOUT_WGSL,
        body: POSE_GRAPH_PRODUCT_BODY
      });
      reduceNodesAndDecide(`${linearPrefix}-curvature`, linear, 2, 1, POSE_GRAPH_CURVATURE_BODY);
      add(`${linearPrefix}-update`, {
        ...linear.gate(0),
        bindings: [
          read('system', system, 'f32'),
          write('vectors', vectors, 'f32'),
          write('nodeTerms', nodeTerms, 'f32'),
          controlRead
        ],
        invocationCount: nodeCount,
        declarations: POSE_GRAPH_FACTOR_WGSL,
        body: POSE_GRAPH_LINEAR_UPDATE_BODY
      });
      reduceNodesAndDecide(`${linearPrefix}-advance`, linear, 2, 1, POSE_GRAPH_ADVANCE_BODY, true);
      if (linearIteration + 1 < maximumLinearIterations) {
        add(`${linearPrefix}-direction`, {
          ...linear.gate(0),
          bindings: [controlRead, write('vectors', vectors, 'f32')],
          invocationCount: nodeCount,
          declarations: POSE_GRAPH_PCG_WGSL,
          body: POSE_GRAPH_NEXT_DIRECTION_BODY
        });
        const next = linearGates.arm(linearStart + linearIteration + 1);
        add(`${linearPrefix}-gate`, {
          ...linear.gate(1),
          bindings: [controlRead, ...next.bindings],
          invocationCount: 1,
          declarations: POSE_GRAPH_CONTROL_WGSL + next.declarations,
          constants: next.constants,
          body: `if (control[controlOffset + LINEAR_OUTCOME] == WORKING) { ${next.body} }`
        });
      }
    }
    add(`${prefix}-proposal`, {
      ...outer.gate(1),
      bindings: [
        read('poses', poses),
        write('trialPoses', trialPoses),
        read('vectors', vectors, 'f32'),
        controlRead
      ],
      invocationCount: nodeCount,
      declarations: POSE_GRAPH_PROPOSAL_WGSL,
      body: proposalGuard + POSE_GRAPH_PROPOSAL_BODY
    });
    add(`${prefix}-trial-loss`, {
      ...outer.gate(0),
      bindings: [
        edgeNodes,
        read('trialPoses', trialPoses),
        relativePoses,
        parameters,
        read('informationFactors', informationFactors, 'f32'),
        read('edgeBlocks', edgeBlocks, 'f32'),
        write('edgeTerms', edgeTerms, 'f32'),
        controlRead
      ],
      invocationCount: edgeCount,
      declarations: POSE_GRAPH_TRIAL_LOSS_WGSL + POSE_GRAPH_CONTROL_WGSL,
      body:
        `for (var word = 0u; word < ${EDGE_TERM_WORDS}u; word++) {
        edgeTerms[edgeTermsOffset + index * ${EDGE_TERM_WORDS}u + word] = 0.0;
      }` +
        proposalGuard +
        POSE_GRAPH_TRIAL_LOSS_BODY,
      modules: [fp64arithmetic]
    });
    nodes.push(
      ...getGLMFieldReductionNodes(graph, {
        id: `${id}-${prefix}-loss-scale`,
        operation: OPERATION,
        rowCount: edgeCount,
        fieldCount: 1,
        partials: exponentPartials,
        leafBindings: [read('edgeTerms', edgeTerms, 'f32')],
        leafDeclarations: POSE_GRAPH_LOSS_SCALE_WGSL,
        leafExpression: 'lossChangeExponent(row)',
        reduction: 'max',
        neutralValue: '0.0',
        gate: {dispatch: outer.dispatch, firstSlot: outer.firstSlot + outerExponentSlot}
      })
    );
    nodes.push(
      ...getGLMFieldReductionNodes(graph, {
        id: `${id}-${prefix}-loss-fields`,
        operation: OPERATION,
        rowCount: edgeCount,
        fieldCount: POSE_GRAPH_TRIAL_FIELD_COUNT,
        partials: lossPartials,
        leafBindings: [
          read('edgeTerms', edgeTerms, 'f32'),
          read('lossScale', exponentPartials[exponentPartials.length - 1], 'f32')
        ],
        leafDeclarations: getPoseGraphLossDigitWGSL(getFixedPointHeadroomBits(2 * edgeCount + 1)),
        leafExpression: 'trialPoseGraphField(row, field)',
        reduction: 'sum',
        neutralValue: '0.0',
        gate: {dispatch: outer.dispatch, firstSlot: outer.firstSlot + outerLossSlot}
      })
    );
    add(`${prefix}-trial-decision`, {
      ...outer.gate(2),
      bindings: [read('terms', lossPartials[lossPartials.length - 1], 'f32'), controlWrite],
      invocationCount: 1,
      declarations: POSE_GRAPH_DECISION_WGSL + getPoseGraphLossSignWGSL(edgeCount),
      body: POSE_GRAPH_TRIAL_DECISION_BODY
    });
    add(`${prefix}-retain`, {
      ...outer.gate(1),
      bindings: [read('trialPoses', trialPoses), write('poses', poses), controlRead],
      invocationCount: nodeCount,
      declarations: POSE_GRAPH_CONTROL_WGSL,
      body: `if (index != 0u && control[controlOffset + ACCEPTED] != 0u) {
        for (var word = 0u; word < ${quaternionWords}u; word++) {
          poses[posesOffset + index * ${quaternionWords}u + word] =
            trialPoses[trialPosesOffset + index * ${quaternionWords}u + word];
        }
      }`
    });
    if (iteration + 1 < maximumIterations) {
      const next = outerGates.arm(iteration + 1);
      add(`${prefix}-outer-gate`, {
        ...outer.gate(2),
        bindings: [controlRead, ...next.bindings],
        invocationCount: 1,
        declarations: POSE_GRAPH_CONTROL_WGSL + next.declarations,
        constants: next.constants,
        body: `if (control[controlOffset + OUTCOME] == WORKING) { ${next.body} }`
      });
    }
  }

  const outputMatrices =
    maximumIterations > 0
      ? scratch('output-matrices', 'float32', poseWords * nodeCount)
      : undefined;
  const publicationFailure = outputMatrices && scratch('publish-conversion-failure', 'uint32', 1);
  if (outputMatrices && publicationFailure) {
    convert('retained-matrices', 'quaternionToMatrix', poses, poseMatrices, nodeConversionStatus);
    convert(
      'world-to-local-matrices',
      'invert',
      poseMatrices,
      outputMatrices,
      nodeConversionStatus
    );
    // The anchor is published from its input, outside this conversion path.
    const freeNodeStatus = graph.createDataView(nodeConversionStatus.buffer, {
      format: 'uint32',
      byteOffset: nodeConversionStatus.byteOffset + 4,
      length: nodeCount - 1
    });
    nodes.push(
      ...new GPUReduction({
        id: `${id}-internal-publish-conversion-failure`,
        input: freeNodeStatus,
        output: publicationFailure,
        operation: 'max'
      }).getCommandNodes(graph)
    );
  }
  const publicationStatus = publicationFailure
    ? [read('publicationFailure', publicationFailure)]
    : [];
  add('publish-poses', {
    bindings: [
      read('initialWorldToCamera', props.initialWorldToCamera),
      write('worldToCamera', output.worldToCamera),
      ...(outputMatrices
        ? [read('outputMatrices', outputMatrices), controlRead, ...publicationStatus]
        : [])
    ],
    invocationCount: poseWords * nodeCount,
    declarations: outputMatrices ? POSE_GRAPH_CONTROL_WGSL : '',
    body: outputMatrices
      ? `
      // Preserve the anchor and all no-acceptance results bit for bit.
      if (index >= ${poseWords}u && control[controlOffset + HAS_ACCEPTED] != 0u &&
          publicationFailure[publicationFailureOffset] == 0u) {
        worldToCamera[worldToCameraOffset + index] = outputMatrices[outputMatricesOffset + index];
      } else {
        worldToCamera[worldToCameraOffset + index] = initialWorldToCamera[initialWorldToCameraOffset + index];
      }`
      : 'worldToCamera[worldToCameraOffset + index] = initialWorldToCamera[initialWorldToCameraOffset + index];'
  });
  add('publish-status', {
    bindings: [
      controlRead,
      write('objective', output.objective, 'f32'),
      write('validity', output.status.validity),
      write('code', output.status.code),
      write('iterationCount', output.status.iterationCount),
      write('converged', output.status.converged),
      write('iterationLimitReached', output.status.iterationLimitReached),
      ...publicationStatus
    ],
    invocationCount: 1,
    declarations: POSE_GRAPH_CONTROL_WGSL + (publicationFailure ? GET_NAN_WGSL : ''),
    body: `let outcome = control[controlOffset + OUTCOME];
      let retained = select(outcome, MAX_ITERATIONS, outcome == WORKING);
      ${
        publicationFailure
          ? `
      let failed = control[controlOffset + HAS_ACCEPTED] != 0u &&
        publicationFailure[publicationFailureOffset] != 0u;
      let result = select(retained, DIVERGED, failed);
      objective[objectiveOffset] = select(controlFloat(OBJECTIVE), getNaN(), failed);
      `
          : `
      let result = retained;
      objective[objectiveOffset] = controlFloat(OBJECTIVE);
      `
      }
      code[codeOffset] = result;
      validity[validityOffset] = select(0u, 1u, result == CONVERGED || result == MAX_ITERATIONS);
      iterationCount[iterationCountOffset] = control[controlOffset + ITERATION_COUNT];
      converged[convergedOffset] = select(0u, 1u, result == CONVERGED);
      iterationLimitReached[iterationLimitReachedOffset] = select(0u, 1u, result == MAX_ITERATIONS);`
  });
  return nodes;
}
