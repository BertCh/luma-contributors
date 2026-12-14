// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {
  validateGPUStorageBindingByteLength,
  validateMaximumCount
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  createSegmentSumNode,
  getSegmentSumDispatchShape,
  SEGMENT_WORKGROUP_SIZE
} from '../../../analysis-core/kernels/sorted-segment-sums';
import {GET_NAN_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {
  createFillNode,
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getAutomaticWGSLKernelWorkgroupSize,
  getWGSLKernelBinding as bindView
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  FIELD_EXTENT_WGSL,
  FINITE_PAIR_WGSL,
  getDifferentiableFieldSamplingWGSL
} from './field-sampling-wgsl';
import {
  FLOW_INVERSE_ENVELOPE_WGSL,
  FLOW_INVERSE_LAG_DERIVATIVE_WGSL,
  FLOW_INVERSE_PARAMETERS_WGSL,
  FLOW_INVERSE_PREDICTION_WGSL,
  FLOW_INVERSE_PREDICTION_WORD_COUNT,
  FLOW_INVERSE_RESIDUAL_WGSL,
  FLOW_INVERSE_SEGMENT_COUNT,
  FLOW_INVERSE_SEGMENTS_WGSL,
  FLOW_INVERSE_STATE_WGSL,
  FLOW_INVERSE_STATE_WORD_COUNT,
  FLOW_INVERSE_VALIDATE_PARAMETERS_WGSL,
  getFlowInverseContributionWGSL,
  getFlowInverseControlWGSL
} from './flow-parameter-inverse-wgsl';
import type {GPUFlowParameterInverse} from './gpu-flow-parameter-inverse';

export const FLOW_PARAMETER_INVERSE_OPERATION = 'GPUFlowParameterInverse';
const OPERATION = FLOW_PARAMETER_INVERSE_OPERATION;
const DISPATCH_TRIPLE_WORD_COUNT = 3;
const TRIAL_DISPATCH_SLOT = {rows: 0, reduction: 1, control: 2} as const;

export function getFlowParameterInverseNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  contributor: GPUFlowParameterInverse
): GPUCommandNode<Parameters>[] {
  const {id, maximumIterations, props} = contributor;
  const {
    positions,
    directions,
    observedVelocities,
    mask,
    fieldValidity,
    velocities,
    parameters,
    output
  } = props;
  const observationCount = positions.length;
  const shapes = [
    [observationCount, getAutomaticWGSLKernelWorkgroupSize(observationCount)],
    getSegmentSumDispatchShape(FLOW_INVERSE_SEGMENT_COUNT),
    [1, getAutomaticWGSLKernelWorkgroupSize(1)]
  ] as const;
  const groupCounts = shapes.map(([invocations, groupSize]) => Math.ceil(invocations / groupSize));
  const trialWordCount = shapes.length * DISPATCH_TRIPLE_WORD_COUNT;
  const trialsPerGate = Math.floor(maximumIterations / 2) + 1;
  const {device} = graph;
  for (const [name, wordCount] of [
    ['prediction scratch', FLOW_INVERSE_PREDICTION_WORD_COUNT * observationCount],
    ['accepted velocity scratch', 2 * observationCount],
    ['contribution scratch', FLOW_INVERSE_SEGMENT_COUNT * observationCount],
    ['trial dispatch gate', trialsPerGate * trialWordCount],
    ['reduction offsets', FLOW_INVERSE_SEGMENT_COUNT + 1],
    ['reduction sums', FLOW_INVERSE_SEGMENT_COUNT],
    ['fit state', FLOW_INVERSE_STATE_WORD_COUNT]
  ] as const) {
    const byteLength = wordCount * Float32Array.BYTES_PER_ELEMENT;
    validateGPUStorageBindingByteLength(
      device,
      id,
      name,
      byteLength,
      'reduce positions.length or maximumIterations'
    );
    validateMaximumCount(id, `${name} byteLength`, byteLength, device.limits.maxBufferSize);
  }
  const maximumWorkgroupSize = Math.max(...shapes.map(([, groupSize]) => groupSize));
  validateMaximumCount(
    id,
    'workgroup size X',
    maximumWorkgroupSize,
    device.limits.maxComputeWorkgroupSizeX
  );
  validateMaximumCount(
    id,
    'workgroup invocations',
    maximumWorkgroupSize,
    device.limits.maxComputeInvocationsPerWorkgroup
  );
  validateMaximumCount(
    id,
    'reduction workgroup storage bytes',
    SEGMENT_WORKGROUP_SIZE * Float32Array.BYTES_PER_ELEMENT,
    device.limits.maxComputeWorkgroupStorageSize
  );
  // The generated controller writes one-dimensional triples. Check that they fit exactly
  // the same shapes the shared gate and kernel builders select.
  validateMaximumCount(
    id,
    'indirect workgroups per dimension',
    Math.max(...groupCounts),
    device.limits.maxComputeWorkgroupsPerDimension
  );
  validateMaximumCount(
    id,
    'storage bindings per kernel',
    fieldValidity ? 8 : 7,
    device.limits.maxStorageBuffersPerShaderStage
  );

  const state = createTransientView(graph, `${id}-state`, 'float32', FLOW_INVERSE_STATE_WORD_COUNT);
  const predictions = createTransientView(
    graph,
    `${id}-predictions`,
    'float32',
    FLOW_INVERSE_PREDICTION_WORD_COUNT * observationCount
  );
  const acceptedVelocities = createTransientView(
    graph,
    `${id}-accepted-velocities`,
    'float32x2',
    observationCount
  );
  const contributions = createTransientView(
    graph,
    `${id}-contributions`,
    'float32',
    FLOW_INVERSE_SEGMENT_COUNT * observationCount
  );
  const segmentOffsets = createTransientView(
    graph,
    `${id}-segment-offsets`,
    'uint32',
    FLOW_INVERSE_SEGMENT_COUNT + 1
  );
  const sums = createTransientView(graph, `${id}-sums`, 'float32', FLOW_INVERSE_SEGMENT_COUNT);
  // Each round reads its own triple and arms only its successor in the other buffer. Both
  // buffers reset on replay. Unreached rounds never acquire nonzero dispatch arguments.
  const gateShapes = Array.from({length: trialsPerGate}, () => shapes).flat();
  const gates = [
    createWGSLDispatchGate(graph, {
      id: `${id}-even-dispatch`,
      operation: OPERATION,
      shapes: gateShapes
    }),
    createWGSLDispatchGate(graph, {
      id: `${id}-odd-dispatch`,
      operation: OPERATION,
      shapes: gateShapes
    })
  ];
  const armDispatch = groupCounts
    .map((groups, slot) => {
      const word = DISPATCH_TRIPLE_WORD_COUNT * slot;
      return `nextDispatch[nextWord + ${word}u] = ${groups}u;
  nextDispatch[nextWord + ${word + 1}u] = 1u;
  nextDispatch[nextWord + ${word + 2}u] = 1u;`;
    })
    .join('\n  ');
  const parameterBinding = bindView('parameters', parameters);
  const nodes: GPUCommandNode<Parameters>[] = [
    ...gates.map((gate, gateIndex) =>
      createFillNode(graph, {
        id: `${id}-reset-gate-${gateIndex}`,
        operation: OPERATION,
        view: gate.view,
        type: 'u32',
        value: '0u'
      })
    ),
    createWGSLKernelNode(graph, {
      id: `${id}-reset-history`,
      operation: OPERATION,
      invocationCount: maximumIterations + 1,
      bindings: [bindView('lossHistory', output.lossHistory, 'read_write')],
      declarations: GET_NAN_WGSL,
      body: 'lossHistory[lossHistoryOffset + index] = getNaN();'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-initialize-offsets`,
      operation: OPERATION,
      invocationCount: FLOW_INVERSE_SEGMENT_COUNT + 1,
      bindings: [bindView('segmentOffsets', segmentOffsets, 'read_write')],
      body: `segmentOffsets[segmentOffsetsOffset + index] = index * ${observationCount}u;`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-initialize-state`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        parameterBinding,
        bindView('state', state, 'read_write'),
        bindView('nextDispatch', gates[0].view, 'read_write')
      ],
      declarations:
        FIELD_EXTENT_WGSL +
        FLOW_INVERSE_STATE_WGSL +
        FLOW_INVERSE_PARAMETERS_WGSL +
        FLOW_INVERSE_VALIDATE_PARAMETERS_WGSL,
      body: /* wgsl */ `
  ${Array.from(
    {length: FLOW_INVERSE_STATE_WORD_COUNT},
    (_, word) => `state[stateOffset + ${word}u] = 0.0;`
  ).join('\n  ')}
  if (areFitParametersValid()) {
    state[stateOffset + TRIAL_PARAMETER] = parameters[parametersOffset + INITIAL_PARAMETER];
    let nextWord = nextDispatchOffset;
    ${armDispatch}
  }`
    })
  ];

  const samplingDeclarations =
    getDifferentiableFieldSamplingWGSL(
      props.fieldWidth,
      props.fieldHeight,
      Boolean(fieldValidity)
    ) +
    FLOW_INVERSE_ENVELOPE_WGSL +
    FLOW_INVERSE_STATE_WGSL +
    FLOW_INVERSE_PARAMETERS_WGSL +
    FLOW_INVERSE_LAG_DERIVATIVE_WGSL;
  const contributionDeclarations =
    FINITE_PAIR_WGSL +
    FLOW_INVERSE_ENVELOPE_WGSL +
    FLOW_INVERSE_STATE_WGSL +
    FLOW_INVERSE_SEGMENTS_WGSL +
    FLOW_INVERSE_RESIDUAL_WGSL;
  const controlBody = getFlowInverseControlWGSL(maximumIterations, trialWordCount, armDispatch);
  const contributionBody = getFlowInverseContributionWGSL(observationCount, Boolean(mask));
  for (let iteration = 0; iteration <= maximumIterations; iteration++) {
    const iterationId = `${id}-iteration-${iteration}`;
    const parity = iteration % 2;
    const gate = gates[parity];
    const successor = gates[1 - parity];
    const firstSlot = Math.floor(iteration / 2) * shapes.length;
    const rowGate = gate.getGate(firstSlot + TRIAL_DISPATCH_SLOT.rows);
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${iterationId}-predict`,
        operation: OPERATION,
        invocationCount: observationCount,
        ...rowGate,
        bindings: [
          bindView('positions', positions),
          bindView('directions', directions),
          bindView('velocities', velocities),
          ...(fieldValidity ? [bindView('fieldValidity', fieldValidity)] : []),
          parameterBinding,
          bindView('state', state),
          bindView('predictions', predictions, 'read_write'),
          bindView('acceptedVelocities', acceptedVelocities, 'read_write')
        ],
        declarations: samplingDeclarations,
        body: FLOW_INVERSE_PREDICTION_WGSL
      }),
      createWGSLKernelNode(graph, {
        id: `${iterationId}-contribute`,
        operation: OPERATION,
        invocationCount: observationCount,
        ...rowGate,
        bindings: [
          bindView('predictions', predictions),
          bindView('observedVelocities', observedVelocities),
          ...(mask ? [bindView('mask', mask)] : []),
          bindView('acceptedVelocities', acceptedVelocities),
          bindView('state', state),
          bindView('contributions', contributions, 'read_write')
        ],
        declarations: contributionDeclarations,
        body: contributionBody
      }),
      createSegmentSumNode(graph, {
        id: `${iterationId}-sum`,
        operation: OPERATION,
        segmentCount: FLOW_INVERSE_SEGMENT_COUNT,
        input: contributions,
        segmentOffsets,
        output: sums,
        ...gate.getGate(firstSlot + TRIAL_DISPATCH_SLOT.reduction)
      }),
      createWGSLKernelNode(graph, {
        id: `${iterationId}-accept-and-arm`,
        operation: OPERATION,
        invocationCount: 1,
        ...gate.getGate(firstSlot + TRIAL_DISPATCH_SLOT.control),
        bindings: [
          parameterBinding,
          bindView('sums', sums),
          bindView('state', state, 'read_write'),
          bindView('lossHistory', output.lossHistory, 'read_write'),
          bindView('nextDispatch', successor.view, 'read_write')
        ],
        declarations:
          FLOW_INVERSE_STATE_WGSL + FLOW_INVERSE_PARAMETERS_WGSL + FLOW_INVERSE_SEGMENTS_WGSL,
        body: controlBody
      })
    );
  }

  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish-fit`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        bindView('state', state),
        bindView('fittedParameter', output.fittedParameter, 'read_write'),
        bindView('gradient', output.gradient, 'read_write'),
        bindView('residual', output.residual, 'read_write'),
        bindView('sensitivity', output.sensitivity, 'read_write'),
        bindView('validity', output.validity, 'read_write')
      ],
      declarations: FLOW_INVERSE_STATE_WGSL + GET_NAN_WGSL,
      body: /* wgsl */ `
  let valid = state[stateOffset + FIT_VALIDITY] != 0.0;
  fittedParameter[fittedParameterOffset] = select(getNaN(), state[stateOffset + ACCEPTED_PARAMETER], valid);
  gradient[gradientOffset] = select(getNaN(), state[stateOffset + ACCEPTED_GRADIENT], valid);
  residual[residualOffset] = select(getNaN(), sqrt(2.0 * state[stateOffset + ACCEPTED_LOSS]), valid);
  sensitivity[sensitivityOffset] = select(getNaN(), state[stateOffset + ACCEPTED_SENSITIVITY], valid);
  validity[validityOffset] = u32(state[stateOffset + FIT_VALIDITY]);`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-status`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        parameterBinding,
        bindView('state', state),
        bindView('iterationCount', output.status.iterationCount, 'read_write'),
        bindView('converged', output.status.converged, 'read_write'),
        bindView('iterationLimitReached', output.status.iterationLimitReached, 'read_write'),
        bindView('invalidCount', output.status.invalidCount, 'read_write'),
        bindView('unresolvedCount', output.status.unresolvedCount, 'read_write')
      ],
      declarations: FLOW_INVERSE_STATE_WGSL + FLOW_INVERSE_PARAMETERS_WGSL,
      body: /* wgsl */ `
  let iterations = u32(state[stateOffset + ITERATION_COUNT]);
  let fitConverged = u32(state[stateOffset + CONVERGED]);
  let valid = state[stateOffset + FIT_VALIDITY] != 0.0;
  let observable = valid &&
    state[stateOffset + ACCEPTED_SENSITIVITY] >= parameters[parametersOffset + MINIMUM_SENSITIVITY];
  iterationCount[iterationCountOffset] = iterations;
  converged[convergedOffset] = fitConverged;
  iterationLimitReached[iterationLimitReachedOffset] =
    select(0u, 1u, valid && fitConverged == 0u && iterations == ${maximumIterations}u);
  invalidCount[invalidCountOffset] = u32(state[stateOffset + INVALID_COUNT]);
  unresolvedCount[unresolvedCountOffset] = select(1u, 0u, observable);`
    })
  );
  return nodes;
}
