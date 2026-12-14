// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {
  GPU_ADAM_STEP_PARAMETER_LENGTH,
  getGPUAdamStepParameterValues
} from '../../analysis-core/kernels/adam-step-parameters';
import {GPUAdamStep} from '../../analysis-core/kernels/gpu-adam-step';
import {createSegmentSumNode} from '../../analysis-core/kernels/sorted-segment-sums';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  getWGSLKernelBinding as bindView
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  ACCESSIBILITY_DISPATCH_SLOT,
  ACCESSIBILITY_INVERSE_OPERATION as OPERATION,
  createAccessibilityDispatch,
  gateAccessibilityAdamNodes,
  getAccessibilityDispatchPlan,
  preflightAccessibilityDispatch
} from './accessibility-inverse-dispatch';
import {getAccessibilityRankNodes} from './accessibility-inverse-rank';
import {
  ACCESSIBILITY_CONTRIBUTION_BODY_WGSL,
  ACCESSIBILITY_CONTRIBUTION_DECLARATIONS_WGSL,
  ACCESSIBILITY_INVERSE_ENVELOPE_WGSL,
  ACCESSIBILITY_INVERSE_EXTRA_SEGMENT_COUNT,
  ACCESSIBILITY_INVERSE_PARAMETER_WGSL,
  ACCESSIBILITY_INVERSE_STATE_LENGTH,
  ACCESSIBILITY_INVERSE_STATE_WGSL,
  ACCESSIBILITY_OBSERVATION_KIND_WGSL,
  getAccessibilityInverseForwardWGSL,
  getAccessibilityInverseSegmentWGSL,
  getAccessibilityObservationInitializationWGSL
} from './accessibility-inverse-wgsl';
import type {GPUAccessibilityInverse} from './gpu-accessibility-inverse';

const ADAM_DEFAULTS = getGPUAdamStepParameterValues();

export function getAccessibilityInverseNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  contributor: GPUAccessibilityInverse
): GPUCommandNode<Parameters>[] {
  const {id, maximumIterations, props} = contributor;
  const {positions, observedAccessibility, mask, initialFacilities, parameters, output} = props;
  const observationCount = positions.length;
  const facilityCount = initialFacilities.length;
  const coordinateCount = 2 * facilityCount;
  const segmentCount = coordinateCount + ACCESSIBILITY_INVERSE_EXTRA_SEGMENT_COUNT;
  const dispatchPlan = getAccessibilityDispatchPlan(
    observationCount,
    segmentCount,
    coordinateCount,
    maximumIterations
  );
  preflightAccessibilityDispatch(
    graph,
    id,
    dispatchPlan,
    coordinateCount,
    observationCount,
    segmentCount
  );

  const contributions = createTransientView(
    graph,
    `${id}-contributions`,
    'float32',
    segmentCount * observationCount
  );
  const segmentOffsets = createTransientView(
    graph,
    `${id}-segment-offsets`,
    'uint32',
    segmentCount + 1
  );
  const sums = createTransientView(graph, `${id}-sums`, 'float32', segmentCount);
  const state = createTransientView(
    graph,
    `${id}-state`,
    'uint32',
    ACCESSIBILITY_INVERSE_STATE_LENGTH
  );
  const weights = createTransientView(graph, `${id}-weights`, 'float32', coordinateCount);
  const gradients = createTransientView(graph, `${id}-gradients`, 'float32', coordinateCount);
  const loss = createTransientView(graph, `${id}-loss`, 'float32', 1);
  const firstMoment = createTransientView(graph, `${id}-first-moment`, 'float32', coordinateCount);
  const secondMoment = createTransientView(
    graph,
    `${id}-second-moment`,
    'float32',
    coordinateCount
  );
  const localPositions = createTransientView(
    graph,
    `${id}-local-positions`,
    'float32',
    coordinateCount * observationCount
  );
  const observationKinds = createTransientView(
    graph,
    `${id}-observation-kinds`,
    'uint32',
    observationCount
  );
  const adamParameters = createTransientView(
    graph,
    `${id}-adam-parameters`,
    'float32',
    GPU_ADAM_STEP_PARAMETER_LENGTH
  );
  const adamStatus = {
    iterationCount: createTransientView(graph, `${id}-adam-iterations`, 'uint32', 1),
    converged: createTransientView(graph, `${id}-adam-converged`, 'uint32', 1),
    iterationLimitReached: createTransientView(graph, `${id}-adam-limited`, 'uint32', 1),
    invalidCount: createTransientView(graph, `${id}-adam-invalid`, 'uint32', 1)
  };
  const dispatch = createAccessibilityDispatch(graph, id, dispatchPlan);
  const parameterBinding = bindView('parameters', parameters);
  const observationBinding = bindView('observations', observedAccessibility);
  const initialFacilityBinding = bindView('initialFacilities', initialFacilities);
  const segmentDeclarations = getAccessibilityInverseSegmentWGSL(coordinateCount);
  const forwardDeclarations =
    segmentDeclarations +
    ACCESSIBILITY_INVERSE_STATE_WGSL +
    getAccessibilityInverseForwardWGSL(facilityCount);
  const forwardBindings = [
    observationBinding,
    initialFacilityBinding,
    parameterBinding,
    bindView('observationKinds', observationKinds),
    bindView('localPositions', localPositions),
    bindView('weights', weights),
    bindView('state', state)
  ];
  const nodes: GPUCommandNode<Parameters>[] = [
    dispatch.initialize,
    createWGSLKernelNode(graph, {
      id: `${id}-initialize-state`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        parameterBinding,
        bindView('state', state, 'read_write'),
        bindView('adamParameters', adamParameters, 'read_write'),
        bindView('adamIterations', adamStatus.iterationCount, 'read_write'),
        bindView('adamConverged', adamStatus.converged, 'read_write'),
        bindView('adamLimited', adamStatus.iterationLimitReached, 'read_write'),
        bindView('adamInvalid', adamStatus.invalidCount, 'read_write')
      ],
      declarations:
        ACCESSIBILITY_INVERSE_STATE_WGSL +
        ACCESSIBILITY_INVERSE_ENVELOPE_WGSL +
        ACCESSIBILITY_INVERSE_PARAMETER_WGSL,
      body: `let rate = parameters[parametersOffset + LEARNING_RATE];
  let parametersValid =
    isAccessibilityValueInRange(parameters[parametersOffset + TEMPERATURE], MINIMUM_POSITIVE)
    && isAccessibilityValueInRange(parameters[parametersOffset + DISTANCE_SMOOTHING], MINIMUM_POSITIVE)
    && isAccessibilityValueInRange(rate, MINIMUM_POSITIVE)
    && isAccessibilityValueInRange(parameters[parametersOffset + LOSS_TOLERANCE], 0.0);
  state[stateOffset + PARAMETERS_VALID] = u32(parametersValid);
  state[stateOffset + VALIDITY] = 0u;
  state[stateOffset + CONVERGED] = 0u;
  state[stateOffset + INVALID_COUNT] = 0u;
  adamIterations[adamIterationsOffset] = 0u;
  adamConverged[adamConvergedOffset] = 0u;
  adamLimited[adamLimitedOffset] = 0u;
  adamInvalid[adamInvalidOffset] = 0u;
  adamParameters[adamParametersOffset] = rate;
  ${Array.from(
    ADAM_DEFAULTS.subarray(1),
    (value, index) =>
      `adamParameters[adamParametersOffset + ${index + 1}u] = ${getWGSLFloatLiteral(value)};`
  ).join('\n  ')}`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-initialize-observations`,
      operation: OPERATION,
      invocationCount: observationCount,
      bindings: [
        bindView('positions', positions),
        observationBinding,
        initialFacilityBinding,
        ...(mask ? [bindView('mask', mask)] : []),
        bindView('observationKinds', observationKinds, 'read_write'),
        bindView('localPositions', localPositions, 'read_write')
      ],
      declarations:
        segmentDeclarations +
        ACCESSIBILITY_OBSERVATION_KIND_WGSL +
        ACCESSIBILITY_INVERSE_ENVELOPE_WGSL,
      body: getAccessibilityObservationInitializationWGSL(mask !== undefined)
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-initialize-model`,
      operation: OPERATION,
      invocationCount: coordinateCount,
      bindings: [
        bindView('weights', weights, 'read_write'),
        bindView('firstMoment', firstMoment, 'read_write'),
        bindView('secondMoment', secondMoment, 'read_write')
      ],
      body: `weights[weightsOffset + index] = 0.0;
  firstMoment[firstMomentOffset + index] = 0.0;
  secondMoment[secondMomentOffset + index] = 0.0;`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-initialize-history`,
      operation: OPERATION,
      invocationCount: maximumIterations + 1,
      bindings: [bindView('lossHistory', output.lossHistory, 'read_write')],
      declarations: GET_NAN_WGSL,
      body: 'lossHistory[lossHistoryOffset + index] = getNaN();'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-initialize-segments`,
      operation: OPERATION,
      invocationCount: segmentCount + 1,
      bindings: [bindView('segmentOffsets', segmentOffsets, 'read_write')],
      body: `segmentOffsets[segmentOffsetsOffset + index] = index * ${observationCount}u;`
    })
  ];

  for (let iteration = 0; iteration <= maximumIterations; iteration++) {
    const roundId = `${id}-iteration-${iteration}`;
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${roundId}-observations`,
        operation: OPERATION,
        invocationCount: observationCount,
        ...dispatch.getGate(iteration, ACCESSIBILITY_DISPATCH_SLOT.observations),
        bindings: [...forwardBindings, bindView('contributions', contributions, 'read_write')],
        declarations: forwardDeclarations + ACCESSIBILITY_CONTRIBUTION_DECLARATIONS_WGSL,
        body: ACCESSIBILITY_CONTRIBUTION_BODY_WGSL
      }),
      createSegmentSumNode(graph, {
        id: `${roundId}-sum`,
        operation: OPERATION,
        segmentCount,
        input: contributions,
        segmentOffsets,
        output: sums,
        ...dispatch.getGate(iteration, ACCESSIBILITY_DISPATCH_SLOT.sum)
      }),
      createWGSLKernelNode(graph, {
        id: `${roundId}-gradient`,
        operation: OPERATION,
        invocationCount: coordinateCount,
        ...dispatch.getGate(iteration, ACCESSIBILITY_DISPATCH_SLOT.gradient),
        bindings: [bindView('sums', sums), bindView('gradients', gradients, 'read_write')],
        declarations: segmentDeclarations,
        body: `let validCount = sums[sumsOffset + VALID_COUNT_SEGMENT];
  gradients[gradientsOffset + index] = sums[sumsOffset + index] / max(validCount, 1.0);`
      }),
      createWGSLKernelNode(graph, {
        id: `${roundId}-evaluate-stop`,
        operation: OPERATION,
        invocationCount: 1,
        ...dispatch.getGate(iteration, ACCESSIBILITY_DISPATCH_SLOT.control),
        bindings: [
          bindView('sums', sums),
          parameterBinding,
          bindView('state', state, 'read_write'),
          bindView('loss', loss, 'read_write'),
          bindView('lossHistory', output.lossHistory, 'read_write'),
          bindView('adamIterations', adamStatus.iterationCount),
          dispatch.getNextBinding(iteration)
        ],
        declarations:
          segmentDeclarations +
          ACCESSIBILITY_INVERSE_STATE_WGSL +
          ACCESSIBILITY_INVERSE_PARAMETER_WGSL +
          IS_FINITE_VALUE_WGSL,
        body: `let validCount = sums[sumsOffset + VALID_COUNT_SEGMENT];
  let currentLoss = sums[sumsOffset + LOSS_SEGMENT] / max(validCount, 1.0);
  // Some GPUs flush subnormal squared loss to zero. Refuse the fit if any row has a
  // nonzero residual and mean loss is below the normal float32 range.
  let belowNormal = sums[sumsOffset + NONZERO_RESIDUAL_SEGMENT] > 0.0 && currentLoss < 0x1p-126;
  let valid = state[stateOffset + PARAMETERS_VALID] != 0u && validCount > 0.0
    && sums[sumsOffset + FAILURE_SEGMENT] == 0.0 && isFiniteValue(currentLoss) && !belowNormal;
  state[stateOffset + VALIDITY] = u32(valid);
  state[stateOffset + INVALID_COUNT] = u32(sums[sumsOffset + INVALID_COUNT_SEGMENT]);
  state[stateOffset + CONVERGED] = 0u;
  if (!valid) { return; }
  let iterationCount = adamIterations[adamIterationsOffset];
  loss[lossOffset] = currentLoss;
  lossHistory[lossHistoryOffset + iterationCount] = currentLoss;
  let convergedNow = sqrt(2.0 * currentLoss) <= parameters[parametersOffset + LOSS_TOLERANCE];
  state[stateOffset + CONVERGED] = u32(convergedNow);
  if (!convergedNow && iterationCount < ${maximumIterations}u) {
    let nextRoundWord = ((iterationCount + 1u) / 2u) * ${dispatch.roundWordCount}u;
    ${dispatch.armSuccessorWGSL}
  }`
      })
    );
    if (iteration < maximumIterations) {
      // The stop kernel arms Adam only after validating its finite loss and budget. Adam uses the
      // fixed valid defaults for beta, epsilon and skipZeroGradient, and its plateau test is off.
      // Give both shared nodes the stop kernel's gate so a skipped control cannot leave a stale
      // private Adam dispatch from an earlier submission.
      const adamNodes = new GPUAdamStep({
        id: `${roundId}-adam`,
        gradients,
        loss,
        parameters: adamParameters,
        maximumIterations,
        output: {
          weights,
          firstMoment,
          secondMoment,
          lossHistory: output.lossHistory,
          status: adamStatus
        }
      }).getCommandNodes(graph);
      nodes.push(...gateAccessibilityAdamNodes(adamNodes, dispatch, iteration));
    }
  }

  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish-facilities`,
      operation: OPERATION,
      invocationCount: coordinateCount,
      bindings: [
        bindView('state', state),
        initialFacilityBinding,
        bindView('weights', weights),
        bindView('gradients', gradients),
        bindView('facilitiesOut', output.facilities, 'read_write'),
        bindView('gradientsOut', output.gradients, 'read_write')
      ],
      declarations: ACCESSIBILITY_INVERSE_STATE_WGSL + GET_NAN_WGSL,
      body: `if (state[stateOffset + VALIDITY] == 0u) {
    facilitiesOut[facilitiesOutOffset + index] = getNaN();
    gradientsOut[gradientsOutOffset + index] = getNaN();
    return;
  }
  facilitiesOut[facilitiesOutOffset + index] = initialFacilities[initialFacilitiesOffset + index] + weights[weightsOffset + index];
  gradientsOut[gradientsOutOffset + index] = gradients[gradientsOffset + index];`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-result`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        bindView('state', state),
        bindView('loss', loss),
        bindView('adamIterations', adamStatus.iterationCount),
        bindView('residualOut', output.residual, 'read_write'),
        bindView('validityOut', output.validity, 'read_write'),
        bindView('iterationCountOut', output.status.iterationCount, 'read_write'),
        bindView('convergedOut', output.status.converged, 'read_write'),
        bindView('limitedOut', output.status.iterationLimitReached, 'read_write')
      ],
      declarations: ACCESSIBILITY_INVERSE_STATE_WGSL + GET_NAN_WGSL,
      body: `let valid = state[stateOffset + VALIDITY] != 0u;
  let convergedNow = valid && state[stateOffset + CONVERGED] != 0u;
  let iterationCount = adamIterations[adamIterationsOffset];
  var residual = getNaN();
  if (valid) { residual = sqrt(2.0 * loss[lossOffset]); }
  residualOut[residualOutOffset] = residual;
  validityOut[validityOutOffset] = u32(valid);
  iterationCountOut[iterationCountOutOffset] = iterationCount;
  convergedOut[convergedOutOffset] = u32(convergedNow);
  limitedOut[limitedOutOffset] = u32(valid && !convergedNow && iterationCount == ${maximumIterations}u);`
    }),
    ...getAccessibilityRankNodes(
      graph,
      id,
      observationCount,
      coordinateCount,
      forwardBindings,
      forwardDeclarations,
      state,
      output.status
    )
  );
  return nodes;
}
