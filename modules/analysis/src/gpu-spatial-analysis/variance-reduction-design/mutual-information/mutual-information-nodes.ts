// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  validateGPUStorageBindingByteLength,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {validateGraphChunkBindingRanges} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {GET_NAN_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  preflightWGSLKernelNode,
  type WGSLDispatchGate,
  type WGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {MINIMUM_NORMAL_FLOAT32} from '../variance-reduction-parameters';
import type {GPUKrigingMutualInformation} from './gpu-kriging-mutual-information';
import {
  CHOOSE_CANDIDATE_WGSL,
  CONDITIONAL_COVARIANCE_WGSL,
  CONDITION_COVARIANCE_WGSL,
  FACTOR_TARGETS_WGSL,
  FACTOR_WORKGROUP_WGSL,
  FIND_CHOICE_WGSL,
  INITIALIZE_COVARIANCE_WGSL,
  INITIALIZE_STATE_WGSL,
  PREPARE_OBSERVATION_WGSL,
  PRIOR_COVARIANCE_WGSL,
  SCORE_CANDIDATE_WGSL,
  SITE_POSITIONS_WGSL,
  TARGET_FACTOR_WGSL
} from './mutual-information-kernels';
import {
  MUTUAL_INFORMATION_ORDER_TOLERANCE,
  MUTUAL_INFORMATION_PIVOT_TOLERANCE
} from './mutual-information-parameters';

const OPERATION = 'GPUKrigingMutualInformation';
const WORKGROUP_SIZE = 64;
const SCALAR_WORKGROUP_SIZE = 2;
/** initial-scores binds the three position views, state, covariance, factor and two score views. */
const MAXIMUM_STORAGE_BINDINGS_PER_STAGE = 8;
/** WebGPU counts 16 bytes each for the factor's workgroup u32 and atomic<u32>. */
const FACTOR_WORKGROUP_STORAGE_BYTES = 2 * 16;
const CHOICE_SLOT = 0;
const UPDATE_SLOT = 1;
const FACTOR_SLOT = 2;
const SCORE_SLOT = 3;
const DISPATCH_WORDS = 3;

export function getKrigingMutualInformationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  contributor: GPUKrigingMutualInformation
): GPUCommandNode<Parameters>[] {
  const {id, props} = contributor;
  const {output, maximumIterations} = props;
  const observationCount = props.observationPositions.length;
  const targetCount = props.targetPositions.length;
  const candidateCount = props.candidatePositions.length;
  const candidateStart = targetCount + observationCount;
  const siteCount = candidateStart + candidateCount;
  const matrixLength = siteCount ** 2;
  const targetFlags = 7;
  const selectedFlags = targetFlags + targetCount;
  const roundShapes = [
    [1, SCALAR_WORKGROUP_SIZE],
    [matrixLength, WORKGROUP_SIZE],
    [WORKGROUP_SIZE, WORKGROUP_SIZE],
    [candidateCount, WORKGROUP_SIZE]
  ] as const;
  // Slot group zero is an immutable dispatch-layout template. Every later group
  // is reserved for one generation after initialization, even if that round stops.
  const gateGroupCount = 2 + Math.floor(maximumIterations / 2);
  const gateShapes = Array.from({length: gateGroupCount}, () => roundShapes).flat();
  const selections = selectedFlags + candidateCount;
  const selectionGains = selections + maximumIterations;
  const stateLength = selectionGains + maximumIterations;
  const publishInvocationCount = Math.max(1, maximumIterations);

  // Preflight capabilities before reserving any named resources in the caller's graph.
  const {limits} = graph.device;
  validateRequirement(
    id,
    limits.maxStorageBuffersPerShaderStage >= MAXIMUM_STORAGE_BINDINGS_PER_STAGE,
    `device maxStorageBuffersPerShaderStage must be at least ${MAXIMUM_STORAGE_BINDINGS_PER_STAGE} for initial scores`
  );
  validateRequirement(
    id,
    limits.maxComputeWorkgroupStorageSize >= FACTOR_WORKGROUP_STORAGE_BYTES,
    `device maxComputeWorkgroupStorageSize must be at least ${FACTOR_WORKGROUP_STORAGE_BYTES} bytes for the target factor`
  );
  for (const [invocationCount, workgroupSize] of [
    ...roundShapes,
    [publishInvocationCount, publishInvocationCount === 1 ? SCALAR_WORKGROUP_SIZE : WORKGROUP_SIZE]
  ] as const) {
    preflightWGSLKernelNode(graph, {
      id,
      operation: id,
      invocationCount,
      workgroupSize,
      // Scratch sizes and the maximum binding count are checked separately.
      bindings: []
    });
  }
  for (const [name, length] of [
    ['latent covariance', matrixLength],
    ['target covariance factor', targetCount ** 2],
    ['selection state', stateLength],
    ['candidate scores', candidateCount],
    ['round indirect dispatch', DISPATCH_WORDS * gateShapes.length],
    ['preparation indirect dispatch', DISPATCH_WORDS]
  ] as const) {
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      name,
      length * 4,
      'Reduce the input row counts'
    );
  }

  const initialScores = getWrittenPrefix(graph, output.mutualInformation, candidateCount);
  const pickedRows = maximumIterations
    ? getWrittenPrefix(graph, output.selectedCandidateRows, maximumIterations)
    : undefined;
  const pickedGains = maximumIterations
    ? getWrittenPrefix(graph, output.selectedMutualInformation, maximumIterations)
    : undefined;
  validateGraphChunkBindingRanges(graph, id, {
    observationPositions: observationCount ? props.observationPositions : undefined,
    candidatePositions: props.candidatePositions,
    targetPositions: props.targetPositions,
    parameters: props.parameters,
    'output.mutualInformation': initialScores,
    'output.selectedCandidateRows': pickedRows,
    'output.selectedMutualInformation': pickedGains,
    'output.validity': output.validity,
    'output.status.iterationCount': output.status.iterationCount,
    'output.status.converged': output.status.converged,
    'output.status.iterationLimitReached': output.status.iterationLimitReached
  });

  const state = createTransientView(graph, `${id}-state`, 'uint32', stateLength);
  const covariances = createTransientView(graph, `${id}-covariances`, 'float32', matrixLength);
  const targetFactor = createTransientView(
    graph,
    `${id}-target-factor`,
    'float32',
    targetCount ** 2
  );
  const scores = createTransientView(graph, `${id}-scores`, 'float32', candidateCount);
  const observationPositions = observationCount
    ? props.observationPositions
    : createTransientView(graph, `${id}-empty-observations`, 'float32x2', 1);
  const preparationGate = createWGSLDispatchGate(graph, {
    id: `${id}-preparation-dispatch`,
    operation: OPERATION,
    shapes: [[matrixLength, WORKGROUP_SIZE]]
  });
  const selectionGates = [0, 1].map(parity =>
    createWGSLDispatchGate(graph, {
      id: `${id}-selection-dispatch-${parity}`,
      operation: OPERATION,
      shapes: gateShapes
    })
  );
  function roundSlot(round: number, phase: number): number {
    return roundShapes.length * (1 + Math.floor(round / 2)) + phase;
  }
  function roundDispatch(round: number, phase: number) {
    return selectionGates[round % 2].getGate(roundSlot(round, phase));
  }
  const constants = /* wgsl */ `
const TARGET_COUNT: u32 = ${targetCount}u;
const CANDIDATE_START: u32 = ${candidateStart}u;
const CANDIDATE_COUNT: u32 = ${candidateCount}u;
const SITE_COUNT: u32 = ${siteCount}u;
const VALIDITY: u32 = 0u;
const ITERATION_COUNT: u32 = 1u;
const NOISE: u32 = 2u;
const LATENT_VARIANCE: u32 = 3u;
const CONDITIONED_SITE: u32 = 4u;
const PIVOT: u32 = 5u;
const ACTIVE_TARGET_COUNT: u32 = 6u;
const TARGET_FLAGS: u32 = ${targetFlags}u;
const FACTOR_WORKGROUP_SIZE: u32 = ${WORKGROUP_SIZE}u;
const SELECTED_FLAGS: u32 = ${selectedFlags}u;
const SELECTIONS: u32 = ${selections}u;
const SELECTION_GAINS: u32 = ${selectionGains}u;
const MISSING_ROW: u32 = 0xffffffffu;
const PIVOT_TOLERANCE: f32 = ${getWGSLFloatLiteral(MUTUAL_INFORMATION_PIVOT_TOLERANCE)};
const ORDER_TOLERANCE: f32 = ${getWGSLFloatLiteral(MUTUAL_INFORMATION_ORDER_TOLERANCE)};
`;
  // The shared covariance code already declares MINIMUM_NORMAL. Pivots use it in
  // separate modules, so include their threshold only with the pivot declarations.
  const pivotDeclarations =
    `const MINIMUM_NORMAL: f32 = ${getWGSLFloatLiteral(MINIMUM_NORMAL_FLOAT32)};\n` +
    CONDITIONAL_COVARIANCE_WGSL;
  const disarmPreparation = `fn disarmPreparation() { ${preparationGate.disarmWGSL} }\n`;
  const positionBindings = [
    bind('observations', observationPositions, 'f32'),
    bind('candidates', props.candidatePositions, 'f32'),
    bind('targets', props.targetPositions, 'f32')
  ];
  const parameters = bind('params', props.parameters, 'f32');
  const readState = bind('state', state, 'u32');
  const writeState = bind('state', state, 'u32', 'read_write');
  const readCovariances = bind('covariances', covariances, 'f32');
  const writeCovariances = bind('covariances', covariances, 'f32', 'read_write');
  const readScores = bind('scores', scores, 'f32');
  const writeScores = bind('scores', scores, 'f32', 'read_write');
  const readTargetFactor = bind('targetFactor', targetFactor, 'f32');
  const writeTargetFactor = bind('targetFactor', targetFactor, 'f32', 'read_write');
  type DispatchCondition = ReturnType<WGSLDispatchGate<Parameters>['getGate']>;
  const makeNode = (
    suffix: string,
    bindings: WGSLKernelBinding[],
    declarations: string,
    body: string,
    invocationCount = 1,
    options?: {
      dispatch?: DispatchCondition;
      workgroupSize?: number;
      guardIndex?: boolean;
      overrides?: Record<string, number>;
    }
  ) =>
    createWGSLKernelNode(graph, {
      id: `${id}-${suffix}`,
      operation: OPERATION,
      invocationCount,
      workgroupSize:
        options?.workgroupSize ?? (invocationCount === 1 ? SCALAR_WORKGROUP_SIZE : WORKGROUP_SIZE),
      guardIndex: options?.guardIndex,
      bindings,
      declarations: constants + declarations,
      body,
      constants: options?.overrides,
      ...options?.dispatch
    });

  const scoreBindings = [
    ...positionBindings,
    readState,
    readCovariances,
    readTargetFactor,
    writeScores
  ];
  const scoreDeclarations =
    SITE_POSITIONS_WGSL +
    pivotDeclarations +
    TARGET_FACTOR_WGSL +
    GET_NAN_WGSL +
    SCORE_CANDIDATE_WGSL;
  const scoreBody = /* wgsl */ `
let gain = candidateGain(index);
scores[scoresOffset + index] = gain;`;
  const nodes: GPUCommandNode<Parameters>[] = [
    // contract-allow: single-invocation -- validates positions and deduplicates GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_TARGET_COUNT = 256 targets against GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_DENSE_MATRIX_SIZE = 32 observations.
    makeNode(
      'initialize',
      [...positionBindings, parameters, writeState, preparationGate.binding],
      SITE_POSITIONS_WGSL + PRIOR_COVARIANCE_WGSL,
      preparationGate.disarmWGSL + INITIALIZE_STATE_WGSL + preparationGate.armWGSL
    ),
    makeNode(
      'initialize-covariance',
      [...positionBindings, parameters, writeCovariances],
      SITE_POSITIONS_WGSL + PRIOR_COVARIANCE_WGSL,
      INITIALIZE_COVARIANCE_WGSL,
      matrixLength,
      {dispatch: preparationGate.getGate(0)}
    )
  ];

  function makeUpdateNode(
    suffix: string,
    isObservation: boolean,
    dispatch: DispatchCondition
  ): GPUCommandNode<Parameters> {
    return makeNode(
      suffix,
      [...positionBindings, readState, writeCovariances],
      SITE_POSITIONS_WGSL + pivotDeclarations + `const IS_OBSERVATION: bool = ${isObservation};\n`,
      CONDITION_COVARIANCE_WGSL,
      matrixLength,
      {dispatch}
    );
  }

  function makeFactorNode(
    suffix: string,
    dispatch?: DispatchCondition
  ): GPUCommandNode<Parameters> {
    return makeNode(
      suffix,
      [writeState, readCovariances, writeTargetFactor],
      pivotDeclarations + TARGET_FACTOR_WGSL + FACTOR_WORKGROUP_WGSL,
      FACTOR_TARGETS_WGSL,
      WORKGROUP_SIZE,
      {dispatch, guardIndex: false}
    );
  }

  for (let site = targetCount; site < candidateStart; site++) {
    nodes.push(
      // contract-allow: single-invocation -- checks one pivot against known coordinates among GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_DENSE_MATRIX_SIZE = 32 observations.
      makeNode(
        `prepare-observation-${site}`,
        [...positionBindings, writeState, readCovariances, preparationGate.binding],
        SITE_POSITIONS_WGSL +
          pivotDeclarations +
          disarmPreparation +
          'override CONDITIONING_ROW: u32;\n',
        PREPARE_OBSERVATION_WGSL,
        1,
        {overrides: {CONDITIONING_ROW: site}}
      ),
      makeUpdateNode(`condition-${site}`, true, preparationGate.getGate(0))
    );
  }
  nodes.push(
    makeFactorNode('initial-target-factor'),
    makeNode(
      'initial-scores',
      [...scoreBindings, bind('initialScores', initialScores, 'f32', 'read_write')],
      scoreDeclarations,
      scoreBody + ' initialScores[initialScoresOffset + index] = gain;',
      candidateCount
    )
  );

  for (const [parity, gate] of selectionGates.entries()) {
    nodes.push(
      // contract-allow: single-invocation -- resets dispatch words for GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_ITERATIONS = 32 picks at most.
      makeNode(
        `initialize-selection-dispatch-${parity}`,
        [gate.binding],
        '',
        gate.armWGSL +
          /* wgsl */ `
for (var slot = ${roundShapes.length}u; slot < ${gateShapes.length}u; slot++) {
  dispatch[dispatchOffset + slot * ${DISPATCH_WORDS}u] = 0u;
}
${
  parity === 0 && maximumIterations > 0
    ? `dispatch[dispatchOffset + ${roundSlot(0, CHOICE_SLOT) * DISPATCH_WORDS}u] = dispatch[dispatchOffset];`
    : ''
}
`
      )
    );
  }

  for (let iteration = 0; iteration < maximumIterations; iteration++) {
    const nextRound = iteration + 1;
    const writeGate = selectionGates[nextRound % 2];
    nodes.push(
      // contract-allow: single-invocation -- scans GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_CANDIDATE_COUNT = 128 scores and can reveal one of GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_TARGET_COUNT = 256 targets.
      makeNode(
        `choose-${iteration}`,
        [...positionBindings, writeState, readCovariances, readScores, writeGate.binding],
        SITE_POSITIONS_WGSL +
          pivotDeclarations +
          FIND_CHOICE_WGSL +
          'override NEXT_DISPATCH_WORD: u32;\n',
        CHOOSE_CANDIDATE_WGSL +
          /* wgsl */ `
for (var phase = 0u; phase < ${roundShapes.length}u; phase++) {
  let word = phase * ${DISPATCH_WORDS}u;
  dispatch[dispatchOffset + NEXT_DISPATCH_WORD + word] = dispatch[dispatchOffset + word];
}
`,
        1,
        {
          dispatch: roundDispatch(iteration, CHOICE_SLOT),
          overrides: {NEXT_DISPATCH_WORD: roundSlot(nextRound, CHOICE_SLOT) * DISPATCH_WORDS}
        }
      ),
      makeUpdateNode(`update-${iteration}`, false, roundDispatch(nextRound, UPDATE_SLOT)),
      makeFactorNode(`factor-${iteration}`, roundDispatch(nextRound, FACTOR_SLOT)),
      makeNode(`score-${iteration}`, scoreBindings, scoreDeclarations, scoreBody, candidateCount, {
        dispatch: roundDispatch(nextRound, SCORE_SLOT),
        workgroupSize: WORKGROUP_SIZE
      })
    );
  }

  // Write just the budgeted prefix. For budget zero, only scalar destinations are bound.
  const pickBindings =
    pickedRows && pickedGains
      ? [
          bind('pickedRows', pickedRows, 'u32', 'read_write'),
          bind('pickedGains', pickedGains, 'f32', 'read_write')
        ]
      : [];
  const publishPicks = pickedRows
    ? /* wgsl */ `
var pickedRow = MISSING_ROW;
var pickedGain = getNaN();
if (index < iterations) {
  pickedRow = state[stateOffset + SELECTIONS + index];
  pickedGain = bitcast<f32>(state[stateOffset + SELECTION_GAINS + index]);
}
pickedRows[pickedRowsOffset + index] = pickedRow;
pickedGains[pickedGainsOffset + index] = pickedGain;`
    : '';
  nodes.push(
    // contract-allow: single-invocation -- publication checks GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_CANDIDATE_COUNT = 128 remaining gains at most.
    makeNode(
      'publish',
      [
        readState,
        readScores,
        ...pickBindings,
        bind('validity', output.validity, 'u32', 'read_write'),
        bind('iterationCount', output.status.iterationCount, 'u32', 'read_write'),
        bind('converged', output.status.converged, 'u32', 'read_write'),
        bind('iterationLimitReached', output.status.iterationLimitReached, 'u32', 'read_write')
      ],
      GET_NAN_WGSL + FIND_CHOICE_WGSL,
      /* wgsl */ `
let iterations = state[stateOffset + ITERATION_COUNT];
${publishPicks}
if (index == 0u) {
  let remaining = findChoice();
  validity[validityOffset] = u32(remaining.valid);
  iterationCount[iterationCountOffset] = iterations;
  converged[convergedOffset] = u32(remaining.valid && remaining.row == MISSING_ROW);
  iterationLimitReached[iterationLimitReachedOffset] =
    u32(remaining.valid && remaining.row != MISSING_ROW);
}`,
      publishInvocationCount
    )
  );
  return nodes;
}

function getWrittenPrefix<Parameters, Format extends 'float32' | 'uint32'>(
  graph: GPUCommandGraph<Parameters>,
  view: GraphDataView<Format>,
  length: number
): GraphDataView<Format> {
  return view.length === length
    ? view
    : graph.createDataView(view.buffer, {format: view.format, byteOffset: view.byteOffset, length});
}

function bind(
  name: string,
  view: GraphDataView,
  type: WGSLKernelBinding['type'],
  access: WGSLKernelBinding['access'] = 'read'
): WGSLKernelBinding {
  return {name, view, type, access};
}
