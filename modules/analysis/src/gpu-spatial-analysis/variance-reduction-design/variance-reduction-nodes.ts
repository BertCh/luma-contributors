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
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {validateGPUStorageBindingByteLength} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import type {GPUKrigingVarianceReduction} from './gpu-kriging-variance-reduction';
import {RELATIVE_CONDITIONAL_VARIANCE_TOLERANCE} from './variance-reduction-parameters';
import {
  CHOOSE_DESIGN_WGSL,
  CONDITION_DESIGN_WGSL,
  DESIGN_COVARIANCE_WGSL,
  DESIGN_MEASUREMENT_WGSL,
  DESIGN_OBSERVATION_WGSL,
  DESIGN_POSITION_WGSL,
  getDesignFactorKernel,
  PROJECT_OBSERVATIONS_WGSL,
  SCHUR_ROUNDING_WGSL,
  SCORE_DESIGN_WGSL,
  UPDATE_DESIGN_WGSL
} from './variance-reduction-kernels';

const OPERATION = 'GPUKrigingVarianceReduction';
const DESIGN_WORKGROUP_SIZE = 64;

export function getKrigingVarianceReductionNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  contributor: GPUKrigingVarianceReduction
): GPUCommandNode<Parameters>[] {
  const {id, props} = contributor;
  const {output, maximumIterations} = props;
  const observationCount = props.observationPositions.length;
  const candidateCount = props.candidatePositions.length;
  const designPositionCount = candidateCount + props.targetPositions.length;
  const observationStride = Math.max(1, observationCount);
  const projectedCandidates = designPositionCount * observationStride;
  const knownPositions = projectedCandidates + candidateCount * observationStride;
  const projectionLength = knownPositions + designPositionCount;
  const factorLength = observationStride ** 2 + observationStride;
  const residualLength = designPositionCount * candidateCount;
  const selectedFlags = 4;
  const selections = selectedFlags + candidateCount;
  const selectionGains = selections + maximumIterations;
  const stateLength = selectionGains + maximumIterations;
  for (const [name, count] of [
    ['observation factor', factorLength],
    ['observation projections', projectionLength],
    ['conditional covariance and error bounds', 2 * residualLength],
    ['candidate scores and bounds', 3 * candidateCount],
    ['selection state', stateLength],
    ['indirect dispatch', 9]
  ] as const) {
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      name,
      count * 4,
      'Reduce the input row counts'
    );
  }
  // Prefixes are views of existing handles. Check their aligned ranges before registering scratch.
  const initialScores = getWrittenPrefix(graph, output.varianceReduction, candidateCount);
  const pickedRows = maximumIterations
    ? getWrittenPrefix(graph, output.selectedCandidateRows, maximumIterations)
    : undefined;
  const pickedGains = maximumIterations
    ? getWrittenPrefix(graph, output.selectedVarianceReduction, maximumIterations)
    : undefined;
  validateGraphChunkBindingRanges(graph, id, {
    observationPositions: observationCount ? props.observationPositions : undefined,
    candidatePositions: props.candidatePositions,
    targetPositions: props.targetPositions,
    parameters: props.parameters,
    'output.varianceReduction': initialScores,
    'output.selectedCandidateRows': pickedRows,
    'output.selectedVarianceReduction': pickedGains,
    'output.validity': output.validity,
    'output.status.iterationCount': output.status.iterationCount,
    'output.status.converged': output.status.converged,
    'output.status.iterationLimitReached': output.status.iterationLimitReached
  });
  const state = createTransientView(graph, `${id}-state`, 'uint32', stateLength);
  const factorStorage = createTransientView(graph, `${id}-factor`, 'float32', factorLength);
  const projections = createTransientView(graph, `${id}-projections`, 'float32', projectionLength);
  const residual = createTransientView(graph, `${id}-residual`, 'float32', 2 * residualLength);
  const scores = createTransientView(graph, `${id}-scores`, 'float32', 3 * candidateCount);
  const observationPositions = observationCount
    ? props.observationPositions
    : createTransientView(graph, `${id}-empty-observations`, 'float32x2', 1);
  const gate = createWGSLDispatchGate(graph, {
    id: `${id}-dispatch`,
    operation: OPERATION,
    shapes: [
      [designPositionCount, DESIGN_WORKGROUP_SIZE],
      [residualLength, DESIGN_WORKGROUP_SIZE],
      [candidateCount, DESIGN_WORKGROUP_SIZE]
    ]
  });
  const constants = /* wgsl */ `
const OBSERVATION_COUNT: u32 = ${observationCount}u;
const OBSERVATION_STRIDE: u32 = ${observationStride}u;
const CANDIDATE_COUNT: u32 = ${candidateCount}u;
const DESIGN_POSITION_COUNT: u32 = ${designPositionCount}u;
const RESIDUAL_LENGTH: u32 = ${residualLength}u;
const PROJECTED_CANDIDATES: u32 = ${projectedCandidates}u;
const KNOWN_POSITIONS: u32 = ${knownPositions}u;
const VALIDITY: u32 = 0u;
const ITERATION_COUNT: u32 = 1u;
const PICKED_ROW: u32 = 2u;
const PICKED_PIVOT: u32 = 3u;
const SELECTED_FLAGS: u32 = ${selectedFlags}u;
const SELECTIONS: u32 = ${selections}u;
const SELECTION_GAINS: u32 = ${selectionGains}u;
const MISSING_ROW: u32 = 0xffffffffu;
const PIVOT_TOLERANCE: f32 = ${getWGSLFloatLiteral(RELATIVE_CONDITIONAL_VARIANCE_TOLERANCE)};
${GET_NAN_WGSL}
`;
  const bindings = {
    observation: bind('observations', observationPositions, 'f32'),
    candidate: bind('candidates', props.candidatePositions, 'f32'),
    targets: bind('targets', props.targetPositions, 'f32'),
    parameters: bind('params', props.parameters, 'f32'),
    state: bind('state', state, 'u32'),
    updateState: bind('state', state, 'u32', 'read_write'),
    factor: bind('observationFactor', factorStorage, 'f32'),
    writeFactor: bind('observationFactor', factorStorage, 'f32', 'read_write'),
    projections: bind('projections', projections, 'f32'),
    writeProjections: bind('projections', projections, 'f32', 'read_write'),
    residual: bind('residual', residual, 'f32'),
    writeResidual: bind('residual', residual, 'f32', 'read_write'),
    scores: bind('scores', scores, 'f32'),
    writeScores: bind('scores', scores, 'f32', 'read_write'),
    initialScores: bind('initialScores', initialScores, 'f32', 'read_write')
  } as const;
  const makeNode = (
    suffix: string,
    kernelBindings: WGSLKernelBinding[],
    declarations: string,
    body: string,
    invocationCount = 1,
    workgroupSize = 2,
    gateSlot?: number
  ) =>
    createWGSLKernelNode(graph, {
      id: `${id}-${suffix}`,
      operation: OPERATION,
      invocationCount,
      workgroupSize,
      bindings: kernelBindings,
      declarations: constants + declarations,
      body,
      ...(gateSlot !== undefined ? gate.getGate(gateSlot) : {})
    });
  const locationBindings = [bindings.observation, bindings.candidate, bindings.targets];
  const covarianceDeclarations =
    IS_FINITE_VALUE_WGSL + DESIGN_POSITION_WGSL + DESIGN_COVARIANCE_WGSL;
  const observationDeclarations = covarianceDeclarations + DESIGN_OBSERVATION_WGSL;
  const factor = getDesignFactorKernel(observationStride);
  const scoreBindings = [
    bindings.parameters,
    bindings.candidate,
    bindings.projections,
    bindings.residual,
    bindings.state,
    bindings.writeScores
  ];
  const scoreBody = /* wgsl */ `
let gain = getGain(index);
scores[scoresOffset + index] = gain.x;
scores[scoresOffset + CANDIDATE_COUNT + index] = gain.y;
scores[scoresOffset + 2u * CANDIDATE_COUNT + index] = gain.z;`;
  const nodes: GPUCommandNode<Parameters>[] = [
    // Reference initialization checks 32 observation positions, 128 candidates and 256 targets.
    // contract-allow: single-invocation -- one observation factor with a maximum size of 32.
    makeNode(
      'initialize',
      [
        ...locationBindings,
        bindings.parameters,
        bindings.updateState,
        bindings.writeFactor,
        gate.binding
      ],
      observationDeclarations + factor.declarations,
      `
state[stateOffset + VALIDITY] = 0u;
state[stateOffset + ITERATION_COUNT] = 0u;
state[stateOffset + PICKED_ROW] = CANDIDATE_COUNT;
${gate.disarmWGSL}
${factor.body}
${gate.armWGSL}`
    ),
    makeNode(
      'project-observations',
      [...locationBindings, bindings.parameters, bindings.factor, bindings.writeProjections],
      observationDeclarations + factor.solveDeclarations,
      PROJECT_OBSERVATIONS_WGSL,
      designPositionCount,
      DESIGN_WORKGROUP_SIZE,
      0
    ),
    makeNode(
      'condition-design',
      [
        bindings.candidate,
        bindings.targets,
        bindings.parameters,
        bindings.projections,
        bindings.writeResidual
      ],
      covarianceDeclarations + SCHUR_ROUNDING_WGSL,
      CONDITION_DESIGN_WGSL,
      residualLength,
      DESIGN_WORKGROUP_SIZE,
      1
    ),
    makeNode(
      'initial-scores',
      [...scoreBindings, bindings.initialScores],
      SCORE_DESIGN_WGSL,
      `${scoreBody} initialScores[initialScoresOffset + index] = gain.x;`,
      candidateCount,
      DESIGN_WORKGROUP_SIZE
    )
  ];

  for (let round = 0; round < maximumIterations; round++) {
    nodes.push(
      // contract-allow: single-invocation -- a deterministic argmax over at most 128 candidates.
      makeNode(
        `choose-${round}`,
        [bindings.updateState, bindings.scores, bindings.residual, gate.binding],
        CHOOSE_DESIGN_WGSL,
        `
if (state[stateOffset + VALIDITY] == 0u || state[stateOffset + PICKED_ROW] == MISSING_ROW) { return; }
let choice = findChoice(true);
state[stateOffset + PICKED_ROW] = choice.row;
if (choice.row == MISSING_ROW) {
  state[stateOffset + VALIDITY] = u32(choice.valid);
  ${gate.disarmWGSL}
  return;
}
let iteration = state[stateOffset + ITERATION_COUNT];
state[stateOffset + SELECTIONS + iteration] = choice.row;
state[stateOffset + SELECTION_GAINS + iteration] = bitcast<u32>(choice.gain);
state[stateOffset + SELECTED_FLAGS + choice.row] = 1u;
state[stateOffset + PICKED_PIVOT] = bitcast<u32>(residual[residualOffset + choice.row * CANDIDATE_COUNT + choice.row]);
state[stateOffset + ITERATION_COUNT] = iteration + 1u;`
      ),
      makeNode(
        `update-${round}`,
        [
          bindings.state,
          bindings.candidate,
          bindings.targets,
          bindings.parameters,
          bindings.writeResidual
        ],
        DESIGN_POSITION_WGSL + DESIGN_MEASUREMENT_WGSL + SCHUR_ROUNDING_WGSL,
        UPDATE_DESIGN_WGSL,
        residualLength,
        DESIGN_WORKGROUP_SIZE,
        1
      ),
      makeNode(
        `score-${round}`,
        scoreBindings,
        SCORE_DESIGN_WGSL,
        scoreBody,
        candidateCount,
        DESIGN_WORKGROUP_SIZE,
        2
      )
    );
  }

  const pickBindings =
    pickedRows && pickedGains
      ? [
          bind('pickedRows', pickedRows, 'u32', 'read_write'),
          bind('pickedGains', pickedGains, 'f32', 'read_write')
        ]
      : [];
  // The publication invocation at row zero also checks the at most 128 remaining gains.
  // contract-allow: single-invocation -- one 128-candidate scan even for a zero-pick budget.
  nodes.push(
    makeNode(
      'publish',
      [
        bindings.state,
        bindings.scores,
        ...pickBindings,
        bind('validity', output.validity, 'u32', 'read_write'),
        bind('iterationCount', output.status.iterationCount, 'u32', 'read_write'),
        bind('converged', output.status.converged, 'u32', 'read_write'),
        bind('iterationLimitReached', output.status.iterationLimitReached, 'u32', 'read_write')
      ],
      CHOOSE_DESIGN_WGSL,
      `
let iterations = state[stateOffset + ITERATION_COUNT];
${
  maximumIterations > 0
    ? `var pickedRow = MISSING_ROW;
var pickedGain = getNaN();
if (index < iterations) {
  pickedRow = state[stateOffset + SELECTIONS + index];
  pickedGain = bitcast<f32>(state[stateOffset + SELECTION_GAINS + index]);
}
pickedRows[pickedRowsOffset + index] = pickedRow;
pickedGains[pickedGainsOffset + index] = pickedGain;`
    : ''
}
if (index == 0u) {
  let remaining = findChoice(false);
  let valid = state[stateOffset + VALIDITY] != 0u && remaining.valid;
  validity[validityOffset] = u32(valid);
  iterationCount[iterationCountOffset] = iterations;
  converged[convergedOffset] = u32(valid && remaining.row == MISSING_ROW);
  iterationLimitReached[iterationLimitReachedOffset] = u32(valid && remaining.row != MISSING_ROW);
}`,
      Math.max(1, maximumIterations),
      DESIGN_WORKGROUP_SIZE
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
    : graph.createDataView(view.buffer, {
        format: view.format,
        byteOffset: view.byteOffset,
        length
      });
}

function bind(
  name: string,
  view: GraphDataView,
  type: WGSLKernelBinding['type'],
  access: WGSLKernelBinding['access'] = 'read'
): WGSLKernelBinding {
  return {name, view, type, access};
}
