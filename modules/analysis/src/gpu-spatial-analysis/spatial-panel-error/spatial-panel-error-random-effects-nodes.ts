// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {validateGPUStorageBindingByteLength} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getRegressionWeightsLossNodes} from '../spatial-regression/regression-weights-completeness';
import type {GPUSpatialPanelErrorRandomEffectsMaximumLikelihood} from './gpu-spatial-panel-error-random-effects-maximum-likelihood';
import {
  PANEL_ERROR_RANDOM_EFFECTS_MAXIMUM_CENTERED_MAGNITUDE,
  GPU_PANEL_ERROR_RANDOM_EFFECTS_STATUS,
  GPU_PANEL_ERROR_RANDOM_EFFECTS_SUMMARY,
  PANEL_ERROR_RANDOM_EFFECTS_GRID_SIDE
} from './spatial-panel-error-random-effects-parameters';
import {
  getPanelErrorClusteredCovarianceWGSL,
  getPanelErrorRandomEffectsProfileWGSL
} from './spatial-panel-error-random-effects-wgsl';

const OPERATION = 'GPUSpatialPanelErrorRandomEffectsMaximumLikelihood';
const GRID_POINT_COUNT = PANEL_ERROR_RANDOM_EFFECTS_GRID_SIDE ** 2;
const PROFILE_WORKGROUP_SIZE = 16;

const SEARCH_STATE = /* wgsl */ `
const WEIGHT_SCALE = 0u;
const LAMBDA_BOUND = 1u;
const LOG_RATIO_BOUND = 2u;
const RATIO_BOUND = 3u;
const TOLERANCE = 4u;
const LAMBDA_LOW = 5u;
const LAMBDA_HIGH = 6u;
const LOG_RATIO_LOW = 7u;
const LOG_RATIO_HIGH = 8u;
const BEST_LAMBDA = 9u;
const BEST_LOG_RATIO = 10u;
const BEST_LIKELIHOOD = 11u;
const ITERATION_COUNT = 12u;
const CONVERGED = 13u;
const LIMIT_REACHED = 14u;
const CODE = 15u;
const CENTERED_COEFFICIENTS = 16u;
const GRID_SIDE = ${PANEL_ERROR_RANDOM_EFFECTS_GRID_SIDE}u;
const GRID_POINT_COUNT = ${GRID_POINT_COUNT}u;
const GRID_INTERVAL_COUNT = f32(GRID_SIDE - 1u);

fn gridValue(low: f32, high: f32, slot: u32) -> f32 {
  if (slot == 0u) { return low; }
  if (slot == GRID_SIDE - 1u) { return high; }
  return low + (high - low) * (f32(slot) / GRID_INTERVAL_COUNT);
}

fn candidateLambda(slot: u32) -> f32 {
  return gridValue(search[searchOffset + LAMBDA_LOW], search[searchOffset + LAMBDA_HIGH], slot % GRID_SIDE);
}

fn candidateLogRatio(slot: u32) -> f32 {
  return gridValue(search[searchOffset + LOG_RATIO_LOW], search[searchOffset + LOG_RATIO_HIGH], slot / GRID_SIDE);
}
`;
const SEARCH_LENGTH = 16;

export function getPanelErrorRandomEffectsNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  contributor: GPUSpatialPanelErrorRandomEffectsMaximumLikelihood
): GPUCommandNode<Parameters>[] {
  const {id, props, entityCount, maximumIterations} = contributor;
  const {periodCount, predictorCount, weights, output} = props;
  const rowCount = entityCount * periodCount;
  const coefficientCount = predictorCount + 1;
  const columnCount = coefficientCount + 1;
  const meanLength = entityCount * columnCount;
  const meanWordCount = meanLength + columnCount;
  const componentLength = (rowCount + entityCount) * columnCount;
  const componentWordCount = 2 * componentLength + columnCount;
  const searchWordCount = SEARCH_LENGTH + coefficientCount;
  for (const [name, wordCount] of [
    ['dense weights', entityCount ** 2],
    ['panel means and origins', meanWordCount],
    ['panel components and origins', componentWordCount],
    ['profile likelihoods', GRID_POINT_COUNT],
    ['profile search state', searchWordCount],
    ['dispatch gate', 3]
  ] as const) {
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      name,
      wordCount * 4,
      'reduce the entity, period or predictor count'
    );
  }
  const completeness = getRegressionWeightsLossNodes(graph, id, weights);
  const denseWeights = createTransientView(
    graph,
    `${id}-dense-weights`,
    'float32',
    entityCount ** 2
  );
  const means = createTransientView(graph, `${id}-means`, 'float32', meanWordCount);
  const components = createTransientView(graph, `${id}-components`, 'float32', componentWordCount);
  const search = createTransientView(graph, `${id}-search`, 'float32', searchWordCount);
  const likelihoods = createTransientView(graph, `${id}-likelihoods`, 'float32', GRID_POINT_COUNT);
  const gate = createWGSLDispatchGate(graph, {
    id: `${id}-dispatch`,
    operation: OPERATION,
    shapes: [[GRID_POINT_COUNT, PROFILE_WORKGROUP_SIZE]]
  });

  const dimensions = /* wgsl */ `
const ENTITY_COUNT = ${entityCount}u;
const PERIOD_COUNT = ${periodCount}u;
const ROW_COUNT = ${rowCount}u;
const PREDICTOR_COUNT = ${predictorCount}u;
const COLUMN_COUNT = ${columnCount}u;`;
  const profile = getPanelErrorRandomEffectsProfileWGSL(entityCount, periodCount, coefficientCount);
  const searchRead = getWGSLKernelBinding('search', search);
  const searchWrite = getWGSLKernelBinding('search', search, 'read_write');
  const denseRead = getWGSLKernelBinding('denseWeights', denseWeights);
  const componentsRead = getWGSLKernelBinding('components', components);
  const predictorsRead = getWGSLKernelBinding('predictors', props.predictors);
  const responseRead = getWGSLKernelBinding('response', props.response);
  const nodes: GPUCommandNode<Parameters>[] = [
    ...completeness.nodes,
    createWGSLKernelNode(graph, {
      id: `${id}-prepare-weights`,
      operation: OPERATION,
      // contract-allow: single-invocation reference tier; GPU_PANEL_ERROR_RANDOM_EFFECTS_MAXIMUM_ENTITY_COUNT = 16, with at most 15 live CSR entries per row.
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('offsets', weights.offsets),
        getWGSLKernelBinding('neighbors', weights.neighbors),
        getWGSLKernelBinding('weightValues', weights.weights),
        getWGSLKernelBinding('parameters', props.parameters),
        getWGSLKernelBinding('denseWeights', denseWeights, 'read_write'),
        searchWrite,
        gate.binding,
        ...(completeness.loss ? [getWGSLKernelBinding('loss', completeness.loss)] : [])
      ],
      declarations: `${dimensions}\n${SEARCH_STATE}\n${GET_NAN_WGSL}\n${IS_FINITE_VALUE_WGSL}`,
      body: /* wgsl */ `
${gate.disarmWGSL}
search[searchOffset + CODE] = ${GPU_PANEL_ERROR_RANDOM_EFFECTS_STATUS.INVALID_INPUT}.0;
search[searchOffset + ITERATION_COUNT] = 0.0;
search[searchOffset + CONVERGED] = 0.0;
search[searchOffset + LIMIT_REACHED] = 0.0;
search[searchOffset + BEST_LAMBDA] = 0.0;
search[searchOffset + BEST_LOG_RATIO] = 0.0;
search[searchOffset + BEST_LIKELIHOOD] = getNaN();
${
  completeness.loss
    ? `if (loss[lossOffset] != 0u) {
  search[searchOffset + CODE] = ${GPU_PANEL_ERROR_RANDOM_EFFECTS_STATUS.INCOMPLETE_WEIGHTS}.0;
  return;
}`
    : ''
}
let lambdaBound = parameters[parametersOffset];
let ratioBound = parameters[parametersOffset + 1u];
let tolerance = parameters[parametersOffset + 2u];
if (!isFiniteValue(lambdaBound) || !(lambdaBound >= 0.0 && lambdaBound <= 0.95) ||
    !isFiniteValue(ratioBound) || !(ratioBound >= 0.0 && ratioBound <= 64.0) ||
    !isFiniteValue(tolerance) || !(tolerance >= 1e-6 && tolerance <= 1.0)) { return; }

let edgeCount = offsets[offsetsOffset + ENTITY_COUNT];
if (offsets[offsetsOffset] != 0u || edgeCount > ${weights.neighbors.length}u) { return; }
for (var slot = 0u; slot < ENTITY_COUNT * ENTITY_COUNT; slot++) {
  denseWeights[denseWeightsOffset + slot] = 0.0;
}
var weightScale = 0.0;
for (var entity = 0u; entity < ENTITY_COUNT; entity++) {
  let begin = offsets[offsetsOffset + entity];
  let end = offsets[offsetsOffset + entity + 1u];
  if (end < begin || end > edgeCount || end - begin >= ENTITY_COUNT) { return; }
  var rowSum = 0.0;
  var previous = 0u;
  for (var slot = begin; slot < end; slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    let value = weightValues[weightValuesOffset + slot];
    if (neighbor >= ENTITY_COUNT || neighbor == entity || (slot > begin && neighbor <= previous) ||
        !isFiniteValue(value) || value < 0.0) { return; }
    denseWeights[denseWeightsOffset + entity * ENTITY_COUNT + neighbor] = value;
    rowSum += value;
    previous = neighbor;
  }
  if (!isFiniteValue(rowSum)) { return; }
  weightScale = max(weightScale, rowSum);
}
// An all-zero graph has no spatial parameter to estimate. Fit with lambda fixed to zero.
let effectiveBound = select(0.0, lambdaBound, weightScale > 0.0);
let divisor = select(1.0, weightScale, weightScale > 0.0);
if (!isFiniteValue(effectiveBound / divisor)) { return; }
for (var slot = 0u; slot < ENTITY_COUNT * ENTITY_COUNT; slot++) {
  denseWeights[denseWeightsOffset + slot] /= divisor;
}
let logRatioBound = log(1.0 + f32(PERIOD_COUNT) * ratioBound);
search[searchOffset + WEIGHT_SCALE] = divisor;
search[searchOffset + LAMBDA_BOUND] = effectiveBound;
search[searchOffset + RATIO_BOUND] = ratioBound;
search[searchOffset + LOG_RATIO_BOUND] = logRatioBound;
search[searchOffset + TOLERANCE] = tolerance;
search[searchOffset + LAMBDA_LOW] = -effectiveBound;
search[searchOffset + LAMBDA_HIGH] = effectiveBound;
search[searchOffset + LOG_RATIO_LOW] = 0.0;
search[searchOffset + LOG_RATIO_HIGH] = logRatioBound;
search[searchOffset + CODE] = 0.0;
${gate.armWGSL}
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-entity-means`,
      operation: OPERATION,
      // Reference fit: each column walks at most 16 entities x 16 periods.
      invocationCount: columnCount,
      bindings: [predictorsRead, responseRead, getWGSLKernelBinding('means', means, 'read_write')],
      declarations: `${dimensions}
${GET_NAN_WGSL}
${IS_FINITE_VALUE_WGSL}
fn inputValue(row: u32, column: u32) -> f32 {
  if (column == 0u) { return 1.0; }
  if (column == COLUMN_COUNT - 1u) { return response[responseOffset + row]; }
  return predictors[predictorsOffset + row * PREDICTOR_COUNT + column - 1u];
}`,
      body: /* wgsl */ `
let originSlot = meansOffset + ENTITY_COUNT * COLUMN_COUNT + index;
if (index == 0u) {
  means[originSlot] = 0.0;
  for (var entity = 0u; entity < ENTITY_COUNT; entity++) {
    means[meansOffset + entity * COLUMN_COUNT] = 1.0;
  }
  return;
}
var minimum = inputValue(0u, index);
var maximum = minimum;
var finite = true;
for (var row = 0u; row < ROW_COUNT; row++) {
  let value = inputValue(row, index);
  finite = finite && isFiniteValue(value);
  minimum = min(minimum, value);
  maximum = max(maximum, value);
}
let origin = 0.5 * minimum + 0.5 * maximum;
let maximumMagnitude = max(abs(minimum - origin), abs(maximum - origin));
let usable = finite && maximumMagnitude <= ${PANEL_ERROR_RANDOM_EFFECTS_MAXIMUM_CENTERED_MAGNITUDE.toExponential()}f;
means[originSlot] = select(getNaN(), origin, usable);
for (var entity = 0u; entity < ENTITY_COUNT; entity++) {
  var entityMean = 0.0;
  for (var period = 0u; period < PERIOD_COUNT; period++) {
    let value = inputValue(period * ENTITY_COUNT + entity, index) - origin;
    entityMean += value / f32(PERIOD_COUNT);
  }
  means[meansOffset + entity * COLUMN_COUNT + index] = select(getNaN(), entityMean, usable);
}
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-panel-components`,
      operation: OPERATION,
      invocationCount: componentLength + columnCount,
      bindings: [
        predictorsRead,
        responseRead,
        denseRead,
        searchRead,
        getWGSLKernelBinding('means', means),
        getWGSLKernelBinding('components', components, 'read_write')
      ],
      declarations: `${dimensions}\n${SEARCH_STATE}
fn unfilteredValue(row: u32, entity: u32, column: u32) -> f32 {
  let entityMean = means[meansOffset + entity * COLUMN_COUNT + column];
  if (row >= ROW_COUNT) { return entityMean; }
  if (column == 0u) { return 0.0; }
  let origin = means[meansOffset + ENTITY_COUNT * COLUMN_COUNT + column];
  if (column == COLUMN_COUNT - 1u) { return (response[responseOffset + row] - origin) - entityMean; }
  return (predictors[predictorsOffset + row * PREDICTOR_COUNT + column - 1u] - origin) - entityMean;
}`,
      body: /* wgsl */ `
if (search[searchOffset + CODE] != 0.0) { return; }
let pairCount = (ROW_COUNT + ENTITY_COUNT) * COLUMN_COUNT;
if (index >= pairCount) {
  components[componentsOffset + pairCount + index] =
    means[meansOffset + ENTITY_COUNT * COLUMN_COUNT + index - pairCount];
  return;
}
let row = index / COLUMN_COUNT;
let entity = row % ENTITY_COUNT;
let column = index % COLUMN_COUNT;
let periodStart = row - entity;
let value = unfilteredValue(row, entity, column);
var laggedValue = 0.0;
for (var neighbor = 0u; neighbor < ENTITY_COUNT; neighbor++) {
  let weight = denseWeights[denseWeightsOffset + entity * ENTITY_COUNT + neighbor];
  if (weight != 0.0) {
    laggedValue += weight * unfilteredValue(periodStart + neighbor, neighbor, column);
  }
}
components[componentsOffset + 2u * index] = value;
components[componentsOffset + 2u * index + 1u] = laggedValue;
`
    })
  ];

  for (let iteration = 0; iteration < maximumIterations; iteration++) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-profile-${iteration}`,
        operation: OPERATION,
        invocationCount: GRID_POINT_COUNT,
        workgroupSize: PROFILE_WORKGROUP_SIZE,
        ...gate.getGate(0),
        bindings: [
          searchRead,
          denseRead,
          componentsRead,
          getWGSLKernelBinding('likelihoods', likelihoods, 'read_write')
        ],
        declarations: `${SEARCH_STATE}\n${profile}`,
        body: /* wgsl */ `
let fitted = fitProfile(candidateLambda(index), candidateLogRatio(index), false);
likelihoods[likelihoodsOffset + index] = select(getNaN(), fitted.likelihood, fitted.usable);
`
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-refine-${iteration}`,
        operation: OPERATION,
        // contract-allow: single-invocation reference tier; PANEL_ERROR_RANDOM_EFFECTS_GRID_SIDE = 17, at most 289 scalar candidates.
        invocationCount: 1,
        bindings: [searchWrite, getWGSLKernelBinding('likelihoods', likelihoods), gate.binding],
        declarations: `${SEARCH_STATE}\n${IS_FINITE_VALUE_WGSL}`,
        body: /* wgsl */ `
if (search[searchOffset + CODE] != 0.0 || search[searchOffset + CONVERGED] != 0.0) { return; }
let previousIterations = search[searchOffset + ITERATION_COUNT];
search[searchOffset + ITERATION_COUNT] = previousIterations + 1.0;
var bestLikelihood = search[searchOffset + BEST_LIKELIHOOD];
var bestLambda = search[searchOffset + BEST_LAMBDA];
var bestLogRatio = search[searchOffset + BEST_LOG_RATIO];
for (var slot = 0u; slot < GRID_POINT_COUNT; slot++) {
  let likelihood = likelihoods[likelihoodsOffset + slot];
  if (!isFiniteValue(likelihood)) { continue; }
  let scaledLambda = candidateLambda(slot);
  let logRatio = candidateLogRatio(slot);
  // Resolve exact ties deterministically toward the simpler nested model.
  let betterTie = logRatio < bestLogRatio ||
    (logRatio == bestLogRatio && abs(scaledLambda) < abs(bestLambda));
  if (!isFiniteValue(bestLikelihood) || likelihood > bestLikelihood ||
      (likelihood == bestLikelihood && betterTie)) {
    bestLikelihood = likelihood;
    bestLambda = scaledLambda;
    bestLogRatio = logRatio;
  }
}
if (!isFiniteValue(bestLikelihood)) {
  search[searchOffset + CODE] = ${GPU_PANEL_ERROR_RANDOM_EFFECTS_STATUS.NUMERICAL_FAILURE}.0;
  ${gate.disarmWGSL}
  return;
}
search[searchOffset + BEST_LIKELIHOOD] = bestLikelihood;
search[searchOffset + BEST_LAMBDA] = bestLambda;
search[searchOffset + BEST_LOG_RATIO] = bestLogRatio;
let lambdaSpacing = (search[searchOffset + LAMBDA_HIGH] - search[searchOffset + LAMBDA_LOW]) / GRID_INTERVAL_COUNT;
let ratioSpacing = (search[searchOffset + LOG_RATIO_HIGH] - search[searchOffset + LOG_RATIO_LOW]) / GRID_INTERVAL_COUNT;
if (max(lambdaSpacing, ratioSpacing) <= search[searchOffset + TOLERANCE]) {
  search[searchOffset + CONVERGED] = 1.0;
  ${gate.disarmWGSL}
  return;
}
if (previousIterations + 1.0 >= ${maximumIterations}.0) {
  search[searchOffset + LIMIT_REACHED] = 1.0;
  ${gate.disarmWGSL}
  return;
}
let lambdaBound = search[searchOffset + LAMBDA_BOUND];
let logRatioBound = search[searchOffset + LOG_RATIO_BOUND];
search[searchOffset + LAMBDA_LOW] = max(-lambdaBound, bestLambda - lambdaSpacing);
search[searchOffset + LAMBDA_HIGH] = min(lambdaBound, bestLambda + lambdaSpacing);
search[searchOffset + LOG_RATIO_LOW] = max(0.0, bestLogRatio - ratioSpacing);
search[searchOffset + LOG_RATIO_HIGH] = min(logRatioBound, bestLogRatio + ratioSpacing);
`
      })
    );
  }

  const cluster = output.clusteredCovariance;
  const summary = GPU_PANEL_ERROR_RANDOM_EFFECTS_SUMMARY;
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish-fit`,
      operation: OPERATION,
      // contract-allow: single-invocation reference tier; GPU_PANEL_ERROR_RANDOM_EFFECTS_MAXIMUM_ENTITY_COUNT = 16 and GPU_PANEL_ERROR_RANDOM_EFFECTS_MAXIMUM_PERIOD_COUNT = 16 bound the dense fit and transformed-row cluster scores.
      invocationCount: 1,
      bindings: [
        searchWrite,
        denseRead,
        componentsRead,
        getWGSLKernelBinding('coefficientsOut', output.coefficients, 'read_write'),
        getWGSLKernelBinding('summaryOut', output.summary, 'read_write'),
        getWGSLKernelBinding('codeOut', output.status.code, 'read_write'),
        ...(cluster
          ? [
              getWGSLKernelBinding('covarianceOut', cluster.matrix, 'read_write'),
              getWGSLKernelBinding('covarianceValidity', cluster.validity, 'read_write')
            ]
          : [])
      ],
      declarations: `${SEARCH_STATE}\n${profile}\n${
        cluster ? getPanelErrorClusteredCovarianceWGSL(cluster.axis, coefficientCount) : ''
      }`,
      body: /* wgsl */ `
var code = u32(search[searchOffset + CODE]);
var fitted: Profile;
let scaledLambda = search[searchOffset + BEST_LAMBDA];
let logRatio = search[searchOffset + BEST_LOG_RATIO];
if (code == 0u) {
  fitted = fitProfile(scaledLambda, logRatio, ${Boolean(cluster)});
  if (!fitted.usable) { code = ${GPU_PANEL_ERROR_RANDOM_EFFECTS_STATUS.NUMERICAL_FAILURE}u; }
}
var lambda = getNaN();
var ratio = getNaN();
var randomVariance = getNaN();
var boundary = getNaN();
var intercept = getNaN();
if (code == 0u) {
  let lambdaBound = search[searchOffset + LAMBDA_BOUND];
  let logRatioBound = search[searchOffset + LOG_RATIO_BOUND];
  lambda = scaledLambda / search[searchOffset + WEIGHT_SCALE];
  ratio = min((exp(logRatio) - 1.0) / f32(PERIOD_COUNT), search[searchOffset + RATIO_BOUND]);
  randomVariance = ratio * fitted.innovationVariance;
  boundary = f32(
    select(0u, 1u, lambdaBound > 0.0 && abs(scaledLambda) == lambdaBound) |
    select(0u, 2u, logRatio == 0.0) |
    select(0u, 4u, logRatioBound > 0.0 && logRatio == logRatioBound)
  );
  intercept = fitted.coefficients[0];
  for (var column = 1u; column < COEFFICIENT_COUNT; column++) {
    intercept -= columnOrigin(column) * fitted.coefficients[column];
  }
  intercept += columnOrigin(RESPONSE_COLUMN);
  if (!isFiniteValue(lambda) || !isFiniteValue(randomVariance) || !isFiniteValue(intercept)) {
    code = ${GPU_PANEL_ERROR_RANDOM_EFFECTS_STATUS.NUMERICAL_FAILURE}u;
  }
}
codeOut[codeOutOffset] = code;
search[searchOffset + CODE] = f32(code);
let usable = code == 0u;
for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
  search[searchOffset + CENTERED_COEFFICIENTS + column] = fitted.coefficients[column];
  let coefficient = select(fitted.coefficients[column], intercept, column == 0u);
  coefficientsOut[coefficientsOutOffset + column] = select(getNaN(), coefficient, usable);
}
summaryOut[summaryOutOffset + ${summary.lambda}u] = select(getNaN(), lambda, usable);
summaryOut[summaryOutOffset + ${summary.varianceRatio}u] = select(getNaN(), ratio, usable);
summaryOut[summaryOutOffset + ${summary.innovationVariance}u] = select(getNaN(), fitted.innovationVariance, usable);
summaryOut[summaryOutOffset + ${summary.randomEffectVariance}u] = select(getNaN(), randomVariance, usable);
summaryOut[summaryOutOffset + ${summary.logLikelihood}u] = select(getNaN(), fitted.likelihood, usable);
summaryOut[summaryOutOffset + ${summary.boundary}u] = select(getNaN(), boundary, usable);
${
  cluster
    ? `
if (usable) {
  publishClusteredCovariance(fitted, scaledLambda);
} else {
  covarianceValidity[covarianceValidityOffset] = 0u;
  for (var slot = 0u; slot < COEFFICIENT_COUNT * COEFFICIENT_COUNT; slot++) {
    covarianceOut[covarianceOutOffset + slot] = getNaN();
  }
}`
    : ''
}
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-status`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        searchRead,
        getWGSLKernelBinding('iterationOut', output.status.iterationCount, 'read_write'),
        getWGSLKernelBinding('convergedOut', output.status.converged, 'read_write'),
        getWGSLKernelBinding('limitOut', output.status.iterationLimitReached, 'read_write'),
        getWGSLKernelBinding('approximationOut', output.status.approximation, 'read_write')
      ],
      declarations: SEARCH_STATE,
      body: /* wgsl */ `
let usable = search[searchOffset + CODE] == 0.0;
iterationOut[iterationOutOffset] = u32(search[searchOffset + ITERATION_COUNT]);
convergedOut[convergedOutOffset] = select(0u, u32(search[searchOffset + CONVERGED]), usable);
limitOut[limitOutOffset] = select(0u, u32(search[searchOffset + LIMIT_REACHED]), usable);
approximationOut[approximationOutOffset] = select(0u, 1u, usable);
`
    })
  );
  if (output.residuals) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-publish-residuals`,
        operation: OPERATION,
        invocationCount: rowCount,
        bindings: [
          predictorsRead,
          responseRead,
          searchRead,
          componentsRead,
          getWGSLKernelBinding('residualsOut', output.residuals, 'read_write')
        ],
        declarations: `${dimensions}\n${SEARCH_STATE}\n${GET_NAN_WGSL}`,
        body: /* wgsl */ `
if (search[searchOffset + CODE] != 0.0) {
  residualsOut[residualsOutOffset + index] = getNaN();
  return;
}
let originStart = componentsOffset + 2u * (ROW_COUNT + ENTITY_COUNT) * COLUMN_COUNT;
let coefficientStart = searchOffset + CENTERED_COEFFICIENTS;
var residual = (response[responseOffset + index] - components[originStart + COLUMN_COUNT - 1u]) -
  search[coefficientStart];
for (var predictor = 0u; predictor < PREDICTOR_COUNT; predictor++) {
  let centered = predictors[predictorsOffset + index * PREDICTOR_COUNT + predictor] -
    components[originStart + predictor + 1u];
  residual -= centered * search[coefficientStart + predictor + 1u];
}
residualsOut[residualsOutOffset + index] = residual;
`
      })
    );
  }
  return nodes;
}
