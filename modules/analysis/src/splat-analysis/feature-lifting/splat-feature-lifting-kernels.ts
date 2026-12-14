// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  FIXED_POINT_WGSL,
  FIXED_POINT_WORD_COUNT,
  createFixedPointClearNode,
  getFixedPointAtomicAddWGSL,
  getFixedPointMagnitudeUnitExponent
} from '../../analysis-core/kernels/fixed-point-accumulator';
import {
  validateCapacity,
  validateGPUStorageBindingByteLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {getSplatCompositeNodes, prepareSplatComposite} from '../operations/splat-composite-nodes';
import type {GPUSplatFramePort} from '../operations/splat-frame-port';
import type {GPUSplatFeatureLiftingOutput} from './gpu-splat-feature-lifting';
import {
  GPU_SPLAT_FEATURE_LIFTING_MAXIMUM_ABSOLUTE_FEATURE,
  GPU_SPLAT_FEATURE_LIFTING_PARAMETER_LENGTH,
  SPLAT_FEATURE_LIFTING_PARAMETER_WORDS as PARAMETER_WORDS
} from './splat-feature-lifting-parameters';

const OPERATION = 'GPUSplatFeatureLifting';
const LOSS_WORD_COUNT = 3;
const PREPARED_FEATURE_HEADER_WORD_COUNT = 2;
const MAXIMUM_ABSOLUTE_FEATURE_WGSL = `${GPU_SPLAT_FEATURE_LIFTING_MAXIMUM_ABSOLUTE_FEATURE}.0`;

type SplatFeatureLiftingInput = {
  frame: GPUSplatFramePort;
  values: GraphDataView<'float32' | 'uint32'>;
  validity?: GraphDataView<'uint32'>;
  complete?: GraphDataView<'uint32'>;
};

export type SplatFeatureLiftingPlan = {
  id: string;
  mode: 'feature' | 'mask';
  views: readonly SplatFeatureLiftingInput[];
  output: GPUSplatFeatureLiftingOutput;
  settings: GraphDataView<'float32'> | Float32Array;
  query?: GraphDataView<'float32'>;
  maximumTileSplats: number;
  rowCount: number;
  featureCount: number;
  /** Three words per accumulator cell, followed by a batch loss bit when rows exist. */
  scratchWords: number;
  weightUnit: number;
  featureUnit: number;
};

export function getSplatFeatureLiftingNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: SplatFeatureLiftingPlan
): GPUCommandNode<Parameters>[] {
  const {id, views, settings, rowCount, scratchWords, mode, featureCount} = plan;
  const preparedWords = mode === 'feature' ? featureCount + PREPARED_FEATURE_HEADER_WORD_COUNT : 1;
  for (const [name, words] of [
    ['accumulation scratch', scratchWords],
    [
      'settings and status scratch',
      Math.max(preparedWords, GPU_SPLAT_FEATURE_LIFTING_PARAMETER_LENGTH)
    ]
  ] as const) {
    const byteLength = words * 4;
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      name,
      byteLength,
      'reduce the Gaussian row count or featureCount'
    );
    validateCapacity(
      id,
      `${name} byteLength`,
      byteLength,
      0,
      graph.device.limits.maxBufferSize,
      'device.limits.maxBufferSize'
    );
  }

  const {parameters, nodes} = createSpatialStatisticsParameterNodes(
    graph,
    `${id}-settings`,
    settings
  );
  const prepared = createTransientView(graph, `${id}-prepared`, 'float32', preparedWords);
  const loss = createTransientView(graph, `${id}-loss`, 'uint32', LOSS_WORD_COUNT);
  const frameLoss = createTransientView(graph, `${id}-frame-loss`, 'uint32', 1);
  const framePrecision = createTransientView(graph, `${id}-frame-precision`, 'uint32', 1);
  const scratch = rowCount
    ? createTransientView(graph, `${id}-accumulation`, 'uint32', scratchWords)
    : undefined;

  nodes.push(
    createFillNode(graph, {
      id: `${id}-clear-loss`,
      operation: OPERATION,
      view: loss,
      type: 'u32',
      value: '0u'
    }),
    createPrepareNode(graph, plan, parameters, prepared)
  );
  if (scratch) {
    nodes.push(
      createFixedPointClearNode(graph, {
        id: `${id}-clear-accumulation`,
        operation: OPERATION,
        words: scratch
      })
    );
  }
  for (const [viewIndex, view] of views.entries()) {
    const viewId = `${id}-view-${viewIndex}`;
    const activeScratch = view.frame.sceneRows.length ? scratch : undefined;
    const composite = prepareSplatComposite({
      id: viewId,
      operation: OPERATION,
      frame: view.frame,
      parameters: activeScratch ? parameters : undefined,
      maximumTileSplats: plan.maximumTileSplats,
      candidateOverflow: frameLoss,
      precisionStatus: {precisionCullCount: framePrecision},
      ...(activeScratch ? getWalkHooks(plan, view, activeScratch) : {}),
      finish: ''
    });
    nodes.push(
      ...getSplatCompositeNodes(graph, activeScratch ? composite : {...composite, walk: undefined}),
      createMergeLossNode(graph, viewId, loss, frameLoss, framePrecision, view.complete)
    );
  }
  if (scratch) nodes.push(createPublishRowsNode(graph, plan, parameters, prepared, scratch));
  nodes.push(createPublishStatusNode(graph, plan, prepared, loss, scratch));
  return nodes;
}

function getWalkHooks(
  plan: SplatFeatureLiftingPlan,
  view: SplatFeatureLiftingInput,
  scratch: GraphDataView<'uint32'>
) {
  const {mode, featureCount, weightUnit, featureUnit} = plan;
  const pixelChecks = /* wgsl */ `
if (!isFiniteValue(readParameters(${PARAMETER_WORDS.minimumAlpha}u))
  || readParameters(${PARAMETER_WORDS.minimumAlpha}u) < 0.0
  || readParameters(${PARAMETER_WORDS.minimumAlpha}u) > 1.0) { return; }
${view.complete ? 'if (readImageComplete(0u) != 1u) { return; }' : ''}
${view.validity ? 'if (readPixelValidity(index) == 0u) { return; }' : ''}`;
  const readPixel =
    mode === 'feature'
      ? /* wgsl */ `
let pixelBase = index * ${featureCount}u;
for (var component = 0u; component < ${featureCount}u; component++) {
  let componentValue = readPixelValues(pixelBase + component);
  if (!isFiniteValue(componentValue) || abs(componentValue) > ${MAXIMUM_ABSOLUTE_FEATURE_WGSL}) {
    return;
  }
}`
      : view.values.format === 'uint32'
        ? /* wgsl */ `let foreground = readPixelValues(index) != 0u;`
        : /* wgsl */ `
let logit = readPixelValues(index);
let logitThreshold = readParameters(${PARAMETER_WORDS.maskLogitThreshold}u);
if (!isFiniteValue(logit) || !isFiniteValue(logitThreshold)) { return; }
let foreground = logit > logitThreshold;`;
  const accumulate =
    mode === 'feature'
      ? /* wgsl */ `
  for (var component = 0u; component < ${featureCount}u; component++) {
    let featureValue = readPixelValues(pixelBase + component);
    let quantizedFeature = quantizeFixedPoint(weight * featureValue, ${featureUnit});
    let nonzeroFeature = (bitcast<u32>(featureValue) & 0x7fffffffu) != 0u;
    lostTerm = lostTerm || (nonzeroFeature && all(quantizedFeature == vec3u(0u)));
    addFixedPointToScratch(channelBase + 1u + component, quantizedFeature);
  }`
      : /* wgsl */ `
  if (foreground) {
    addFixedPointToScratch(channelBase + 1u, quantizedWeight);
  }`;
  return {
    inputs: {
      pixelValues: view.values,
      ...(view.validity ? {pixelValidity: view.validity} : {}),
      ...(view.complete ? {imageComplete: view.complete} : {})
    },
    atomicOutputs: {scratch},
    declarations: `${IS_FINITE_VALUE_WGSL}
${FIXED_POINT_WGSL}
${getFixedPointAtomicAddWGSL('scratch')}`,
    initialize: `${pixelChecks}
${readPixel}`,
    visit: /* wgsl */ `
if (weight > 0.0) {
  let channelBase = row * ${featureCount + 1}u;
  let quantizedWeight = quantizeFixedPoint(weight, ${weightUnit});
  var lostTerm = all(quantizedWeight == vec3u(0u));
  addFixedPointToScratch(channelBase, quantizedWeight);${accumulate}
  if (lostTerm) { atomicOr(&scratch[scratchOffset + ${plan.scratchWords - 1}u], 1u); }
}`
  };
}

function createPrepareNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: SplatFeatureLiftingPlan,
  parameters: GraphDataView<'float32'>,
  prepared: GraphDataView<'float32'>
): GPUCommandNode<Parameters> {
  const {featureCount, mode, query} = plan;
  const featureMode = mode === 'feature';
  // Max-absolute normalization bounds every squared component and dot term by one.
  const cosineUnit = getFixedPointMagnitudeUnitExponent(1, featureCount);
  const needsLogitThreshold =
    !featureMode && plan.views.some(view => view.values.format === 'float32');
  const scoreThresholdIndex = featureMode
    ? PARAMETER_WORDS.minimumSimilarity
    : PARAMETER_WORDS.minimumMaskVote;
  return createWGSLKernelNode(graph, {
    id: `${plan.id}-prepare`,
    operation: OPERATION,
    // Normalizes one query, bounded by GPU_SPLAT_FEATURE_LIFTING_MAXIMUM_FEATURE_COUNT = 1024.
    // contract-allow: single-invocation.
    invocationCount: 1,
    bindings: [
      getWGSLKernelBinding('parameters', parameters),
      getWGSLKernelBinding('prepared', prepared, 'read_write'),
      ...(query ? [getWGSLKernelBinding('queryVector', query)] : [])
    ],
    declarations: featureMode
      ? `${IS_FINITE_VALUE_WGSL}\n${FIXED_POINT_WGSL}`
      : IS_FINITE_VALUE_WGSL,
    body: /* wgsl */ `
prepared[preparedOffset] = 0.0;
let alphaThreshold = parameters[parametersOffset + ${PARAMETER_WORDS.minimumAlpha}u];
let scoreThreshold = parameters[parametersOffset + ${scoreThresholdIndex}u];
if (!isFiniteValue(alphaThreshold) || alphaThreshold < 0.0 || alphaThreshold > 1.0
  || !isFiniteValue(scoreThreshold) || scoreThreshold < ${featureMode ? '-1.0' : '0.0'}
  || scoreThreshold > 1.0) { return; }
${
  needsLogitThreshold
    ? `let logitThreshold = parameters[parametersOffset + ${PARAMETER_WORDS.maskLogitThreshold}u];
if (!isFiniteValue(logitThreshold)) { return; }`
    : ''
}
${
  featureMode
    ? /* wgsl */ `
var queryScale = 0.0;
for (var component = 0u; component < ${featureCount}u; component++) {
  let componentValue = queryVector[queryVectorOffset + component];
  if (!isFiniteValue(componentValue) || abs(componentValue) > ${MAXIMUM_ABSOLUTE_FEATURE_WGSL}) {
    return;
  }
  queryScale = max(queryScale, abs(componentValue));
}
if (!(queryScale > 0.0)) { return; }
queryScale = max(queryScale, 0x1p-126f);
var squaredNorm = vec3u(0u);
for (var component = 0u; component < ${featureCount}u; component++) {
  let scaledComponent = queryVector[queryVectorOffset + component] / queryScale;
  squaredNorm = addFixedPoint(squaredNorm,
    quantizeFixedPoint(scaledComponent * scaledComponent, ${cosineUnit}));
  prepared[preparedOffset + ${PREPARED_FEATURE_HEADER_WORD_COUNT}u + component] = scaledComponent;
}
let decodedNorm = getFixedPointFloat(squaredNorm, ${cosineUnit});
if (!(decodedNorm > 0.0)) { return; }
prepared[preparedOffset + 1u] = sqrt(decodedNorm);`
    : ''
}
prepared[preparedOffset] = 1.0;`
  });
}

function createMergeLossNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  loss: GraphDataView<'uint32'>,
  frameLoss: GraphDataView<'uint32'>,
  framePrecision: GraphDataView<'uint32'>,
  complete: GraphDataView<'uint32'> | undefined
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode(graph, {
    id: `${id}-merge-loss`,
    operation: OPERATION,
    invocationCount: 1,
    bindings: [
      getWGSLKernelBinding('loss', loss, 'read_write'),
      getWGSLKernelBinding('frameLoss', frameLoss),
      getWGSLKernelBinding('framePrecision', framePrecision),
      ...(complete ? [getWGSLKernelBinding('imageComplete', complete)] : [])
    ],
    body: /* wgsl */ `
loss[lossOffset] |= frameLoss[frameLossOffset];
loss[lossOffset + 1u] += framePrecision[framePrecisionOffset];
${
  complete
    ? 'loss[lossOffset + 2u] |= select(0u, 1u, imageComplete[imageCompleteOffset] != 1u);'
    : ''
}`
  });
}

function createPublishRowsNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: SplatFeatureLiftingPlan,
  parameters: GraphDataView<'float32'>,
  prepared: GraphDataView<'float32'>,
  scratch: GraphDataView<'uint32'>
): GPUCommandNode<Parameters> {
  const {id, rowCount, featureCount, weightUnit, featureUnit, output, mode} = plan;
  const featureMode = mode === 'feature';
  const cosineUnit = getFixedPointMagnitudeUnitExponent(1, featureCount);
  const thresholdIndex = featureMode
    ? PARAMETER_WORDS.minimumSimilarity
    : PARAMETER_WORDS.minimumMaskVote;
  const computeScore = featureMode
    ? /* wgsl */ `
let meanBase = meanOffset + index * ${featureCount}u;
var meanScale = 0.0;
for (var component = 0u; component < ${featureCount}u; component++) {
  var componentMean = getNaN();
  if (observed) {
    let weightedSum = readSum(channelBase + 1u + component, ${featureUnit});
    componentMean = weightedSum / totalWeight;
    meanScale = max(meanScale, abs(componentMean));
  }
  mean[meanBase + component] = componentMean;
}
if (canClassify && meanScale > 0.0) {
  var dotProduct = vec3u(0u);
  var squaredNorm = vec3u(0u);
  for (var component = 0u; component < ${featureCount}u; component++) {
    let scaledMean = mean[meanBase + component] / meanScale;
    let scaledQuery = prepared[preparedOffset + ${PREPARED_FEATURE_HEADER_WORD_COUNT}u + component];
    dotProduct = addFixedPoint(dotProduct,
      quantizeFixedPoint(scaledMean * scaledQuery, ${cosineUnit}));
    squaredNorm = addFixedPoint(squaredNorm,
      quantizeFixedPoint(scaledMean * scaledMean, ${cosineUnit}));
  }
  let decodedDotProduct = getFixedPointFloat(dotProduct, ${cosineUnit});
  let meanNorm = sqrt(getFixedPointFloat(squaredNorm, ${cosineUnit}));
  score = clamp(decodedDotProduct / (meanNorm * prepared[preparedOffset + 1u]), -1.0, 1.0);
}`
    : /* wgsl */ `
if (canClassify) {
  score = clamp(readSum(channelBase + 1u, ${weightUnit}) / totalWeight, 0.0, 1.0);
}`;
  return createWGSLKernelNode(graph, {
    id: `${id}-publish-rows`,
    operation: OPERATION,
    invocationCount: rowCount,
    bindings: [
      getWGSLKernelBinding('scratch', scratch),
      getWGSLKernelBinding('prepared', prepared),
      getWGSLKernelBinding('parameters', parameters),
      getWGSLKernelBinding('weightSum', output.weightSum, 'read_write'),
      getWGSLKernelBinding('scores', output.scores, 'read_write'),
      getWGSLKernelBinding('labels', output.labels, 'read_write'),
      getWGSLKernelBinding('validity', output.validity, 'read_write'),
      ...(output.mean ? [getWGSLKernelBinding('mean', output.mean, 'read_write')] : [])
    ],
    declarations: /* wgsl */ `
${FIXED_POINT_WGSL}
${GET_NAN_WGSL}
${IS_FINITE_VALUE_WGSL}
fn readSum(cell: u32, unitExponent: i32) -> f32 {
  let base = scratchOffset + cell * ${FIXED_POINT_WORD_COUNT}u;
  let words = vec3u(scratch[base], scratch[base + 1u], scratch[base + 2u]);
  return getFixedPointFloat(words, unitExponent);
}`,
    body: /* wgsl */ `
let channelBase = index * ${featureCount + 1}u;
let totalWeight = readSum(channelBase, ${weightUnit});
let observed = totalWeight > 0.0;
let canClassify = observed && prepared[preparedOffset] == 1.0;
var score = getNaN();
${computeScore}
let classified = isFiniteValue(score);
var label = 0xffffffffu;
if (classified) {
  label = select(0u, 1u, score >= parameters[parametersOffset + ${thresholdIndex}u]);
}
weightSum[weightSumOffset + index] = totalWeight;
scores[scoresOffset + index] = score;
labels[labelsOffset + index] = label;
validity[validityOffset + index] = select(0u, 1u, classified);`
  });
}

function createPublishStatusNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: SplatFeatureLiftingPlan,
  prepared: GraphDataView<'float32'>,
  loss: GraphDataView<'uint32'>,
  scratch: GraphDataView<'uint32'> | undefined
): GPUCommandNode<Parameters> {
  const {status} = plan.output;
  return createWGSLKernelNode(graph, {
    id: `${plan.id}-publish-status`,
    operation: OPERATION,
    invocationCount: 1,
    bindings: [
      getWGSLKernelBinding('prepared', prepared),
      getWGSLKernelBinding('loss', loss),
      getWGSLKernelBinding('candidateOverflow', status.candidateOverflow, 'read_write'),
      getWGSLKernelBinding('precisionCullCount', status.precisionCullCount, 'read_write'),
      getWGSLKernelBinding('inputIncomplete', status.inputIncomplete, 'read_write'),
      getWGSLKernelBinding('complete', status.complete, 'read_write'),
      ...(scratch ? [getWGSLKernelBinding('scratch', scratch)] : []),
      ...(status.approximation
        ? [getWGSLKernelBinding('approximation', status.approximation, 'read_write')]
        : [])
    ],
    body: /* wgsl */ `
let capacityLoss = loss[lossOffset];
let precisionLoss = loss[lossOffset + 1u];
let incompleteSource = loss[lossOffset + 2u];
let numericalLoss = ${scratch ? `scratch[scratchOffset + ${plan.scratchWords - 1}u]` : '0u'};
candidateOverflow[candidateOverflowOffset] = capacityLoss;
precisionCullCount[precisionCullCountOffset] = precisionLoss;
inputIncomplete[inputIncompleteOffset] = incompleteSource;
${status.approximation ? 'approximation[approximationOffset] = numericalLoss;' : ''}
complete[completeOffset] = select(0u, 1u,
  prepared[preparedOffset] == 1.0
  && (capacityLoss | precisionLoss | incompleteSource | numericalLoss) == 0u);`
  });
}
