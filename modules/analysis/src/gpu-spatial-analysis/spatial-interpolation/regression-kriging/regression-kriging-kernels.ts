// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {GPU_ORDINARY_LEAST_SQUARES_SUMMARY_ROW_COUNT} from '../../spatial-regression/ordinary-least-squares-parameters';
import {
  GPU_REGRESSION_KRIGING_STATUS,
  type GPURegressionKrigingOutput
} from './regression-kriging-parameters';

const OPERATION = 'addRegressionKrigingRecipe';
const SPATIAL_RESIDUALS = 0;
const EXACT_ZERO_RESIDUALS = 1;
const AFFINE_TREND_ROUNDOFF = 2;

type RegressionKrigingRows = {
  predictors: GraphDataView<'float32'>;
  response: GraphDataView<'float32'>;
  mask: GraphDataView<'uint32'>;
};

/** Pack training or prediction rows into the existing OLS layout. @internal */
export function createRegressionKrigingDesignNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  predictorCount: number,
  rowOffset: number,
  positions: GraphDataView<'float32x2'>,
  predictors: GraphDataView<'float32'>,
  output: RegressionKrigingRows,
  training?: Pick<RegressionKrigingRows, 'response'> & {mask?: GraphDataView<'uint32'>}
) {
  return createWGSLKernelNode(graph, {
    id,
    operation: OPERATION,
    variant: training ? 'pack-training-rows' : 'pack-query-rows',
    invocationCount: positions.length,
    bindings: [
      getWGSLKernelBinding('positions', positions),
      getWGSLKernelBinding('predictors', predictors),
      ...(training ? [getWGSLKernelBinding('response', training.response)] : []),
      ...(training?.mask ? [getWGSLKernelBinding('rowMask', training.mask)] : []),
      getWGSLKernelBinding('designOut', output.predictors, 'read_write'),
      getWGSLKernelBinding('responseOut', output.response, 'read_write'),
      getWGSLKernelBinding('maskOut', output.mask, 'read_write')
    ],
    declarations: `${GET_NAN_WGSL}${IS_FINITE_VALUE_WGSL}`,
    body: `let row = ${rowOffset}u + index;
let positionStart = positionsOffset + 2u * index;
let finitePosition = isFiniteValue(positions[positionStart]) &&
  isFiniteValue(positions[positionStart + 1u]);
responseOut[responseOutOffset + row] = ${training ? 'response[responseOffset + index]' : '0.0'};
maskOut[maskOutOffset + row] = ${
      training
        ? `u32(finitePosition${training.mask ? ' && rowMask[rowMaskOffset + index] != 0u' : ''})`
        : '0u'
    };
for (var column = 0u; column < ${predictorCount}u; column++) {
  let value = predictors[predictorsOffset + index * ${predictorCount}u + column];
  designOut[designOutOffset + row * ${predictorCount}u + column] =
    ${training ? 'value' : 'select(getNaN(), value, finitePosition)'};
}`
  });
}

/** Convert the training residual prefix to local kriging's univariate observation layout. @internal */
export function createRegressionKrigingObservationsNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  views: {
    residuals: GraphDataView<'float32'>;
    observations: GraphDataView<'float32x4'>;
    zeroFlags: GraphDataView<'uint32'>;
  }
) {
  return createWGSLKernelNode(graph, {
    id,
    operation: OPERATION,
    variant: 'pack-residual-observations',
    invocationCount: views.residuals.length,
    bindings: [
      getWGSLKernelBinding('residuals', views.residuals),
      getWGSLKernelBinding('observations', views.observations, 'read_write'),
      getWGSLKernelBinding('zeroFlags', views.zeroFlags, 'read_write')
    ],
    declarations: IS_FINITE_VALUE_WGSL,
    body: `let residual = residuals[residualsOffset + index];
let base = observationsOffset + 4u * index;
let finiteResidual = isFiniteValue(residual);
let exactZero = (bitcast<u32>(residual) & 0x7fffffffu) == 0u;
observations[base] = residual;
observations[base + 1u] = 0.0;
observations[base + 2u] = 0.0;
observations[base + 3u] = f32(u32(finiteResidual));
zeroFlags[zeroFlagsOffset + index] = u32(exactZero);`
  });
}

/** Combine the OLS code and residual checks in one resident handoff record. @internal */
export function createRegressionKrigingTrendEvidenceNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  views: {
    trendCode: GraphDataView<'uint32'>;
    trendSummary: GraphDataView<'float32'>;
    zeroCount: GraphDataView<'uint32'>;
    affineCount?: GraphDataView<'uint32'>;
    trendEvidence: GraphDataView<'uint32x2'>;
  }
) {
  return createWGSLKernelNode(graph, {
    id,
    operation: OPERATION,
    variant: 'classify-training-residuals',
    invocationCount: 1,
    bindings: [
      getWGSLKernelBinding('trendCode', views.trendCode),
      getWGSLKernelBinding('trendSummary', views.trendSummary),
      getWGSLKernelBinding('zeroCount', views.zeroCount),
      ...(views.affineCount ? [getWGSLKernelBinding('affineCount', views.affineCount)] : []),
      getWGSLKernelBinding('trendEvidence', views.trendEvidence, 'read_write')
    ],
    body: `let trainingCount = trendSummary[trendSummaryOffset + ${GPU_ORDINARY_LEAST_SQUARES_SUMMARY_ROW_COUNT}u];
var residualClass = ${SPATIAL_RESIDUALS}u;
if (trainingCount > 0.0) {
  if (f32(zeroCount[zeroCountOffset]) == trainingCount) {
    residualClass = ${EXACT_ZERO_RESIDUALS}u;
  }${
    views.affineCount
      ? ` else if (f32(affineCount[affineCountOffset]) == trainingCount) {
    residualClass = ${AFFINE_TREND_ROUNDOFF}u;
  }`
      : ''
  }
}
trendEvidence[trendEvidenceOffset] = trendCode[trendCodeOffset];
trendEvidence[trendEvidenceOffset + 1u] = residualClass;`
  });
}

/** Translate a single fitted variogram to GPULocalKriging's resident parameter layout. @internal */
export function createRegressionKrigingModelNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  covarianceModelCode: number,
  views: {
    /** [OLS code, residual classification], from createRegressionKrigingTrendEvidenceNode. */
    trendEvidence: GraphDataView<'uint32x2'>;
    empiricalOverflow: GraphDataView<'uint32'>;
    fitCode: GraphDataView<'uint32'>;
    fittedVariogram: GraphDataView<'float32x4'>;
    localParameters: GraphDataView<'float32'>;
    residualModelCode: GraphDataView<'uint32'>;
    approximation: GraphDataView<'uint32'>;
  }
) {
  const {trendFailure, variogramOverflow, invalidResidualModel} = GPU_REGRESSION_KRIGING_STATUS;
  return createWGSLKernelNode(graph, {
    id,
    operation: OPERATION,
    variant: 'adapt-residual-model',
    invocationCount: 1,
    bindings: [
      getWGSLKernelBinding('trendEvidence', views.trendEvidence),
      getWGSLKernelBinding('empiricalOverflow', views.empiricalOverflow),
      getWGSLKernelBinding('fitCode', views.fitCode),
      getWGSLKernelBinding('fittedVariogram', views.fittedVariogram),
      getWGSLKernelBinding('localParameters', views.localParameters, 'read_write'),
      getWGSLKernelBinding('outputCode', views.residualModelCode, 'read_write'),
      getWGSLKernelBinding('approximation', views.approximation, 'read_write')
    ],
    declarations: IS_FINITE_VALUE_WGSL,
    body: `// Match the single-structure layout of getGPULocalKrigingParameterValues.
// An unwritten/zero normalizer makes GPULocalKriging decline the solve on this frame.
localParameters[localParametersOffset] = 0.0;
localParameters[localParametersOffset + 1u] = 0.0;
localParameters[localParametersOffset + 2u] = 0.0;
localParameters[localParametersOffset + 3u] = 0.0;
localParameters[localParametersOffset + 4u] = f32(${covarianceModelCode}u);
localParameters[localParametersOffset + 5u] = 0.0;
localParameters[localParametersOffset + 6u] = 0.0;
localParameters[localParametersOffset + 7u] = 0.0;
outputCode[outputCodeOffset] = 0u;
approximation[approximationOffset] = 0u;
if (trendEvidence[trendEvidenceOffset] != 0u) {
  outputCode[outputCodeOffset] = ${trendFailure}u;
  return;
}
if (empiricalOverflow[empiricalOverflowOffset] != 0u) {
  outputCode[outputCodeOffset] = ${variogramOverflow}u;
  return;
}
let residualClass = trendEvidence[trendEvidenceOffset + 1u];
if (residualClass == ${EXACT_ZERO_RESIDUALS}u) { return; }
let fitStatus = fitCode[fitCodeOffset];
let nugget = fittedVariogram[fittedVariogramOffset];
let partialSill = fittedVariogram[fittedVariogramOffset + 1u];
let effectiveRange = fittedVariogram[fittedVariogramOffset + 2u];
let totalSill = nugget + partialSill;
// A normal positive normalizer keeps the spatial path distinct from the zero process
// even on devices that flush subnormals.
if ((fitStatus != 0u && fitStatus != 3u) ||
    !(nugget >= 0.0 && partialSill >= 0.0 && totalSill >= 1.17549435e-38 && effectiveRange > 0.0) ||
    !isFiniteValue(totalSill) || !isFiniteValue(effectiveRange)) {
  if (residualClass == ${AFFINE_TREND_ROUNDOFF}u) {
    approximation[approximationOffset] = 1u;
  } else {
    outputCode[outputCodeOffset] = ${invalidResidualModel}u;
  }
  return;
}
localParameters[localParametersOffset] = totalSill;
localParameters[localParametersOffset + 5u] = nugget;
localParameters[localParametersOffset + 6u] = partialSill;
localParameters[localParametersOffset + 7u] = effectiveRange;`
  });
}

/** Sum the two predictions and publish conditional variance and validity on every replay. @internal */
export function createRegressionKrigingPredictionNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  views: {
    /** [Trend prediction, exact sample response or NaN]. */
    trend: GraphDataView<'float32x2'>;
    kriging: GraphDataView<'float32x4'>;
    krigingCode: GraphDataView<'uint32'>;
    localParameters: GraphDataView<'float32'>;
    residualModelCode: GraphDataView<'uint32'>;
  },
  output: GPURegressionKrigingOutput
) {
  return createWGSLKernelNode(graph, {
    id,
    operation: OPERATION,
    variant: 'publish-prediction',
    invocationCount: views.trend.length,
    bindings: [
      getWGSLKernelBinding('trend', views.trend),
      getWGSLKernelBinding('kriging', views.kriging),
      getWGSLKernelBinding('krigingCode', views.krigingCode),
      getWGSLKernelBinding('localParameters', views.localParameters),
      getWGSLKernelBinding('residualModelCode', views.residualModelCode),
      getWGSLKernelBinding('predictionOut', output.values, 'read_write'),
      getWGSLKernelBinding('varianceOut', output.variance, 'read_write'),
      getWGSLKernelBinding('validityOut', output.validity, 'read_write')
    ],
    declarations: `${GET_NAN_WGSL}${IS_FINITE_VALUE_WGSL}`,
    body: `let missing = getNaN();
predictionOut[predictionOutOffset + index] = missing;
varianceOut[varianceOutOffset + index] = missing;
validityOut[validityOutOffset + index] = 0u;
let trendBase = trendOffset + 2u * index;
let trendValue = trend[trendBase];
if (residualModelCode[residualModelCodeOffset] != 0u || !isFiniteValue(trendValue)) { return; }
let exactResponse = trend[trendBase + 1u];
let hasExactResponse = isFiniteValue(exactResponse);
var prediction = select(trendValue, exactResponse, hasExactResponse);
var variance = 0.0;
if (localParameters[localParametersOffset] > 0.0) {
  if (krigingCode[krigingCodeOffset + index] != 0u) { return; }
  if (!hasExactResponse) {
    let krigingStart = krigingOffset + 4u * index;
    prediction += kriging[krigingStart];
    variance = kriging[krigingStart + 1u];
    if (!isFiniteValue(prediction) || !isFiniteValue(variance) || variance < 0.0) { return; }
  }
}
predictionOut[predictionOutOffset + index] = prediction;
varianceOut[varianceOutOffset + index] = variance;
validityOut[validityOutOffset + index] = 1u;`
  });
}
