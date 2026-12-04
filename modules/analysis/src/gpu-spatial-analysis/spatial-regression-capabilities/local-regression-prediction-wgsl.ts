// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import {ROUNDED_DIFFERENCE_WGSL} from '../../analysis-core/kernels/rounded-difference-wgsl';
import {
  getEquilibratedCholeskyWGSL,
  getLocalDistanceWGSL,
  getLocalKernelWeightWGSL
} from '../spatial-regression/local-weighted-least-squares-wgsl';
import {getCholeskyWGSL} from '../spatial-regression/spatial-regression-solve';
import {GPU_GEOGRAPHICALLY_WEIGHTED_REGRESSION_ADAPTIVE_BANDWIDTH_FACTOR} from '../spatial-regression/geographically-weighted-regression-parameters';
import {
  getGTWRWeightWGSL,
  GPU_GTWR_MAXIMUM_NEIGHBOR_COUNT,
  GTWR_FINISH_ADAPTIVE_BANDWIDTH_WGSL,
  GTWR_INITIALIZE_ADAPTIVE_DISTANCES_WGSL,
  GTWR_INSERT_ADAPTIVE_DISTANCE_WGSL
} from '../spatial-regression/gtwr-bandwidth-search';
import {
  GET_NAN_WGSL,
  IS_FINITE_BITS_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import type {GTWRPredictionOptions} from './local-regression-prediction-parameters';

type PredictionKernelOptions = {
  trainingRowCount: number;
  trainingStride: number;
  predictorCount: number;
  sphereRadius: number | null;
  gaussianCutoff: number | null;
  isMultiscale: boolean;
  spatiotemporal?: Pick<GTWRPredictionOptions, 'adaptive' | 'kernel'>;
  maximumNeighborCount: number;
};

export function getLocalRegressionPredictionWGSL(options: PredictionKernelOptions) {
  const {
    trainingRowCount,
    trainingStride,
    predictorCount,
    sphereRadius,
    gaussianCutoff,
    isMultiscale,
    spatiotemporal,
    maximumNeighborCount
  } = options;
  const coefficientCount = predictorCount + 1;
  const positionType = spatiotemporal ? 'vec3f' : 'vec2f';
  return `${GET_NAN_WGSL}
${IS_FINITE_VALUE_WGSL}
${
  spatiotemporal
    ? `${IS_FINITE_BITS_WGSL}\n${getGTWRWeightWGSL(gaussianCutoff)}`
    : `${getLocalDistanceWGSL(sphereRadius)}
${getLocalKernelWeightWGSL(gaussianCutoff)}
// The common Gaussian factor at the nearest eligible row cancels from all local solves.
// Factor the squared-distance difference so nearby large distances do not cancel.
fn predictionWeight(distance: f32, bandwidth: f32, nearestDistance: f32, isBisquare: bool) -> f32 {
  if (isBisquare) { return getLocalKernelWeight(distance, bandwidth, true); }
  ${gaussianCutoff === null ? '' : 'if (distance > GAUSSIAN_CUTOFF * bandwidth) { return 0.0; }'}
  if (distance == nearestDistance) { return 1.0; }
  let difference = (distance - nearestDistance) / bandwidth;
  let halfSum = 0.5 * (distance / bandwidth) + 0.5 * (nearestDistance / bandwidth);
  return exp(-difference * halfSum);
}
`
}
const TRAINING_ROW_COUNT = ${trainingRowCount}u;
const PREDICTOR_COUNT = ${predictorCount}u;
const COEFFICIENT_COUNT = ${coefficientCount}u;
const TRAINING_STRIDE = ${trainingStride}u;
const MISSING_ROW = 0xffffffffu;
fn trainingBase(row: u32) -> u32 {
  return trainingOffset + row * TRAINING_STRIDE;
}
fn trainingPosition(base: u32) -> ${positionType} {
  return ${positionType}(training[base + 1u], training[base + 2u]${spatiotemporal ? ', training[base + TRAINING_STRIDE - 1u]' : ''});
}
fn trainingPredictor(base: u32, column: u32) -> f32 {
  if (column == 0u) { return 1.0; }
  return training[base + 2u + column];
}
fn queryPredictor(query: u32, column: u32) -> f32 {
  if (column == 0u) { return 1.0; }
  return queryPredictors[queryPredictorsOffset + query * PREDICTOR_COUNT + column - 1u];
}
fn queryPosition(query: u32) -> ${positionType} {
  return ${positionType}(queryPositions[queryPositionsOffset + 2u * query], queryPositions[queryPositionsOffset + 2u * query + 1u]${spatiotemporal ? ', queryTimes[queryTimesOffset + query]' : ''});
}
fn queryIsValid(query: u32, position: ${positionType}) -> bool {
  if (!isFiniteValue(position.x) || !isFiniteValue(position.y)${sphereRadius === null ? '' : ' || abs(position.y) > 90.0'}${spatiotemporal ? ' || !isFiniteValue(position.z)' : ''}) {
    return false;
  }
  for (var column = 1u; column < COEFFICIENT_COUNT; column++) {
    if (!isFiniteValue(queryPredictor(query, column))) { return false; }
  }
  return true;
}
${isMultiscale ? MULTISCALE_PREDICTION_WGSL : getSingleScalePredictionWGSL(predictorCount, maximumNeighborCount, spatiotemporal, gaussianCutoff)}`;
}

function getGWRAdaptivePredictionBandwidthWGSL(maximumNeighborCount: number) {
  return `const MAXIMUM_NEIGHBORS = ${maximumNeighborCount}u;
fn adaptiveBandwidth(origin: vec2f, selected: f32) -> f32 {
  if (selected < 2.0 || selected > f32(MAXIMUM_NEIGHBORS)) { return 0.0; }
  let count = u32(floor(selected + 0.5));
  let missingDistance = bitcast<f32>(0x7f7fffffu);
  var nearest: array<f32, MAXIMUM_NEIGHBORS>;
  for (var slot = 0u; slot < count; slot++) { nearest[slot] = missingDistance; }
  for (var row = 0u; row < TRAINING_ROW_COUNT; row++) {
    let base = trainingBase(row);
    if (training[base] == 0.0) { continue; }
    let distance = getDistance(origin, trainingPosition(base));
    if (!isFiniteValue(distance) || !(distance < nearest[count - 1u])) { continue; }
    var slot = count - 1u;
    loop {
      if (slot == 0u || nearest[slot - 1u] <= distance) { break; }
      nearest[slot] = nearest[slot - 1u];
      slot -= 1u;
    }
    nearest[slot] = distance;
  }
  let distance = nearest[count - 1u];
  if (distance == missingDistance) { return 0.0; }
  return distance * ${GPU_GEOGRAPHICALLY_WEIGHTED_REGRESSION_ADAPTIVE_BANDWIDTH_FACTOR};
}`;
}

function getGTWRAdaptivePredictionBandwidthWGSL() {
  return `const MAXIMUM_NEIGHBORS = ${GPU_GTWR_MAXIMUM_NEIGHBOR_COUNT}u;
fn adaptiveBandwidth(origin: vec3f, selected: f32, timeScale: f32) -> GTWRDistance {
  if (selected < 1.0 || selected > f32(MAXIMUM_NEIGHBORS) || selected != round(selected)) {
    return GTWRDistance(0.0, 0i);
  }
  let count = u32(selected);
  ${GTWR_INITIALIZE_ADAPTIVE_DISTANCES_WGSL}
  var included = 0u;
  for (var row = 0u; row < TRAINING_ROW_COUNT; row++) {
    let base = trainingBase(row);
    if (training[base] == 0.0) { continue; }
    included++;
    let distance = getGTWRDistance(origin, trainingPosition(base), timeScale);
    ${GTWR_INSERT_ADAPTIVE_DISTANCE_WGSL}
  }
  if (included < count) { return GTWRDistance(0.0, 0i); }
  ${GTWR_FINISH_ADAPTIVE_BANDWIDTH_WGSL}
}`;
}

function getGTWRGaussianPredictionWeightWGSL(gaussianCutoff: number | null) {
  return /* wgsl */ `
fn gtwrGaussianPredictionWeight(distance: GTWRDistance, bandwidth: GTWRDistance,
  nearestDistance: GTWRDistance, runtimeZero: u32) -> f32 {
  if (distance.value == 0.0) { return 1.0; }
  let distanceParts = frexp(distance.value);
  let bandwidthParts = frexp(bandwidth.value);
  let distanceExponent = distanceParts.exp + distance.exponent;
  let bandwidthExponent = bandwidthParts.exp + bandwidth.exponent;
  ${
    gaussianCutoff === null
      ? ''
      : `// Compare support in exponent/mantissa form without overflowing cutoff * bandwidth.
  let cutoff = getGTWRFixedBandwidth(GAUSSIAN_CUTOFF);
  let cutoffParts = frexp(cutoff.value);
  let support = frexp(cutoffParts.fract * bandwidthParts.fract);
  let supportExponent = support.exp + cutoffParts.exp + cutoff.exponent + bandwidthExponent;
  if (distanceExponent > supportExponent ||
    (distanceExponent == supportExponent && distanceParts.fract > support.fract)) { return 0.0; }`
  }
  // Remove the common nearest-row exponent from the weights. Factor (d² - nearest²)
  // in the distance's significand units so the subtraction and the ratios cannot overflow.
  var nearestSignificand = 0.0;
  if (nearestDistance.value > 0.0) {
    let nearestParts = frexp(nearestDistance.value);
    nearestSignificand = ldexp(nearestParts.fract,
      nearestParts.exp + nearestDistance.exponent - distanceExponent);
  }
  let difference = getRoundedDifference(distanceParts.fract, nearestSignificand, runtimeZero);
  if (!(difference > 0.0)) { return 1.0; }
  let halfSum = 0.5 * distanceParts.fract + 0.5 * nearestSignificand;
  let magnitude = frexp(difference * halfSum / (bandwidthParts.fract * bandwidthParts.fract));
  let power = magnitude.exp + 2i * (distanceExponent - bandwidthExponent);
  if (power > 8i) { return 0.0; }
  if (power < -126i) { return 1.0; }
  return exp(-ldexp(magnitude.fract, power));
}`;
}

function getSingleScalePredictionWGSL(
  predictorCount: number,
  maximumNeighborCount: number,
  spatiotemporal: PredictionKernelOptions['spatiotemporal'],
  gaussianCutoff: number | null
) {
  const origin = spatiotemporal ? 'origin: vec3f, timeScale: f32' : 'origin: vec2f';
  const distance = spatiotemporal
    ? 'getGTWRDistance(origin, trainingPosition(base), timeScale)'
    : 'getDistance(origin, trainingPosition(base))';
  const isGTWRGaussian = spatiotemporal && spatiotemporal.kernel !== 'bisquare';
  const weight = spatiotemporal
    ? isGTWRGaussian
      ? 'gtwrGaussianPredictionWeight(distance, bandwidth, nearestDistance, runtimeZero)'
      : 'getGTWRKernelWeight(distance, bandwidth, true)'
    : 'predictionWeight(distance, bandwidth, nearestDistance, kernel == 1.0)';
  const skipInvalidDistance = spatiotemporal ? '' : 'if (!isFiniteValue(distance)) { continue; }';
  const shiftedResponse = spatiotemporal
    ? 'getRoundedDifference(training[base + responseIndex], anchorResponse, runtimeZero)'
    : '(training[base + responseIndex] - anchorResponse)';
  return `${getCholeskyWGSL(predictorCount)}
${getEquilibratedCholeskyWGSL(predictorCount)}
${spatiotemporal ? `${ADDITION_ROUNDING_ERROR_WGSL}\n${ROUNDED_DIFFERENCE_WGSL}` : ''}
${isGTWRGaussian ? getGTWRGaussianPredictionWeightWGSL(gaussianCutoff) : ''}
${
  spatiotemporal
    ? spatiotemporal.adaptive
      ? getGTWRAdaptivePredictionBandwidthWGSL()
      : ''
    : getGWRAdaptivePredictionBandwidthWGSL(maximumNeighborCount)
}
// Anchor the centered design at the closest eligible row.
fn closestTrainingRow(${origin}) -> u32 {
  var nearestRow = MISSING_ROW;
  var nearestDistance = ${spatiotemporal ? 'GTWRDistance(3.402823466e+38, GTWR_EXTENDED_DISTANCE_EXPONENT)' : 'bitcast<f32>(0x7f7fffffu)'};
  for (var row = 0u; row < TRAINING_ROW_COUNT; row++) {
    let base = trainingBase(row);
    if (training[base] == 0.0) { continue; }
    let distance = ${distance};
    if (${spatiotemporal ? 'gtwrDistanceLess(distance, nearestDistance)' : 'isFiniteValue(distance) && (nearestRow == MISSING_ROW || distance < nearestDistance)'}) {
      nearestRow = row;
      nearestDistance = distance;
    }
  }
  return nearestRow;
}

fn predict(query: u32, origin: ${spatiotemporal ? 'vec3f' : 'vec2f'}) -> f32 {
  ${
    spatiotemporal
      ? `let selected = parameters[parametersOffset];
  let timeScale = parameters[parametersOffset + 1u];
  if (!isFiniteBits(selected) || !isFiniteBits(timeScale) || bitcast<u32>(timeScale) > 0x80000000u) {
    return getNaN();
  }
  let bandwidth = ${spatiotemporal.adaptive ? 'adaptiveBandwidth(origin, selected, timeScale)' : 'getGTWRFixedBandwidth(selected)'};
  if (!isValidGTWRBandwidth(bandwidth)) { return getNaN(); }`
      : `
  let selected = bandwidths[bandwidthsOffset + 1u];
  let kernel = parameters[parametersOffset];
  let bandwidthMode = parameters[parametersOffset + 1u];
  if (!(selected > 0.0) || !isFiniteValue(selected) || !isFiniteValue(kernel) || !isFiniteValue(bandwidthMode) ||
      (kernel != 0.0 && kernel != 1.0) || (bandwidthMode != 0.0 && bandwidthMode != 1.0)) {
    return getNaN();
  }
  var bandwidth = selected;
  if (bandwidthMode == 1.0) { bandwidth = adaptiveBandwidth(origin, selected); }
  if (!(bandwidth > 0.0) || !isFiniteValue(bandwidth)) { return getNaN(); }`
  }
  let nearest = closestTrainingRow(${spatiotemporal ? 'origin, timeScale' : 'origin'});
  if (nearest == MISSING_ROW) { return getNaN(); }
  let anchor = trainingBase(nearest);
  ${
    spatiotemporal
      ? `// A valid bandwidth request is positive. Its runtime sign bit pins rounded differences.
  let runtimeZero = bitcast<u32>(selected) & 0x80000000u;
  ${isGTWRGaussian ? 'let nearestDistance = getGTWRDistance(origin, trainingPosition(anchor), timeScale);' : ''}`
      : 'let nearestDistance = getDistance(origin, trainingPosition(anchor));'
  }
  let responseIndex = 3u + PREDICTOR_COUNT;
  ${
    spatiotemporal
      ? `// Keep small response endpoints when the closest row happens to have a large response.
  var responseMinimum = bitcast<f32>(0x7f7fffffu);
  var responseMaximum = -responseMinimum;
  for (var row = 0u; row < TRAINING_ROW_COUNT; row++) {
    let base = trainingBase(row);
    if (training[base] == 0.0) { continue; }
    let distance = ${distance};
    if (!(${weight} > 0.0)) { continue; }
    let observed = training[base + responseIndex];
    responseMinimum = min(responseMinimum, observed);
    responseMaximum = max(responseMaximum, observed);
  }
  if (responseMinimum > responseMaximum) { return getNaN(); }
  let closeResponses = (responseMinimum > 0.0 && responseMinimum >= responseMaximum * 0.5)
    || (responseMaximum < 0.0 && responseMinimum * 0.5 >= responseMaximum);
  let anchorResponse = select(max(responseMinimum, min(0.0, responseMaximum)),
    responseMinimum * 0.5 + responseMaximum * 0.5, closeResponses);`
      : 'let anchorResponse = training[anchor + responseIndex];'
  }
  var predictorMean: array<f32, PREDICTOR_COUNT>;
  var responseMean = 0.0;
  var weightSum = 0.0;
  var sampleCount = 0u;
  for (var row = 0u; row < TRAINING_ROW_COUNT; row++) {
    let base = trainingBase(row);
    if (training[base] == 0.0) { continue; }
    let distance = ${distance};
    ${skipInvalidDistance}
    let weight = ${weight};
    if (!(weight > 0.0)) { continue; }
    weightSum += weight;
    sampleCount += 1u;
    responseMean += weight * ${shiftedResponse};
    for (var column = 0u; column < PREDICTOR_COUNT; column++) {
      predictorMean[column] += weight * (training[base + 3u + column] - training[anchor + 3u + column]);
    }
  }
  if (sampleCount < COEFFICIENT_COUNT || !(weightSum > 0.0)) { return getNaN(); }
  responseMean /= weightSum;
  for (var column = 0u; column < PREDICTOR_COUNT; column++) { predictorMean[column] /= weightSum; }
  var matrix: array<f32, ${predictorCount * predictorCount}>;
  var rightHandSide: array<f32, PREDICTOR_COUNT>;
  var design: array<f32, PREDICTOR_COUNT>;
  ${spatiotemporal ? `var matrixCompensation: array<f32, ${predictorCount * predictorCount}>;` : ''}
  for (var row = 0u; row < TRAINING_ROW_COUNT; row++) {
    let base = trainingBase(row);
    if (training[base] == 0.0) { continue; }
    let distance = ${distance};
    ${skipInvalidDistance}
    let weight = ${weight};
    if (!(weight > 0.0)) { continue; }
    let response = ${shiftedResponse} - responseMean;
    for (var column = 0u; column < PREDICTOR_COUNT; column++) {
      design[column] = (training[base + 3u + column] - training[anchor + 3u + column]) - predictorMean[column];
    }
    for (var first = 0u; first < PREDICTOR_COUNT; first++) {
      let weighted = weight * design[first];
      rightHandSide[first] += weighted * response;
      for (var second = 0u; second <= first; second++) {
        ${
          spatiotemporal
            ? `let entry = first * PREDICTOR_COUNT + second;
        let term = weighted * design[second];
        let next = matrix[entry] + term;
        matrixCompensation[entry] += getAdditionRoundingError(matrix[entry], term, next);
        matrix[entry] = next;`
            : 'matrix[first * PREDICTOR_COUNT + second] += weighted * design[second];'
        }
      }
    }
  }
  ${
    spatiotemporal
      ? `// Restore rounding losses before equilibration so a false pivot cannot come from the
  // accumulated rounding bias of up to 4096 float32 products.
  for (var entry = 0u; entry < ${predictorCount * predictorCount}u; entry++) {
    matrix[entry] += matrixCompensation[entry];
  }`
      : ''
  }
  var scale: array<f32, PREDICTOR_COUNT>;
  if (!factorEquilibrated_${predictorCount}(&matrix, &scale)) { return getNaN(); }
  solveEquilibrated_${predictorCount}(&matrix, &scale, &rightHandSide);
  var prediction = ${spatiotemporal ? '0.0' : 'responseMean'};
  for (var column = 0u; column < PREDICTOR_COUNT; column++) {
    prediction += ((queryPredictor(query, column + 1u) - training[anchor + 3u + column]) - predictorMean[column]) * rightHandSide[column];
  }
  return anchorResponse + ${spatiotemporal ? 'getRoundedDifference(responseMean, -prediction, runtimeZero)' : 'prediction'};
}`;
}

const MULTISCALE_PREDICTION_WGSL = /* wgsl */ `
fn predict(query: u32, origin: vec2f) -> f32 {
  var nearestDistance: array<f32, COEFFICIENT_COUNT>;
  var numerator: array<f32, COEFFICIENT_COUNT>;
  var denominator: array<f32, COEFFICIENT_COUNT>;
  for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
    let bandwidth = bandwidths[bandwidthsOffset + column];
    if (!(bandwidth > 0.0) || !isFiniteValue(bandwidth)) { return getNaN(); }
    nearestDistance[column] = bitcast<f32>(0x7f7fffffu);
  }
  for (var row = 0u; row < TRAINING_ROW_COUNT; row++) {
    let base = trainingBase(row);
    let rowCode = training[base];
    if (rowCode == 1.0) { continue; }
    if (rowCode != 0.0 && rowCode != 3.0) { return getNaN(); }
    let distance = getDistance(origin, trainingPosition(base));
    if (!isFiniteValue(distance)) { continue; }
    for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
      // A zero design value contributes to neither moment and cannot anchor this component.
      if (trainingPredictor(base, column) != 0.0) {
        nearestDistance[column] = min(nearestDistance[column], distance);
      }
    }
  }
  for (var row = 0u; row < TRAINING_ROW_COUNT; row++) {
    let base = trainingBase(row);
    let rowCode = training[base];
    if (rowCode == 1.0) { continue; } // Excluded training row.
    let distance = getDistance(origin, trainingPosition(base));
    if (!isFiniteValue(distance)) { continue; }
    for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
      let bandwidth = bandwidths[bandwidthsOffset + column];
      let value = trainingPredictor(base, column);
      if (value == 0.0) { continue; }
      let weight = predictionWeight(distance, bandwidth, nearestDistance[column], IS_BISQUARE);
      if (!(weight > 0.0)) { continue; }
      let partialResponse = training[base + 3u + PREDICTOR_COUNT + column];
      numerator[column] += weight * value * partialResponse;
      denominator[column] += weight * value * value;
    }
  }
  var prediction = 0.0;
  for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
    if (!(denominator[column] > 0.0) || !isFiniteValue(denominator[column])) { return getNaN(); }
    prediction += queryPredictor(query, column) * (numerator[column] / denominator[column]);
  }
  return prediction;
}
`;
