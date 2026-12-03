// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getEquilibratedCholeskyWGSL,
  getLocalDistanceWGSL,
  getLocalKernelWeightWGSL
} from '../spatial-regression/local-weighted-least-squares-wgsl';
import {getCholeskyWGSL} from '../spatial-regression/spatial-regression-solve';
import {GPU_GEOGRAPHICALLY_WEIGHTED_REGRESSION_ADAPTIVE_BANDWIDTH_FACTOR} from '../spatial-regression/geographically-weighted-regression-parameters';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';

type PredictionKernelOptions = {
  trainingRowCount: number;
  predictorCount: number;
  sphereRadius: number | null;
  gaussianCutoff: number | null;
  isMultiscale: boolean;
  maximumNeighborCount: number;
};

export function getLocalRegressionPredictionWGSL(options: PredictionKernelOptions) {
  const {
    trainingRowCount,
    predictorCount,
    sphereRadius,
    gaussianCutoff,
    isMultiscale,
    maximumNeighborCount
  } = options;
  const coefficientCount = predictorCount + 1;
  const width = 3 + predictorCount + (isMultiscale ? coefficientCount : 1);
  return `${GET_NAN_WGSL}
${IS_FINITE_VALUE_WGSL}
${getLocalDistanceWGSL(sphereRadius)}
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
const TRAINING_ROW_COUNT = ${trainingRowCount}u;
const PREDICTOR_COUNT = ${predictorCount}u;
const COEFFICIENT_COUNT = ${coefficientCount}u;
const TRAINING_STRIDE = ${width}u;
const MISSING_ROW = 0xffffffffu;
fn trainingBase(row: u32) -> u32 {
  return trainingOffset + row * TRAINING_STRIDE;
}
fn trainingPosition(base: u32) -> vec2f {
  return vec2f(training[base + 1u], training[base + 2u]);
}
${
  isMultiscale
    ? ''
    : `// The closest training row supplies the largest Gaussian log-weight.
fn closestTrainingRow(origin: vec2f) -> u32 {
  var nearestRow = MISSING_ROW;
  var nearestDistance = bitcast<f32>(0x7f7fffffu);
  for (var row = 0u; row < TRAINING_ROW_COUNT; row++) {
    let base = trainingBase(row);
    if (training[base] == 0.0) { continue; }
    let distance = getDistance(origin, trainingPosition(base));
    if (isFiniteValue(distance) && (nearestRow == MISSING_ROW || distance < nearestDistance)) {
      nearestRow = row;
      nearestDistance = distance;
    }
  }
  return nearestRow;
}`
}
fn trainingPredictor(base: u32, column: u32) -> f32 {
  if (column == 0u) { return 1.0; }
  return training[base + 2u + column];
}
fn queryPredictor(query: u32, column: u32) -> f32 {
  if (column == 0u) { return 1.0; }
  return queryPredictors[queryPredictorsOffset + query * PREDICTOR_COUNT + column - 1u];
}
fn queryPosition(query: u32) -> vec2f {
  return vec2f(queryPositions[queryPositionsOffset + 2u * query], queryPositions[queryPositionsOffset + 2u * query + 1u]);
}
fn queryIsValid(query: u32, position: vec2f) -> bool {
  if (!isFiniteValue(position.x) || !isFiniteValue(position.y)${sphereRadius === null ? '' : ' || abs(position.y) > 90.0'}) {
    return false;
  }
  for (var column = 1u; column < COEFFICIENT_COUNT; column++) {
    if (!isFiniteValue(queryPredictor(query, column))) { return false; }
  }
  return true;
}
${isMultiscale ? MULTISCALE_PREDICTION_WGSL : getSingleScalePredictionWGSL(predictorCount, maximumNeighborCount)}`;
}

function getSingleScalePredictionWGSL(predictorCount: number, maximumNeighborCount: number) {
  return `${getCholeskyWGSL(predictorCount)}
${getEquilibratedCholeskyWGSL(predictorCount)}
const MAXIMUM_NEIGHBORS = ${maximumNeighborCount}u;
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
}

fn predict(query: u32, origin: vec2f) -> f32 {
  let selected = bandwidths[bandwidthsOffset + 1u];
  let kernel = parameters[parametersOffset];
  let bandwidthMode = parameters[parametersOffset + 1u];
  if (!(selected > 0.0) || !isFiniteValue(selected) || !isFiniteValue(kernel) || !isFiniteValue(bandwidthMode) ||
      (kernel != 0.0 && kernel != 1.0) || (bandwidthMode != 0.0 && bandwidthMode != 1.0)) {
    return getNaN();
  }
  var bandwidth = selected;
  if (bandwidthMode == 1.0) { bandwidth = adaptiveBandwidth(origin, selected); }
  if (!(bandwidth > 0.0) || !isFiniteValue(bandwidth)) { return getNaN(); }
  let nearest = closestTrainingRow(origin);
  if (nearest == MISSING_ROW) { return getNaN(); }
  let anchor = trainingBase(nearest);
  let nearestDistance = getDistance(origin, trainingPosition(anchor));
  let responseIndex = 3u + PREDICTOR_COUNT;
  let anchorResponse = training[anchor + responseIndex];
  var predictorMean: array<f32, PREDICTOR_COUNT>;
  var responseMean = 0.0;
  var weightSum = 0.0;
  var sampleCount = 0u;
  for (var row = 0u; row < TRAINING_ROW_COUNT; row++) {
    let base = trainingBase(row);
    if (training[base] == 0.0) { continue; }
    let distance = getDistance(origin, trainingPosition(base));
    if (!isFiniteValue(distance)) { continue; }
    let weight = predictionWeight(distance, bandwidth, nearestDistance, kernel == 1.0);
    if (!(weight > 0.0)) { continue; }
    weightSum += weight;
    sampleCount += 1u;
    responseMean += weight * (training[base + responseIndex] - anchorResponse);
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
  for (var row = 0u; row < TRAINING_ROW_COUNT; row++) {
    let base = trainingBase(row);
    if (training[base] == 0.0) { continue; }
    let distance = getDistance(origin, trainingPosition(base));
    if (!isFiniteValue(distance)) { continue; }
    let weight = predictionWeight(distance, bandwidth, nearestDistance, kernel == 1.0);
    if (!(weight > 0.0)) { continue; }
    let response = (training[base + responseIndex] - anchorResponse) - responseMean;
    for (var column = 0u; column < PREDICTOR_COUNT; column++) {
      design[column] = (training[base + 3u + column] - training[anchor + 3u + column]) - predictorMean[column];
    }
    for (var first = 0u; first < PREDICTOR_COUNT; first++) {
      let weighted = weight * design[first];
      rightHandSide[first] += weighted * response;
      for (var second = 0u; second <= first; second++) {
        matrix[first * PREDICTOR_COUNT + second] += weighted * design[second];
      }
    }
  }
  var scale: array<f32, PREDICTOR_COUNT>;
  if (!factorEquilibrated_${predictorCount}(&matrix, &scale)) { return getNaN(); }
  solveEquilibrated_${predictorCount}(&matrix, &scale, &rightHandSide);
  var prediction = responseMean;
  for (var column = 0u; column < PREDICTOR_COUNT; column++) {
    prediction += ((queryPredictor(query, column + 1u) - training[anchor + 3u + column]) - predictorMean[column]) * rightHandSide[column];
  }
  return anchorResponse + prediction;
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
