// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ADDITION_ROUNDING_ERROR_WGSL} from '../../../analysis-core/kernels/addition-rounding-error-wgsl';
import {getWGSLFloatLiteral} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {GLOBAL_KRIGING_MAXIMUM_COORDINATE} from './global-kriging-parameters';

export const GPU_GLOBAL_KRIGING_STATUS = {
  success: 0,
  noUsableSamples: 1,
  invalidInput: 2,
  breakdown: 3,
  candidateOverflow: 4,
  residualVerificationFailed: 5,
  centeringPrecisionLoss: 6,
  observationErrorPrecisionLoss: 7,
  unusableMeanDenominator: 8,
  incompleteOrdinarySolve: 9,
  ordinaryPrecisionLoss: 10
} as const;

// Allow ordinary float32 rounding, but reject a lost part large at the observation's scale.
const MAXIMUM_RELATIVE_CENTERING_ERROR = 2 ** -20;

export const GLOBAL_KRIGING_CENTERING_WGSL = /* wgsl */ `
${ADDITION_ROUNDING_ERROR_WGSL}
fn losesObservationPrecision(observed: f32, negativeMean: f32, centered: f32) -> bool {
  // The bit check also covers a fully absorbed subnormal, where the correction may flush.
  let observedMagnitude = bitcast<u32>(observed) & 0x7fffffffu;
  let absorbed = observedMagnitude != 0u && bitcast<u32>(centered) == bitcast<u32>(negativeMean);
  let error = abs(getAdditionRoundingError(observed, negativeMean, centered));
  return absorbed || error > abs(observed) * ${getWGSLFloatLiteral(MAXIMUM_RELATIVE_CENTERING_ERROR)};
}`;

export function getPrepareKrigingRowsWGSL(hasMask: boolean, ordinary: boolean): string {
  const observationValue = ordinary
    ? 'let value = observation.x;'
    : `let negativeMean = -params[paramsOffset + 1u];
  let value = observation.x + negativeMean;`;
  const checkCentering = ordinary
    ? ''
    : ` else if (losesObservationPrecision(observation.x, negativeMean, value)) {
      state = ${GPU_GLOBAL_KRIGING_STATUS.centeringPrecisionLoss}u;
    }`;
  return /* wgsl */ `
let point = read_positions(index);
let observation = read_observations(index);
let included = ${hasMask ? 'mask[maskOffset + index] != 0u' : 'true'} &&
  isFiniteValue(point.x) && isFiniteValue(point.y) &&
  isFiniteValue(observation.x) && isFiniteValue(observation.y) && observation.y >= 0.0;
var state = 0u;
var centered = 0.0;
var variance = 1.0;
if (included && hasKrigingParameters()) {
  ${observationValue}
  let processVariance = params[paramsOffset + 5u] + params[paramsOffset + 6u];
  let diagonalValue = processVariance + observation.y;
  state = ${GPU_GLOBAL_KRIGING_STATUS.invalidInput}u;
  if (isFiniteValue(value) && isFiniteValue(diagonalValue) &&
      all(abs(point) <= vec2f(${getWGSLFloatLiteral(GLOBAL_KRIGING_MAXIMUM_COORDINATE)}))) {
    let errorBits = bitcast<u32>(observation.y);
    let positiveError = errorBits > 0u && errorBits < 0x80000000u;
    if (positiveError && bitcast<u32>(diagonalValue) == bitcast<u32>(processVariance)) {
      state = ${GPU_GLOBAL_KRIGING_STATUS.observationErrorPrecisionLoss}u;
    }${checkCentering} else {
      state = 1u;
      centered = value;
      variance = diagonalValue;
    }
  }
}
rowState[rowStateOffset + index] = state;
usable[usableOffset + index] = select(0u, 1u, state == 1u);
rightHandSide[rightHandSideOffset + index] = centered;
diagonal[diagonalOffset + index] = variance;`;
}

// Current neighbor-search ABI. The expanded radius is only a conservative candidate test.
// The original range in params controls the actual covariance and its exact zero outside support.
export const GLOBAL_KRIGING_SEARCH_PARAMETERS_WGSL = /* wgsl */ `
searchParameters[searchParametersOffset] = bounds[boundsOffset];
searchParameters[searchParametersOffset + 1u] = bounds[boundsOffset + 1u];
searchParameters[searchParametersOffset + 2u] = bounds[boundsOffset + 2u];
searchParameters[searchParametersOffset + 3u] = bounds[boundsOffset + 3u];
searchParameters[searchParametersOffset + 4u] = select(1.0, params[paramsOffset + 7u] * 1.0009765625, hasKrigingParameters());
searchParameters[searchParametersOffset + 5u] = 0.0;
searchParameters[searchParametersOffset + 6u] = 1.0;
searchParameters[searchParametersOffset + 7u] = 0.000001;
searchParameters[searchParametersOffset + 8u] = 1.0;
searchParameters[searchParametersOffset + 9u] = 0.0;
searchParameters[searchParametersOffset + 10u] = 0.0;
searchParameters[searchParametersOffset + 11u] = 0.0;`;

export const GLOBAL_KRIGING_ASSEMBLE_WGSL = /* wgsl */ `
fn visitLoadBalancedItem(row: u32, item: u32, lane: u32) {
  let begin = loadBalancedOffsets[loadBalancedOffsetsOffset + row];
  var column = row;
  var entry = diagonal[diagonalOffset + row];
  if (item != begin) {
    // There are row + 1 inserted diagonals up to and including this off-diagonal slot.
    column = neighbors[neighborsOffset + item - row - 1u];
    entry = 0.0;
    if (loadCovarianceParameters()) {
      entry = crossCovariance(read_positions(min(row, column)), read_positions(max(row, column)), 0u, 0u);
    }
  }
  columns[columnsOffset + item] = column;
  matrix[matrixOffset + item] = entry;
}`;

export const GLOBAL_KRIGING_CROSS_COVARIANCE_WGSL = /* wgsl */ `
fn visitLoadBalancedItem(row: u32, item: u32, lane: u32) {
  let column = neighbors[neighborsOffset + item];
  var entry = 0.0;
  if (loadCovarianceParameters()) {
    entry = crossCovariance(read_queries(row), read_positions(column), 0u, 0u);
  }
  crossValues[crossValuesOffset + item] = entry;
}`;
