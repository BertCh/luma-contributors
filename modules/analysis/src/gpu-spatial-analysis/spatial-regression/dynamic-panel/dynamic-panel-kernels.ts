// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getDenseLUWGSL} from '../../../analysis-core/kernels/dense-solve-wgsl';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {getWGSLFloatLiteral} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  DYNAMIC_PANEL_GPU_MAXIMUM_INPUT_MAGNITUDE,
  DYNAMIC_PANEL_GPU_MINIMUM_COLUMN_NORM,
  DYNAMIC_PANEL_MINIMUM_PIVOT_RATIO,
  DYNAMIC_PANEL_STATUS
} from './dynamic-panel-parameters';

export function getDynamicPanelAssemblyWGSL(
  entityCount: number,
  predictorCount: number,
  instrumentCount: number,
  edgeCapacity: number
) {
  const responseColumn = instrumentCount + predictorCount + 2;
  const statusColumn = responseColumn + 1;
  const status = DYNAMIC_PANEL_STATUS;
  return /* wgsl */ `
const ENTITY_COUNT: u32 = ${entityCount}u;
const EQUATION_STRIDE: u32 = ${statusColumn + 1}u;
const MAXIMUM_INPUT_MAGNITUDE: f32 = ${getWGSLFloatLiteral(DYNAMIC_PANEL_GPU_MAXIMUM_INPUT_MAGNITUDE)};

fn inputStatus(word: u32) -> u32 {
  let magnitude = word & 0x7fffffffu;
  if (magnitude >= 0x7f800000u) { return ${status.INVALID_INPUT}u; }
  if (magnitude > bitcast<u32>(MAXIMUM_INPUT_MAGNITUDE)) { return ${status.NUMERICAL_FAILURE}u; }
  return ${status.OK}u;
}

fn pairStatus(first: u32, second: u32) -> u32 {
  let firstStatus = inputStatus(first);
  let secondStatus = inputStatus(second);
  if (firstStatus == ${status.INVALID_INPUT}u || secondStatus == ${status.INVALID_INPUT}u) {
    return ${status.INVALID_INPUT}u;
  }
  return max(firstStatus, secondStatus);
}

fn assembleEquation(equation: u32, destination: u32) -> u32 {
  let entity = equation % ENTITY_COUNT;
  let periodRow = equation + 2u * ENTITY_COUNT;
  let begin = offsets[offsetsOffset + entity];
  let end = offsets[offsetsOffset + entity + 1u];
  let retained = offsets[offsetsOffset + ENTITY_COUNT];
  if (offsets[offsetsOffset] != 0u || begin > end || end > retained ||
      retained > ${edgeCapacity}u) { return ${status.INVALID_INPUT}u; }

  let current = response[responseOffset + periodRow];
  let previous = response[responseOffset + periodRow - ENTITY_COUNT];
  let earliest = response[responseOffset + periodRow - 2u * ENTITY_COUNT];
  let responseStatus = pairStatus(current, previous);
  if (responseStatus != 0u) { return responseStatus; }
  let earliestStatus = inputStatus(earliest);
  if (earliestStatus != 0u) { return earliestStatus; }

  // At the caps this sum is at most 2^11 * 2^16 * 2^17 = 2^44 in magnitude.
  var spatialDifference = 0.0;
  ${edgeCapacity === 0 ? '' : /* wgsl */ `
  var previousNeighbor = ENTITY_COUNT;
  for (var edge = begin; edge < end; edge++) {
    let neighbor = neighbors[neighborsOffset + edge];
    let weightWord = weights[weightsOffset + edge];
    if (neighbor >= ENTITY_COUNT || neighbor == entity ||
        (edge > begin && neighbor <= previousNeighbor)) { return ${status.INVALID_INPUT}u; }
    let weightStatus = inputStatus(weightWord);
    if (weightStatus != 0u) { return weightStatus; }
    if (weightWord > 0x80000000u) { return ${status.INVALID_INPUT}u; }
    let weight = bitcast<f32>(weightWord);
    let neighborRow = periodRow - entity + neighbor;
    let neighborCurrent = response[responseOffset + neighborRow];
    let neighborPrevious = response[responseOffset + neighborRow - ENTITY_COUNT];
    let neighborStatus = pairStatus(neighborCurrent, neighborPrevious);
    if (neighborStatus != 0u) { return neighborStatus; }
    spatialDifference += weight * (bitcast<f32>(neighborCurrent) - bitcast<f32>(neighborPrevious));
    previousNeighbor = neighbor;
  }`}
  equations[destination + ${instrumentCount}u] = bitcast<f32>(previous) - bitcast<f32>(earliest);
  equations[destination + ${instrumentCount + 1}u] = spatialDifference;
  equations[destination + ${responseColumn}u] = bitcast<f32>(current) - bitcast<f32>(previous);
  ${predictorCount === 0 ? '' : /* wgsl */ `
  for (var predictor = 0u; predictor < ${predictorCount}u; predictor++) {
    let source = predictorsOffset + periodRow * ${predictorCount}u + predictor;
    let currentPredictor = predictors[source];
    let previousPredictor = predictors[source - ENTITY_COUNT * ${predictorCount}u];
    let predictorStatus = pairStatus(currentPredictor, previousPredictor);
    if (predictorStatus != 0u) { return predictorStatus; }
    equations[destination + ${instrumentCount + 2}u + predictor] =
      bitcast<f32>(currentPredictor) - bitcast<f32>(previousPredictor);
  }`}
  for (var instrument = 0u; instrument < ${instrumentCount}u; instrument++) {
    let word = instruments[instrumentsOffset + periodRow * ${instrumentCount}u + instrument];
    let instrumentStatus = inputStatus(word);
    if (instrumentStatus != 0u) { return instrumentStatus; }
    equations[destination + instrument] = bitcast<f32>(word);
  }
  return ${status.OK}u;
}

fn recordEquation(equation: u32) {
  let destination = equationsOffset + equation * EQUATION_STRIDE;
  let equationStatus = assembleEquation(equation, destination);
  equations[destination + ${statusColumn}u] = f32(equationStatus);
}
`;
}

export function getDynamicPanelFitWGSL(
  coefficientCount: number,
  instrumentCount: number,
  equationCount: number,
  hasWeightsLoss: boolean
) {
  const responseColumn = instrumentCount + coefficientCount;
  const statusColumn = responseColumn + 1;
  const status = DYNAMIC_PANEL_STATUS;
  const coefficientOrder = Array.from({length: coefficientCount}, (_, index) => `${index}u`).join(', ');
  return /* wgsl */ `
${GET_NAN_WGSL}
const COEFFICIENT_COUNT: u32 = ${coefficientCount}u;
const EQUATION_COUNT: u32 = ${equationCount}u;

fn publishFit() {
  for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
    coefficients[coefficientsOffset + column] = getNaN();
  }
  validity[validityOffset] = 0u;
  rowCount[rowCountOffset] = 0u;
  ${hasWeightsLoss ? /* wgsl */ `
  if (weightsLoss[weightsLossOffset] != 0u) {
    code[codeOffset] = ${status.INPUT_INCOMPLETE}u;
    return;
  }` : ''}
  ${equationCount === 0 ? /* wgsl */ `
  code[codeOffset] = ${status.INSUFFICIENT_PERIODS}u;
  ` : /* wgsl */ `
  code[codeOffset] = fitEquations();
  `}
}
${equationCount === 0 ? '' : /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${getDenseLUWGSL(coefficientCount)}

const INSTRUMENT_COUNT: u32 = ${instrumentCount}u;
const RESPONSE_COLUMN: u32 = ${responseColumn}u;
const STATUS_COLUMN: u32 = ${statusColumn}u;
const EQUATION_STRIDE: u32 = ${statusColumn + 1}u;
const MINIMUM_PIVOT_RATIO: f32 = ${getWGSLFloatLiteral(DYNAMIC_PANEL_MINIMUM_PIVOT_RATIO)};
const MINIMUM_COLUMN_NORM: f32 = ${getWGSLFloatLiteral(DYNAMIC_PANEL_GPU_MINIMUM_COLUMN_NORM)};

fn equationIndex(row: u32, column: u32) -> u32 {
  return equationsOffset + row * EQUATION_STRIDE + column;
}

fn columnSquares(column: u32, firstRow: u32, lastRow: u32) -> f32 {
  var squares = 0.0;
  for (var row = firstRow; row < lastRow; row++) {
    let value = equations[equationIndex(row, column)];
    squares += value * value;
  }
  return squares;
}

// Pivoted Householder QR on one panel block, applying each reflector to all columns to its
// right. The instrument block transforms D and y into instrument-space coordinates in its
// leading rows. The second block uses only those rows to fit the projected regression.
fn factorPanelColumns(
  columnStart: u32,
  columnCount: u32,
  usedRows: u32,
  coefficientOrder: ptr<function, array<u32, ${coefficientCount}>>
) -> bool {
  for (var step = 0u; step < columnCount; step++) {
    let column = columnStart + step;
    var pivot = column;
    var pivotSquares = columnSquares(column, step, usedRows);
    for (var candidate = column + 1u; candidate < columnStart + columnCount; candidate++) {
      let squares = columnSquares(candidate, step, usedRows);
      if (squares > pivotSquares) {
        pivotSquares = squares;
        pivot = candidate;
      }
    }
    if (pivotSquares <= MINIMUM_PIVOT_RATIO) { return false; }
    if (pivot != column) {
      for (var row = 0u; row < usedRows; row++) {
        let columnIndex = equationIndex(row, column);
        let pivotIndex = equationIndex(row, pivot);
        let held = equations[columnIndex];
        equations[columnIndex] = equations[pivotIndex];
        equations[pivotIndex] = held;
      }
      if (columnStart == INSTRUMENT_COUNT) {
        let pivotPosition = pivot - columnStart;
        let held = (*coefficientOrder)[step];
        (*coefficientOrder)[step] = (*coefficientOrder)[pivotPosition];
        (*coefficientOrder)[pivotPosition] = held;
      }
    }

    let diagonal = equations[equationIndex(step, column)];
    let pivotNorm = sqrt(pivotSquares);
    let signedNorm = select(-pivotNorm, pivotNorm, diagonal >= 0.0);
    let reflectorFirst = diagonal + signedNorm;
    // With v = x + signedNorm * e1, v'v = 2 * signedNorm * v[0].
    let projectionScale = 1.0 / (signedNorm * reflectorFirst);
    for (var other = column + 1u; other <= RESPONSE_COLUMN; other++) {
      let firstIndex = equationIndex(step, other);
      var product = reflectorFirst * equations[firstIndex];
      for (var row = step + 1u; row < usedRows; row++) {
        product += equations[equationIndex(row, column)] * equations[equationIndex(row, other)];
      }
      let projection = product * projectionScale;
      equations[firstIndex] -= reflectorFirst * projection;
      for (var row = step + 1u; row < usedRows; row++) {
        equations[equationIndex(row, other)] -= equations[equationIndex(row, column)] * projection;
      }
    }
    // Previous columns are never read again by QR. Only their upper triangle is used by the solve.
    equations[equationIndex(step, column)] = -signedNorm;
  }
  return true;
}

fn fitEquations() -> u32 {
  var outsideRange = false;
  for (var equation = 0u; equation < EQUATION_COUNT; equation++) {
    let equationStatus = u32(equations[equationIndex(equation, STATUS_COLUMN)]);
    if (equationStatus == ${status.INVALID_INPUT}u) { return ${status.INVALID_INPUT}u; }
    outsideRange = outsideRange || equationStatus == ${status.NUMERICAL_FAILURE}u;
  }
  rowCount[rowCountOffset] = EQUATION_COUNT;
  if (outsideRange) { return ${status.NUMERICAL_FAILURE}u; }
  if (EQUATION_COUNT < INSTRUMENT_COUNT) { return ${status.RANK_DEFICIENT_INSTRUMENTS}u; }

  // At most 512 terms of size 2^88 enter a raw squared norm. After normalization, each
  // column has norm at most one and every accepted Householder pivot has magnitude > 0.01.
  var designNorms: array<f32, ${coefficientCount}>;
  for (var column = 0u; column < RESPONSE_COLUMN; column++) {
    let columnNorm = max(sqrt(columnSquares(column, 0u, EQUATION_COUNT)), MINIMUM_COLUMN_NORM);
    if (column >= INSTRUMENT_COUNT) {
      designNorms[column - INSTRUMENT_COUNT] = columnNorm;
    }
    for (var row = 0u; row < EQUATION_COUNT; row++) {
      equations[equationIndex(row, column)] /= columnNorm;
    }
  }
  var coefficientOrder = array<u32, ${coefficientCount}>(${coefficientOrder});
  if (!factorPanelColumns(0u, INSTRUMENT_COUNT, EQUATION_COUNT, &coefficientOrder)) {
    return ${status.RANK_DEFICIENT_INSTRUMENTS}u;
  }
  if (!factorPanelColumns(INSTRUMENT_COUNT, COEFFICIENT_COUNT, INSTRUMENT_COUNT, &coefficientOrder)) {
    return ${status.UNDERIDENTIFIED}u;
  }

  var triangle: array<f32, ${coefficientCount ** 2}>;
  var rightHandSide: array<f32, ${coefficientCount}>;
  for (var row = 0u; row < COEFFICIENT_COUNT; row++) {
    rightHandSide[row] = equations[equationIndex(row, RESPONSE_COLUMN)];
    for (var column = row; column < COEFFICIENT_COUNT; column++) {
      triangle[row * COEFFICIENT_COUNT + column] =
        equations[equationIndex(row, INSTRUMENT_COUNT + column)];
    }
  }
  var factorization = factorDenseLU_${coefficientCount}(&triangle, COEFFICIENT_COUNT, 0u, 0.0, 0.0);
  if (factorization.status != 0u ||
      !solveDenseLU_${coefficientCount}(&triangle, &factorization, &rightHandSide)) {
    return ${status.NUMERICAL_FAILURE}u;
  }
  for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
    let originalColumn = coefficientOrder[column];
    coefficients[coefficientsOffset + originalColumn] =
      rightHandSide[column] / designNorms[originalColumn];
  }
  validity[validityOffset] = 1u;
  return ${status.OK}u;
}`}
`;
}
