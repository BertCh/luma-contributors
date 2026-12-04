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
  edgeCapacity: number,
  hasClusteredCovariance: boolean
) {
  const responseColumn = instrumentCount + predictorCount + 2;
  const statusColumn = responseColumn + 1;
  const status = DYNAMIC_PANEL_STATUS;
  return /* wgsl */ `
const ENTITY_COUNT: u32 = ${entityCount}u;
const EQUATION_STRIDE: u32 = ${statusColumn + 1}u;
const MAXIMUM_INPUT_MAGNITUDE: f32 = ${getWGSLFloatLiteral(DYNAMIC_PANEL_GPU_MAXIMUM_INPUT_MAGNITUDE)};
const STOP_ON_FIRST_FAILURE: bool = ${!hasClusteredCovariance};

fn inputStatus(word: u32) -> u32 {
  let magnitude = word & 0x7fffffffu;
  if (magnitude >= 0x7f800000u) { return ${status.INVALID_INPUT}u; }
  if (magnitude > bitcast<u32>(MAXIMUM_INPUT_MAGNITUDE)) { return ${status.NUMERICAL_FAILURE}u; }
  return ${status.OK}u;
}

fn mergeInputStatus(firstStatus: u32, secondStatus: u32) -> u32 {
  if (firstStatus == ${status.INVALID_INPUT}u || secondStatus == ${status.INVALID_INPUT}u) {
    return ${status.INVALID_INPUT}u;
  }
  return max(firstStatus, secondStatus);
}

fn pairStatus(first: u32, second: u32) -> u32 {
  return mergeInputStatus(inputStatus(first), inputStatus(second));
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
  if (STOP_ON_FIRST_FAILURE && responseStatus != ${status.OK}u) { return responseStatus; }
  var equationStatus = mergeInputStatus(responseStatus, inputStatus(earliest));
  if (STOP_ON_FIRST_FAILURE && equationStatus != ${status.OK}u) { return equationStatus; }
  if (equationStatus == ${status.OK}u) {
    equations[destination + ${instrumentCount}u] = bitcast<f32>(previous) - bitcast<f32>(earliest);
    equations[destination + ${responseColumn}u] = bitcast<f32>(current) - bitcast<f32>(previous);
  }

  // With covariance, keep checking the row after a range failure while skipping unsafe arithmetic.
  // At the caps this sum is at most 2^11 * 2^16 * 2^17 = 2^44 in magnitude.
  var spatialDifference = 0.0;
  ${
    edgeCapacity === 0
      ? ''
      : /* wgsl */ `
  var previousNeighbor = ENTITY_COUNT;
  for (var edge = begin; edge < end; edge++) {
    let neighbor = neighbors[neighborsOffset + edge];
    let weightWord = weights[weightsOffset + edge];
    if (neighbor >= ENTITY_COUNT || neighbor == entity ||
        (edge > begin && neighbor <= previousNeighbor)) { return ${status.INVALID_INPUT}u; }
    let weightStatus = inputStatus(weightWord);
    if (STOP_ON_FIRST_FAILURE && weightStatus != ${status.OK}u) { return weightStatus; }
    if (weightStatus == ${status.OK}u && weightWord > 0x80000000u) {
      return ${status.INVALID_INPUT}u;
    }
    let neighborRow = periodRow - entity + neighbor;
    let neighborCurrent = response[responseOffset + neighborRow];
    let neighborPrevious = response[responseOffset + neighborRow - ENTITY_COUNT];
    let edgeStatus = mergeInputStatus(weightStatus, pairStatus(neighborCurrent, neighborPrevious));
    equationStatus = mergeInputStatus(equationStatus, edgeStatus);
    if (STOP_ON_FIRST_FAILURE && equationStatus != ${status.OK}u) { return equationStatus; }
    if (equationStatus == ${status.OK}u) {
      spatialDifference += bitcast<f32>(weightWord) *
        (bitcast<f32>(neighborCurrent) - bitcast<f32>(neighborPrevious));
    }
    previousNeighbor = neighbor;
  }`
  }
  equations[destination + ${instrumentCount + 1}u] = spatialDifference;
  ${
    predictorCount === 0
      ? ''
      : /* wgsl */ `
  for (var predictor = 0u; predictor < ${predictorCount}u; predictor++) {
    let source = predictorsOffset + periodRow * ${predictorCount}u + predictor;
    let currentPredictor = predictors[source];
    let previousPredictor = predictors[source - ENTITY_COUNT * ${predictorCount}u];
    equationStatus = mergeInputStatus(equationStatus, pairStatus(currentPredictor, previousPredictor));
    if (STOP_ON_FIRST_FAILURE && equationStatus != ${status.OK}u) { return equationStatus; }
    if (equationStatus == ${status.OK}u) {
      equations[destination + ${instrumentCount + 2}u + predictor] =
        bitcast<f32>(currentPredictor) - bitcast<f32>(previousPredictor);
    }
  }`
  }
  for (var instrument = 0u; instrument < ${instrumentCount}u; instrument++) {
    let word = instruments[instrumentsOffset + periodRow * ${instrumentCount}u + instrument];
    equationStatus = mergeInputStatus(equationStatus, inputStatus(word));
    if (STOP_ON_FIRST_FAILURE && equationStatus != ${status.OK}u) { return equationStatus; }
    if (equationStatus == ${status.OK}u) {
      equations[destination + instrument] = bitcast<f32>(word);
    }
  }
  return equationStatus;
}

fn recordEquation(equation: u32) {
  let destination = equationsOffset + equation * EQUATION_STRIDE;
  let equationStatus = assembleEquation(equation, destination);
  equations[destination + ${statusColumn}u] = f32(equationStatus);
}
`;
}

function getDynamicPanelCovarianceWGSL(
  coefficientCount: number,
  instrumentCount: number,
  entityCount: number
) {
  return /* wgsl */ `
const ENTITY_COUNT: u32 = ${entityCount}u;
// 32 float32 unit roundoffs screen for cancellation in structural residuals.
const RESIDUAL_ROUNDOFF_SCALE: f32 = ${getWGSLFloatLiteral(2 ** -19)};
// Leave headroom for products and their sum across all entities (at most 2^126).
const INFLUENCE_SUM_SQUARES_ROOT_LIMIT: f32 = ${getWGSLFloatLiteral(2 ** 63)};

fn covarianceDesignIndex(row: u32, column: u32) -> u32 {
  return equationsOffset + EQUATION_COUNT * EQUATION_STRIDE + row * 2u * COEFFICIENT_COUNT + column;
}

// Reconstruct P_Z D in equation order. The first instrumentCount coordinates are Q' D
// from the instrument factorization. Zero the remaining coordinates, then apply Q by
// running the retained Householder reflectors in reverse.
fn projectDesignRows(reflectors: ptr<function, array<vec2<f32>, ${instrumentCount}>>) {
  for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
    let projectedColumn = COEFFICIENT_COUNT + column;
    for (var row = 0u; row < EQUATION_COUNT; row++) {
      equations[covarianceDesignIndex(row, projectedColumn)] =
        select(0.0, equations[equationIndex(row, INSTRUMENT_COUNT + column)], row < INSTRUMENT_COUNT);
    }
    for (var offset = 0u; offset < INSTRUMENT_COUNT; offset++) {
      let step = INSTRUMENT_COUNT - 1u - offset;
      let reflector = (*reflectors)[step];
      let firstIndex = covarianceDesignIndex(step, projectedColumn);
      var product = reflector.x * equations[firstIndex];
      for (var row = step + 1u; row < EQUATION_COUNT; row++) {
        product += equations[equationIndex(row, step)] *
          equations[covarianceDesignIndex(row, projectedColumn)];
      }
      let projection = product * reflector.y;
      equations[firstIndex] -= reflector.x * projection;
      for (var row = step + 1u; row < EQUATION_COUNT; row++) {
        equations[covarianceDesignIndex(row, projectedColumn)] -=
          equations[equationIndex(row, step)] * projection;
      }
    }
  }
}

fn publishEntityCovariance(
  inverseRoot: ptr<function, array<f32, ${coefficientCount ** 2}>>,
  coefficientOrder: ptr<function, array<u32, ${coefficientCount}>>,
  designNorms: ptr<function, array<f32, ${coefficientCount}>>,
  estimate: ptr<function, array<f32, ${coefficientCount}>>
) {
  // The bread in normalized, pivoted coordinates is R^-1 R^-T.
  var bread: array<f32, ${coefficientCount ** 2}>;
  for (var first = 0u; first < COEFFICIENT_COUNT; first++) {
    for (var second = 0u; second < COEFFICIENT_COUNT; second++) {
      var sum = 0.0;
      for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
        sum += (*inverseRoot)[first * COEFFICIENT_COUNT + column] *
          (*inverseRoot)[second * COEFFICIENT_COUNT + column];
      }
      bread[first * COEFFICIENT_COUNT + second] = sum;
    }
  }
  var matrix: array<f32, ${coefficientCount ** 2}>;
  var maximumObservedInfluence: array<f32, ${coefficientCount}>;
  var totalInfluenceScale: array<f32, ${coefficientCount}>;
  let influenceLimit = INFLUENCE_SUM_SQUARES_ROOT_LIMIT / sqrt(f32(ENTITY_COUNT));
  for (var entity = 0u; entity < ENTITY_COUNT; entity++) {
    var score: array<f32, ${coefficientCount}>;
    var scoreScale: array<f32, ${coefficientCount}>;
    for (var row = entity; row < EQUATION_COUNT; row += ENTITY_COUNT) {
      let responseDifference = equations[equationIndex(row, STATUS_COLUMN)];
      var fitted = 0.0;
      var residualScale = abs(responseDifference);
      for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
        let originalColumn = (*coefficientOrder)[column];
        let term = equations[covarianceDesignIndex(row, originalColumn)] * (*estimate)[column];
        fitted += term;
        residualScale += abs(term);
      }
      let residual = responseDifference - fitted;
      for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
        let projectedColumn = COEFFICIENT_COUNT + (*coefficientOrder)[column];
        let projected = equations[covarianceDesignIndex(row, projectedColumn)];
        score[column] += projected * residual;
        scoreScale[column] += abs(projected) * residualScale;
      }
    }
    // Scatter each influence to the caller's coefficient order and restore original units.
    var influence: array<f32, ${coefficientCount}>;
    for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
      var sum = 0.0;
      var influenceScale = 0.0;
      for (var inner = 0u; inner < COEFFICIENT_COUNT; inner++) {
        let breadEntry = bread[column * COEFFICIENT_COUNT + inner];
        sum += breadEntry * score[inner];
        influenceScale += abs(breadEntry) * scoreScale[inner];
      }
      let originalColumn = (*coefficientOrder)[column];
      let designNorm = (*designNorms)[originalColumn];
      // Check before restoring units or multiplying any pair of influences.
      if (abs(sum) > influenceLimit * designNorm) { return; }
      influence[originalColumn] = sum / designNorm;
      maximumObservedInfluence[column] = max(maximumObservedInfluence[column], abs(sum));
      totalInfluenceScale[column] += influenceScale;
    }
    for (var first = 0u; first < COEFFICIENT_COUNT; first++) {
      for (var second = 0u; second <= first; second++) {
        matrix[first * COEFFICIENT_COUNT + second] += influence[first] * influence[second];
      }
    }
  }
  // Compare in normalized coordinates. Summing absolute error scales and using the
  // maximum observed influence conservatively screens the standard error of each coefficient.
  for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
    let roundoff = totalInfluenceScale[column] * RESIDUAL_ROUNDOFF_SCALE;
    if (roundoff > 0.0 && maximumObservedInfluence[column] <= roundoff) { return; }
  }
  for (var first = 0u; first < COEFFICIENT_COUNT; first++) {
    for (var second = 0u; second <= first; second++) {
      if (!isFiniteValue(matrix[first * COEFFICIENT_COUNT + second])) { return; }
    }
  }
  for (var first = 0u; first < COEFFICIENT_COUNT; first++) {
    for (var second = 0u; second <= first; second++) {
      let value = matrix[first * COEFFICIENT_COUNT + second];
      covariance[covarianceOffset + first * COEFFICIENT_COUNT + second] = value;
      covariance[covarianceOffset + second * COEFFICIENT_COUNT + first] = value;
    }
  }
  covarianceValidity[covarianceValidityOffset] = 1u;
}
`;
}

export function getDynamicPanelFitWGSL(
  coefficientCount: number,
  instrumentCount: number,
  equationCount: number,
  hasWeightsLoss: boolean,
  covarianceEntityCount?: number
) {
  const responseColumn = instrumentCount + coefficientCount;
  const statusColumn = responseColumn + 1;
  const status = DYNAMIC_PANEL_STATUS;
  const coefficientOrder = Array.from({length: coefficientCount}, (_, index) => `${index}u`).join(
    ', '
  );
  const hasCovariance = covarianceEntityCount !== undefined;
  const reflectorArgument = hasCovariance ? ', &instrumentReflectors' : '';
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
  ${
    hasCovariance
      ? /* wgsl */ `
  for (var entry = 0u; entry < COEFFICIENT_COUNT * COEFFICIENT_COUNT; entry++) {
    covariance[covarianceOffset + entry] = getNaN();
  }
  covarianceValidity[covarianceValidityOffset] = 0u;`
      : ''
  }
  ${
    hasWeightsLoss
      ? /* wgsl */ `
  if (weightsLoss[weightsLossOffset] != 0u) {
    code[codeOffset] = ${status.INPUT_INCOMPLETE}u;
    return;
  }`
      : ''
  }
  ${
    equationCount === 0
      ? /* wgsl */ `
  code[codeOffset] = ${status.INSUFFICIENT_PERIODS}u;
  `
      : /* wgsl */ `
  code[codeOffset] = fitEquations();
  `
  }
}
${
  equationCount === 0
    ? ''
    : /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${getDenseLUWGSL(coefficientCount)}

const INSTRUMENT_COUNT: u32 = ${instrumentCount}u;
const RESPONSE_COLUMN: u32 = ${responseColumn}u;
const STATUS_COLUMN: u32 = ${statusColumn}u;
const EQUATION_STRIDE: u32 = ${statusColumn + 1}u;
const MINIMUM_PIVOT_RATIO: f32 = ${getWGSLFloatLiteral(DYNAMIC_PANEL_MINIMUM_PIVOT_RATIO)};
const MINIMUM_COLUMN_NORM: f32 = ${getWGSLFloatLiteral(DYNAMIC_PANEL_GPU_MINIMUM_COLUMN_NORM)};
${
  covarianceEntityCount === undefined
    ? ''
    : getDynamicPanelCovarianceWGSL(coefficientCount, instrumentCount, covarianceEntityCount)
}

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
  coefficientOrder: ptr<function, array<u32, ${coefficientCount}>>${
    hasCovariance
      ? /* wgsl */ `,
  instrumentReflectors: ptr<function, array<vec2<f32>, ${instrumentCount}>>`
      : ''
  }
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
    ${
      hasCovariance
        ? /* wgsl */ `
    if (columnStart == 0u) {
      (*instrumentReflectors)[step] = vec2<f32>(reflectorFirst, projectionScale);
    }`
        : ''
    }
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
  ${
    hasCovariance
      ? /* wgsl */ `
  // Equation checks are complete. Reuse their scratch column to save the original response.
  for (var row = 0u; row < EQUATION_COUNT; row++) {
    equations[equationIndex(row, STATUS_COLUMN)] =
      equations[equationIndex(row, RESPONSE_COLUMN)];
  }`
      : ''
  }
  var designNorms: array<f32, ${coefficientCount}>;
  for (var column = 0u; column < RESPONSE_COLUMN; column++) {
    let columnNorm = max(sqrt(columnSquares(column, 0u, EQUATION_COUNT)), MINIMUM_COLUMN_NORM);
    if (column >= INSTRUMENT_COUNT) {
      designNorms[column - INSTRUMENT_COUNT] = columnNorm;
    }
    for (var row = 0u; row < EQUATION_COUNT; row++) {
      equations[equationIndex(row, column)] /= columnNorm;
      ${
        hasCovariance
          ? /* wgsl */ `
      if (column >= INSTRUMENT_COUNT) {
        equations[covarianceDesignIndex(row, column - INSTRUMENT_COUNT)] =
          equations[equationIndex(row, column)];
      }`
          : ''
      }
    }
  }
  var coefficientOrder = array<u32, ${coefficientCount}>(${coefficientOrder});
  ${hasCovariance ? `var instrumentReflectors: array<vec2<f32>, ${instrumentCount}>;` : ''}
  if (!factorPanelColumns(0u, INSTRUMENT_COUNT, EQUATION_COUNT, &coefficientOrder${reflectorArgument})) {
    return ${status.RANK_DEFICIENT_INSTRUMENTS}u;
  }
  ${hasCovariance ? 'projectDesignRows(&instrumentReflectors);' : ''}
  if (!factorPanelColumns(INSTRUMENT_COUNT, COEFFICIENT_COUNT, INSTRUMENT_COUNT, &coefficientOrder${reflectorArgument})) {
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
  ${
    hasCovariance
      ? /* wgsl */ `
  var inverseRoot: array<f32, ${coefficientCount ** 2}>;
  if (invertDenseLU_${coefficientCount}(&triangle, &factorization, &inverseRoot)) {
    publishEntityCovariance(&inverseRoot, &coefficientOrder, &designNorms, &rightHandSide);
  }`
      : ''
  }
  return ${status.OK}u;
}`
}
`;
}
