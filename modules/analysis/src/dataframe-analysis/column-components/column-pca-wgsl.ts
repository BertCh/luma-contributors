// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {DENSE_SOLVE_STATUS_WGSL} from '../../analysis-core/kernels/dense-solve-wgsl';
import {FIXED_POINT_WGSL} from '../../analysis-core/kernels/fixed-point-accumulator';
import {getSymmetricEigenWGSL} from '../../analysis-core/kernels/symmetric-eigen-wgsl';
import {FINITE_MEAN_WGSL} from '../key-join/finite-mean-wgsl';
import {
  COLUMN_COMPONENTS_MEAN_UNIT_EXPONENT,
  COLUMN_PCA_EIGEN_RESIDUAL_TOLERANCE
} from './column-components-parameters';
import {
  COLUMN_COMPONENTS_FINITE_WGSL,
  COLUMN_EXTENT_WGSL,
  COLUMN_FRAME_WGSL,
  COLUMN_MOMENT_WGSL,
  getColumnMomentStorageWGSL,
  getColumnPairWGSL,
  getReadColumnMomentWGSL,
  getReadColumnSumWGSL,
  READ_COMPLETE_COLUMN_EXTENT_WGSL
} from './column-components-wgsl';

// Model scratch: validity, convergence, limit flag, iteration count, valid count, followed by
// three words per column (origin, exponent, shifted mean), then component-major loadings.
export const COLUMN_PCA_MODEL_STATUS_FIELDS = [
  'validity',
  'converged',
  'iterationLimitReached',
  'iterationCount',
  'validCount'
] as const;
const COLUMN_PCA_FRAME_WORDS = 3;

export function getColumnPCAModelLength(columnCount: number, componentCount: number): number {
  return (
    COLUMN_PCA_MODEL_STATUS_FIELDS.length + columnCount * (COLUMN_PCA_FRAME_WORDS + componentCount)
  );
}

function getColumnPCAModelWGSL(columnCount: number, componentCount: number): string {
  return /* wgsl */ `
const COMPONENT_COUNT: u32 = ${componentCount}u;
const FRAME_WORDS: u32 = ${COLUMN_PCA_FRAME_WORDS}u;
const FRAME_START = modelOffset + ${COLUMN_PCA_MODEL_STATUS_FIELDS.length}u;
const LOADING_START = FRAME_START + ${columnCount}u * FRAME_WORDS;
`;
}

export function getColumnPCAFitWGSL(
  columnCount: number,
  componentCount: number
): {declarations: string; body: string} {
  const square = columnCount ** 2;
  return {
    declarations:
      COLUMN_COMPONENTS_FINITE_WGSL +
      COLUMN_FRAME_WGSL +
      getColumnPairWGSL(columnCount) +
      getColumnPCAModelWGSL(columnCount, componentCount) +
      COLUMN_EXTENT_WGSL +
      READ_COMPLETE_COLUMN_EXTENT_WGSL +
      COLUMN_MOMENT_WGSL +
      getColumnMomentStorageWGSL(columnCount, true) +
      getReadColumnMomentWGSL('moments') +
      getReadColumnSumWGSL('moments') +
      FIXED_POINT_WGSL +
      FINITE_MEAN_WGSL +
      DENSE_SOLVE_STATUS_WGSL +
      getSymmetricEigenWGSL(columnCount) +
      getColumnPCAResidualWGSL(columnCount),
    body: /* wgsl */ `
let observationCount = readColumnMoment(0u).count;
var covarianceValid = observationCount >= 2.0;
var matrix: array<f32, ${square}>;
var magnitude = 0.0;
for (var pairIndex = 0u; pairIndex < PAIR_COUNT; pairIndex++) {
  let columns = getColumnPair(pairIndex);
  let extent = readCompleteColumnExtent(columns);
  let moment = readColumnMoment(pairIndex);
  let firstFrame = getColumnFrame(extent.x, extent.z);
  let secondFrame = getColumnFrame(extent.y, extent.w);
  if (columns.x == columns.y) {
    let frameOffset = FRAME_START + columns.x * FRAME_WORDS;
    model[frameOffset] = firstFrame.origin;
    model[frameOffset + 1u] = f32(firstFrame.power);
    var shiftedMean = 0.0;
    var columnMean = getNaN();
    if (observationCount > 0.0) {
      shiftedMean = getFiniteFixedPointMean(readColumnSum(0u, columns.x),
        ${COLUMN_COMPONENTS_MEAN_UNIT_EXPONENT}i, u32(observationCount));
      // A mean within the scaled extrema cannot round beyond the representable input range.
      let scaledMean = clamp(firstFrame.origin + shiftedMean,
        normalizeColumnValue(extent.x, firstFrame.power), normalizeColumnValue(extent.z, firstFrame.power));
      columnMean = restoreColumnScale(scaledMean, firstFrame.power);
    }
    model[frameOffset + 2u] = shiftedMean;
    mean[meanOffset + columns.x] = columnMean;
  }
  if (observationCount >= 2.0) {
    let entry = restoreColumnScale(moment.scatter.z / (observationCount - 1.0),
      firstFrame.power + secondFrame.power);
    if (isFiniteValue(entry)) {
      matrix[columns.x * COLUMN_COUNT + columns.y] = entry;
      matrix[columns.y * COLUMN_COUNT + columns.x] = entry;
      magnitude = max(magnitude, abs(entry));
    } else {
      covarianceValid = false;
    }
  }
}

// Preserve the covariance output before the shared eigensolver destroys its local matrix.
// Downscale only near overflow. The Frobenius norm and trace have at most 16 times the
// largest entry's magnitude. 2^120 leaves headroom for rotations and the trace.
let power = max(0i, getColumnPower(magnitude) - 120i);
var originalMatrix = matrix;
var trace = 0.0;
for (var entryIndex = 0u; entryIndex < ${square}u; entryIndex++) {
  let entry = matrix[entryIndex];
  covariance[covarianceOffset + entryIndex] = select(getNaN(), entry, covarianceValid);
  matrix[entryIndex] = ldexp(entry, -power);
  if (entryIndex % (COLUMN_COUNT + 1u) == 0u) { trace += matrix[entryIndex]; }
}

var vectors: array<f32, ${square}>;
var eigen: SymmetricEigen_${columnCount};
var fitValid = covarianceValid;
var certified = false;
if (covarianceValid) {
  // A positive global tolerance can skip a whole low-variance block. Use the budget unless
  // the shared sweep sees a zero off-diagonal norm, then check the eigenpairs in original units.
  eigen = getSymmetricEigen_${columnCount}(&matrix, &vectors, COLUMN_COUNT,
    MAXIMUM_ITERATIONS, 0.0);
  fitValid = eigen.status == DENSE_SOLVE_OK || eigen.status == DENSE_SOLVE_NOT_CONVERGED;
  for (var component = 0u; component < COMPONENT_COUNT; component++) {
    let source = COLUMN_COUNT - 1u - component;
    let eigenvalue = eigen.values[source];
    fitValid = fitValid && isFiniteValue(eigenvalue) &&
      isFiniteValue(restoreColumnScale(max(eigenvalue, 0.0), power));
    for (var column = 0u; column < COLUMN_COUNT; column++) {
      fitValid = fitValid && isFiniteValue(vectors[column * COLUMN_COUNT + source]);
    }
  }
  if (fitValid) {
    certified = true;
    // Check the full spectrum: a neglected eigenpair could outrank a requested component.
    for (var source = 0u; source < COLUMN_COUNT; source++) {
      let eigenvalue = eigen.values[source];
      if (!isFiniteValue(eigenvalue)) {
        certified = false;
        break;
      }
      let variance = restoreColumnScale(max(eigenvalue, 0.0), power);
      if (!columnEigenpairResidualIsSmall(&originalMatrix, &vectors, source, variance)) {
        certified = false;
        break;
      }
    }
  }
}
let converged = fitValid && certified;
let limited = fitValid && !converged && eigen.sweeps == MAXIMUM_ITERATIONS;
model[modelOffset] = select(0.0, 1.0, fitValid);
model[modelOffset + 1u] = select(0.0, 1.0, converged);
model[modelOffset + 2u] = select(0.0, 1.0, limited);
model[modelOffset + 3u] = f32(eigen.sweeps);
model[modelOffset + 4u] = observationCount;

for (var component = 0u; component < COMPONENT_COUNT; component++) {
  let source = COLUMN_COUNT - 1u - component;
  var eigenvalue = getNaN();
  var ratio = getNaN();
  var signMultiplier = 1.0;
  if (fitValid) {
    // The covariance is PSD in exact arithmetic. Small negative roots of the float32
    // matrix or rotation arithmetic are reported as zero component variances.
    let nonnegative = max(0.0, eigen.values[source]);
    eigenvalue = restoreColumnScale(nonnegative, power);
    ratio = 0.0;
    if (trace > 0.0) { ratio = clamp(nonnegative / trace, 0.0, 1.0); }
    var strongest = vectors[source];
    for (var column = 1u; column < COLUMN_COUNT; column++) {
      let loading = vectors[column * COLUMN_COUNT + source];
      if (abs(loading) > abs(strongest)) { strongest = loading; }
    }
    signMultiplier = select(1.0, -1.0, strongest < 0.0);
  }
  eigenvalues[eigenvaluesOffset + component] = eigenvalue;
  explainedVarianceRatio[explainedVarianceRatioOffset + component] = ratio;
  for (var column = 0u; column < COLUMN_COUNT; column++) {
    let loadingIndex = component * COLUMN_COUNT + column;
    let loading = select(getNaN(), signMultiplier * vectors[column * COLUMN_COUNT + source], fitValid);
    loadings[loadingsOffset + loadingIndex] = loading;
    model[LOADING_START + loadingIndex] = loading;
  }
}`
  };
}

function getColumnPCAResidualWGSL(columnCount: number): string {
  const square = columnCount ** 2;
  return /* wgsl */ `
override MAXIMUM_ITERATIONS: u32;

fn columnEigenpairResidualIsSmall(
  matrix: ptr<function, array<f32, ${square}>>,
  vectors: ptr<function, array<f32, ${square}>>,
  source: u32,
  variance: f32
) -> bool {
  if (!isFiniteValue(variance)) { return false; }
  for (var row = 0u; row < COLUMN_COUNT; row++) {
    var terms: array<f32, ${columnCount}>;
    // Scale the residual with this eigenvalue and the products in this row.
    // A covariance entry multiplied by zero does not raise the error allowance.
    var magnitude = abs(variance);
    for (var column = 0u; column < COLUMN_COUNT; column++) {
      let term = (*matrix)[row * COLUMN_COUNT + column] * (*vectors)[column * COLUMN_COUNT + source];
      if (!isFiniteValue(term)) { return false; }
      terms[column] = term;
      magnitude = max(magnitude, abs(term));
    }
    if (magnitude == 0.0) { continue; }
    let power = getColumnPower(magnitude);
    let scaledVariance = normalizeColumnValue(variance, power);
    var residual = -scaledVariance * (*vectors)[row * COLUMN_COUNT + source];
    var scale = abs(scaledVariance);
    for (var column = 0u; column < COLUMN_COUNT; column++) {
      let scaledTerm = normalizeColumnValue(terms[column], power);
      residual += scaledTerm;
      scale += abs(scaledTerm);
    }
    if (abs(residual) > ${COLUMN_PCA_EIGEN_RESIDUAL_TOLERANCE} * scale) { return false; }
  }
  return true;
}
`;
}

export function getColumnPCAScoresWGSL(
  columnCount: number,
  componentCount: number
): {declarations: string; body: string} {
  return {
    declarations:
      COLUMN_FRAME_WGSL +
      getColumnPairWGSL(columnCount) +
      getColumnPCAModelWGSL(columnCount, componentCount),
    body: /* wgsl */ `
sourceRows[sourceRowsOffset + index] = index;
let rowValid = completeRows[completeRowsOffset + index] != 0u && model[modelOffset] != 0.0;
validity[validityOffset + index] = select(0u, 1u, rowValid);
var centered: array<f32, ${columnCount}>;
if (rowValid) {
  for (var column = 0u; column < COLUMN_COUNT; column++) {
    let frameOffset = FRAME_START + column * FRAME_WORDS;
    let frame = ColumnFrame(model[frameOffset], i32(model[frameOffset + 1u]));
    let value = values[valuesOffset + index * COLUMN_COUNT + column];
    // Keep the subtraction from the anchor ahead of subtracting the small mean offset.
    // Reassociating them can round the mean back to the original column's spacing.
    let shiftedBits = bitcast<u32>(shiftColumnValue(value, frame));
    let magnitude = bitcast<f32>(shiftedBits & 0x7fffffffu);
    let meanOffset = model[frameOffset + 2u];
    var difference = magnitude - meanOffset;
    if ((shiftedBits & 0x80000000u) != 0u) { difference = -magnitude - meanOffset; }
    centered[column] = restoreColumnScale(difference, frame.power);
  }
}
for (var component = 0u; component < COMPONENT_COUNT; component++) {
  var score = getNaN();
  if (rowValid) {
    score = 0.0;
    for (var column = 0u; column < COLUMN_COUNT; column++) {
      score += centered[column] * model[LOADING_START + component * COLUMN_COUNT + column];
    }
  }
  scores[scoresOffset + index * COMPONENT_COUNT + component] = score;
}`
  };
}
