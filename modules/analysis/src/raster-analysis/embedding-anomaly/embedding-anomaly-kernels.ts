// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPU_UPPER_INCOMPLETE_GAMMA_WGSL} from '../../analysis-core/kernels/incomplete-gamma-wgsl';
import {MULTIPLICATION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/multiplication-rounding-error-wgsl';
import {SCALED_PLANAR_DISTANCE_WGSL} from '../../analysis-core/kernels/scaled-planar-distance-wgsl';
import {
  GET_NAN_WGSL,
  IS_FINITE_VALUE_WGSL,
  IS_NAN_BITS_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {RASTER_FINITE_WGSL} from '../remote-sensing/raster-kernel-utils';

/** @internal Exponent-carrying distances and their square root. */
export const EMBEDDING_SCALED_NORM_WGSL = /* wgsl */ `
${SCALED_PLANAR_DISTANCE_WGSL}
fn getEmbeddingNorm(squaredNorm: PlanarDistanceValue) -> PlanarDistanceValue {
  let parity = squaredNorm.exponent & 1;
  return getPlanarDistanceValue(
    sqrt(ldexp(squaredNorm.significand, parity)), (squaredNorm.exponent - parity) / 2);
}
fn divideEmbeddingValues(numerator: PlanarDistanceValue, denominator: PlanarDistanceValue) -> PlanarDistanceValue {
  return getPlanarDistanceValue(numerator.significand / denominator.significand,
    numerator.exponent - denominator.exponent);
}
`;

/** @internal Factor values and their corrections, followed by the row scaling exponents. */
export function getEmbeddingAnomalyFactorElementCount(dimensions: number): number {
  return dimensions * (2 * dimensions + 1);
}

function getFactorLayoutWGSL(dimensions: number): string {
  return /* wgsl */ `
const DIMENSIONS = ${dimensions}u;
const FACTOR_CORRECTION_OFFSET = DIMENSIONS * DIMENSIONS;
const FACTOR_SCALE_OFFSET = 2u * FACTOR_CORRECTION_OFFSET;

fn getFactorIndex(row: u32, column: u32) -> u32 {
  return factorValuesOffset + row * DIMENSIONS + column;
}
`;
}

/** @internal One invocation computes the diagonally scaled square-root-free Cholesky factor. */
export function getEmbeddingAnomalyFactorKernelSource(
  dimensions: number,
  hasParameters: boolean
): {declarations: string; body: string} {
  return {
    declarations: /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${MULTIPLICATION_ROUNDING_ERROR_WGSL}
${SCALED_PLANAR_DISTANCE_WGSL}
${getFactorLayoutWGSL(dimensions)}

fn getScaledCovariance(value: f32, exponent: i32) -> f32 {
  if (exponent == 0) { return value; }
  return sign(value) * convertPlanarDistanceValue(getPlanarDistanceValue(abs(value), exponent));
}

// For an unregularized 2x2 principal minor, compare a*c and b*b before dividing.
// Products of the frexp fractions lie in [0.25, 1). Only adjacent exponents can overlap.
fn hasNonpositivePrincipalMinor(rowDiagonal: f32, columnDiagonal: f32, coupling: f32) -> bool {
  let rowParts = frexp(rowDiagonal);
  let columnParts = frexp(columnDiagonal);
  let couplingParts = frexp(coupling);
  let diagonalExponent = rowParts.exp + columnParts.exp;
  let couplingExponent = 2 * couplingParts.exp;
  if (abs(diagonalExponent - couplingExponent) >= 2) {
    return diagonalExponent < couplingExponent;
  }
  let exponent = max(diagonalExponent, couplingExponent);
  let alignedDiagonal = ldexp(rowParts.fract, diagonalExponent - exponent);
  let alignedCoupling = ldexp(couplingParts.fract, couplingExponent - exponent);
  let diagonalProduct = alignedDiagonal * columnParts.fract;
  let couplingProduct = alignedCoupling * couplingParts.fract;
  if (diagonalProduct != couplingProduct) { return diagonalProduct < couplingProduct; }
  return getMultiplicationRoundingError(alignedDiagonal, columnParts.fract, diagonalProduct) <=
    getMultiplicationRoundingError(alignedCoupling, couplingParts.fract, couplingProduct);
}

fn getCholeskyResidual(row: u32, column: u32, ridgeLambda: f32) -> vec2f {
  let rowPower = i32(factorValues[factorValuesOffset + FACTOR_SCALE_OFFSET + row]);
  let columnPower = i32(factorValues[factorValuesOffset + FACTOR_SCALE_OFFSET + column]);
  var value = vec2f(getScaledCovariance(
    covariance[covarianceOffset + row * DIMENSIONS + column], -rowPower - columnPower), 0.0);
  // In unit-lower L D L^T, subtract the products of LD and L as high/low pairs.
  // The integer arithmetic variant prevents shader reassociation from losing a correction
  // before cancellation, including the effect of a sub-ULP ridge on an earlier pivot.
  for (var previous = 0u; previous < column; previous++) {
    let weightedIndex = getFactorIndex(previous, row);
    let lowerIndex = getFactorIndex(column, previous);
    let weighted = vec2f(factorValues[weightedIndex],
      factorValues[weightedIndex + FACTOR_CORRECTION_OFFSET]);
    let lower = vec2f(factorValues[lowerIndex],
      factorValues[lowerIndex + FACTOR_CORRECTION_OFFSET]);
    value = sub_fp64(value, mul_fp64(weighted, lower));
    // mul_fp64 omits low-by-low products. Keep this term in the Schur residual.
    if (weighted.y != 0.0 && lower.y != 0.0) {
      value = sub_fp64(value, vec2f(weighted.y * lower.y, 0.0));
    }
  }
  // Add the current ridge after the Schur subtraction. Earlier ridge terms are already
  // included in the stored factors, and the current term stays independent of the subtraction.
  if (row == column) {
    return sum_fp64(value, vec2f(getScaledCovariance(ridgeLambda, -rowPower - rowPower), 0.0));
  }
  return value;
}
`,
    body: /* wgsl */ `
modelValidity[modelValidityOffset] = 0u;
notPositiveDefinite[notPositiveDefiniteOffset] = 0u;
let ridgeLambda = ${hasParameters ? 'parameters[parametersOffset]' : '0.0'};
if (!isFiniteValue(ridgeLambda) || ridgeLambda < 0.0) { return; }
for (var row = 0u; row < DIMENSIONS; row++) {
  if (!isFiniteValue(meanValues[meanValuesOffset + row])) { return; }
  for (var column = 0u; column <= row; column++) {
    let value = covariance[covarianceOffset + row * DIMENSIONS + column];
    let mirror = covariance[covarianceOffset + column * DIMENSIONS + row];
    if (!isFiniteValue(value) || !isFiniteValue(mirror) || value != mirror) { return; }
  }
  let diagonal = covariance[covarianceOffset + row * DIMENSIONS + row];
  let magnitude = max(abs(diagonal), ridgeLambda);
  // Scaling row and column by this reciprocal power of two bounds both diagonal operands
  // before their sum. Congruence scaling preserves the signs of the Schur pivots.
  let power = select(0, (frexp(magnitude).exp - 1) >> 1u, magnitude > 0.0);
  factorValues[factorValuesOffset + FACTOR_SCALE_OFFSET + row] = f32(power);
}

// Reject proven nonpositive principal minors after validating the entire input model.
for (var row = 0u; row < DIMENSIONS; row++) {
  let rowDiagonal = covariance[covarianceOffset + row * DIMENSIONS + row];
  if (ridgeLambda == 0.0 && !(rowDiagonal > 0.0)) {
    notPositiveDefinite[notPositiveDefiniteOffset] = 1u;
    return;
  }
  let rowPower = i32(factorValues[factorValuesOffset + FACTOR_SCALE_OFFSET + row]);
  for (var column = 0u; column < row; column++) {
    let coupling = abs(covariance[covarianceOffset + row * DIMENSIONS + column]);
    if (coupling == 0.0) { continue; }
    let columnDiagonal = covariance[covarianceOffset + column * DIMENSIONS + column];
    let columnPower = i32(factorValues[factorValuesOffset + FACTOR_SCALE_OFFSET + column]);
    let scaledCoupling = getPlanarDistanceValue(coupling, -rowPower - columnPower);
    // Both scaled regularized diagonals are strictly below 8. A coupling of 8 or
    // more already violates positive definiteness and need not enter the factorization.
    if (scaledCoupling.exponent >= 4 ||
        (ridgeLambda == 0.0 && hasNonpositivePrincipalMinor(rowDiagonal, columnDiagonal, coupling))) {
      notPositiveDefinite[notPositiveDefiniteOffset] = 1u;
      return;
    }
  }
}

for (var column = 0u; column < DIMENSIONS; column++) {
  let diagonal = getCholeskyResidual(column, column, ridgeLambda);
  if (!isFiniteValue(diagonal.x)) { return; }
  if (!(diagonal.x > 0.0)) {
    notPositiveDefinite[notPositiveDefiniteOffset] = 1u;
    return;
  }
  let pivotIndex = getFactorIndex(column, column);
  factorValues[pivotIndex] = sqrt(diagonal.x);
  // The low part is at most half an ULP of the high part. The first-order relative
  // correction to sqrt(D) keeps it available for diagonal weighting in the solve.
  factorValues[pivotIndex + FACTOR_CORRECTION_OFFSET] = 0.5 * (diagonal.y / diagonal.x);
  for (var row = column + 1u; row < DIMENSIONS; row++) {
    let weighted = getCholeskyResidual(row, column, ridgeLambda);
    let lower = div_fp64(weighted, diagonal);
    if (!isFiniteValue(weighted.x) || !isFiniteValue(weighted.y) ||
        !isFiniteValue(lower.x) || !isFiniteValue(lower.y)) { return; }
    let weightedIndex = getFactorIndex(column, row);
    let lowerIndex = getFactorIndex(row, column);
    factorValues[weightedIndex] = weighted.x;
    factorValues[lowerIndex] = lower.x;
    factorValues[weightedIndex + FACTOR_CORRECTION_OFFSET] = weighted.y;
    factorValues[lowerIndex + FACTOR_CORRECTION_OFFSET] = lower.y;
  }
}
modelValidity[modelValidityOffset] = 1u;
`
  };
}

/** @internal Forward solve against the existing storage-backed factor and publish one pixel. */
export function getEmbeddingAnomalyMahalanobisKernelSource(
  dimensions: number,
  hasMask: boolean,
  hasPValue: boolean
): {declarations: string; body: string} {
  return {
    declarations: /* wgsl */ `
${RASTER_FINITE_WGSL}
${EMBEDDING_SCALED_NORM_WGSL}
${hasPValue ? `${GET_NAN_WGSL}\n${IS_NAN_BITS_WGSL}\n${GPU_UPPER_INCOMPLETE_GAMMA_WGSL}` : ''}
${getFactorLayoutWGSL(dimensions)}
fn getMahalanobisDistance(pixel: u32) -> f32 {
  var solved: array<PlanarDistanceValue, ${dimensions}>;
  var squaredNorm = PlanarDistanceValue(0.0, 0);
  for (var row = 0u; row < DIMENSIONS; row++) {
    let component = vectors[vectorsOffset + pixel * DIMENSIONS + row];
    if (!finite(component)) { return missing(); }
    let difference = getPlanarDistanceDifference(component, meanValues[meanValuesOffset + row]);
    let rowPower = i32(factorValues[factorValuesOffset + FACTOR_SCALE_OFFSET + row]);
    var residual = PlanarDistanceValue(difference.significand, difference.exponent - rowPower);
    var correction = PlanarDistanceValue(0.0, 0);
    for (var column = 0u; column < row; column++) {
      let lowerIndex = getFactorIndex(row, column);
      let lower = getPlanarDistanceValue(factorValues[lowerIndex], 0);
      let lowerCorrection = getPlanarDistanceValue(
        factorValues[lowerIndex + FACTOR_CORRECTION_OFFSET], 0);
      residual = addPlanarDistanceValues(residual,
        negatePlanarDistanceValue(multiplyPlanarDistanceValues(lower, solved[column])));
      correction = addPlanarDistanceValues(correction,
        negatePlanarDistanceValue(multiplyPlanarDistanceValues(lowerCorrection, solved[column])));
    }
    residual = addPlanarDistanceValues(residual, correction);
    solved[row] = residual;
    let pivotIndex = getFactorIndex(row, row);
    let pivotRoot = getPlanarDistanceValue(factorValues[pivotIndex], 0);
    let scaled = divideEmbeddingValues(residual, pivotRoot);
    let rootCorrection = factorValues[pivotIndex + FACTOR_CORRECTION_OFFSET];
    let normalized = getPlanarDistanceValue(
      scaled.significand - scaled.significand * rootCorrection, scaled.exponent);
    squaredNorm = addPlanarDistanceValues(squaredNorm, multiplyPlanarDistanceValues(normalized, normalized));
  }
  return convertPlanarDistanceValue(getEmbeddingNorm(squaredNorm));
}
`,
    body: /* wgsl */ `
var score = missing();
if (modelValidity[modelValidityOffset] != 0u${hasMask ? ' && mask[maskOffset + index] != 0u' : ''}) {
  score = getMahalanobisDistance(index);
}
let valid = finite(score);
distance[distanceOffset + index] = select(missing(), score, valid);
validity[validityOffset + index] = u32(valid);
${
  hasPValue
    ? `
var probability = missing();
if (valid) {
  let squaredDistance = score * score;
  probability = 0.0;
  if (finite(squaredDistance)) {
    probability = getChiSquareSurvivalValue(squaredDistance, f32(DIMENSIONS));
  }
}
pValue[pValueOffset + index] = probability;
`
    : ''
}
`
  };
}
