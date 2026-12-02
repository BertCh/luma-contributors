// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getRasterGroundScaleWGSL,
  type GPURasterCellSizeMode
} from '../../analysis-core/contracts/raster-grid';
import {
  EXACT_ORIENTATION_MAGNITUDE_WGSL,
  EXACT_ORIENTATION_WGSL
} from '../../analysis-core/kernels/exact-orientation-wgsl';
import {SCALED_PLANAR_DISTANCE_WGSL} from '../../analysis-core/kernels/scaled-planar-distance-wgsl';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPU_VECTOR_FIELD_TOPOLOGY_MAXIMUM_DEGENERACY_TOLERANCE} from './vector-field-topology-parameters';

export function getTopologyGridWGSL(
  width: number,
  height: number,
  pixelInterpretation: 'area' | 'point',
  cellSizeMode: GPURasterCellSizeMode
): string {
  const pixelCenterShift = pixelInterpretation === 'area' ? '0.5' : '0.0';
  return /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
const WIDTH: u32 = ${width}u;
const HEIGHT: u32 = ${height}u;
const CELL_WIDTH: u32 = ${width - 1}u;
const CELL_HEIGHT: u32 = ${height - 1}u;
const CENTER_SHIFT: f32 = ${pixelCenterShift};
const MAXIMUM_TOLERANCE: f32 = ${getWGSLFloatLiteral(GPU_VECTOR_FIELD_TOPOLOGY_MAXIMUM_DEGENERACY_TOLERANCE)};

fn isFiniteVector(value: vec2f) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y);
}

fn parameter(word: u32) -> f32 {
  return settings[settingsOffset + word];
}

fn gridAxes() -> mat2x2f {
  return mat2x2f(vec2f(parameter(2u), parameter(4u)), vec2f(parameter(3u), parameter(5u)));
}

fn isGridUsable() -> bool {
  let axes = gridAxes();
  let tolerance = parameter(7u);
  let determinant = parameter(6u);
  return isFiniteVector(vec2f(parameter(0u), parameter(1u))) &&
    isFiniteVector(axes[0]) && isFiniteVector(axes[1]) &&
    isFiniteValue(determinant) && determinant != 0.0 &&
    isFiniteValue(tolerance) && tolerance >= 0.0 && tolerance <= MAXIMUM_TOLERANCE
    ${
      cellSizeMode === 'uniform'
        ? ''
        : `&& axes[0].y == 0.0 && axes[1].x == 0.0 &&
    isFiniteVector(vec2f(parameter(8u), parameter(9u)))`
    }
    ${cellSizeMode === 'geographic' ? '&& hasUsableLatitudes()' : ''};
}

fn cellWorldOrigin(column: u32, row: u32) -> vec2f {
  return vec2f(parameter(0u), parameter(1u)) + gridAxes() * vec2f(f32(column), f32(row));
}

fn worldPosition(cellOrigin: vec2f, fraction: vec2f) -> vec2f {
  return cellOrigin + gridAxes() * (vec2f(CENTER_SHIFT) + fraction);
}

${
  cellSizeMode === 'geographic'
    ? `
fn hasUsableLatitudes() -> bool {
  // Both the affine and the interpolated ground-scale rows must be usable on replay.
  let lastRow = f32(HEIGHT - 1u);
  let affineLatitudes = parameter(1u) + parameter(5u) * (vec2f(CENTER_SHIFT) + vec2f(0.0, lastRow));
  let groundLatitudes = vec2f(getGroundRowCoordinate(0.0), getGroundRowCoordinate(lastRow));
  return all(abs(affineLatitudes) < vec2f(90.0)) && all(abs(groundLatitudes) < vec2f(90.0));
}`
    : ''
}
${
  cellSizeMode === 'uniform'
    ? ''
    : `
fn getGroundRowCoordinate(sampleRow: f32) -> f32 {
  return mix(parameter(8u), parameter(9u), (sampleRow + 0.5) / f32(HEIGHT));
}`
}

fn getGroundScale(sampleRow: f32) -> vec2f {
  ${
    cellSizeMode === 'uniform'
      ? 'return vec2f(1.0);'
      : `
  let edge = getGroundRowCoordinate(sampleRow);
  ${getRasterGroundScaleWGSL(cellSizeMode)}
  return groundScale;`
  }
}

fn getWorldJacobian(columnDerivative: vec2f, rowDerivative: vec2f, groundScale: vec2f) -> mat2x2f {
  let axes = gridAxes();
  let determinant = parameter(6u);
  let column = vec2f(axes[1].y, -axes[0].y) / determinant;
  let row = vec2f(-axes[1].x, axes[0].x) / determinant;
  let derivatives = mat2x2f(columnDerivative, rowDerivative);
  return mat2x2f((derivatives * column) / groundScale.x, (derivatives * row) / groundScale.y);
}

fn maxAbsComponent(value: vec2f) -> f32 {
  return max(abs(value.x), abs(value.y));
}

fn jacobianScale(jacobian: mat2x2f) -> f32 {
  return max(maxAbsComponent(jacobian[0]), maxAbsComponent(jacobian[1]));
}

// A quarter of the radicand of the two eigenvalues, without subtracting determinant from trace^2.
fn eigenvalueDiscriminant(jacobian: mat2x2f) -> f32 {
  let halfDifference = 0.5 * (jacobian[0].x - jacobian[1].y);
  return halfDifference * halfDifference + jacobian[1].x * jacobian[0].y;
}
`;
}

export const READ_TOPOLOGY_VELOCITY_WGSL = /* wgsl */ `
fn readVelocity(index: u32) -> vec2f {
  return vec2f(velocityU[velocityUOffset + index], velocityV[velocityVOffset + index]);
}

fn isVelocityUsable(index: u32) -> bool {
  return validityU[validityUOffset + index] != 0u &&
    validityV[validityVOffset + index] != 0u && isFiniteVector(readVelocity(index));
}
`;

export const TOPOLOGY_DIAGNOSTIC_DECLARATIONS = /* wgsl */ `
${GET_NAN_WGSL}
${SCALED_PLANAR_DISTANCE_WGSL}
${EXACT_ORIENTATION_WGSL}
${EXACT_ORIENTATION_MAGNITUDE_WGSL}

fn getSwirlingStrength(discriminant: PlanarDistanceValue) -> f32 {
  if (discriminant.significand >= 0.0) { return 0.0; }
  // Split into an even power of two and a bounded significand before taking the square root.
  let oddExponent = discriminant.exponent & 1;
  let magnitude = -discriminant.significand * select(1.0, 2.0, oddExponent != 0);
  return convertPlanarDistanceValue(getPlanarDistanceValue(
    sqrt(magnitude), (discriminant.exponent - oddExponent) / 2));
}

fn writeMissingDiagnostic(index: u32) {
  let base = diagnosticsOffset + 4u * index;
  let missing = getNaN();
  diagnostics[base] = missing;
  diagnostics[base + 1u] = missing;
  diagnostics[base + 2u] = missing;
  diagnostics[base + 3u] = missing;
  swirlingStrength[swirlingStrengthOffset + index] = missing;
  validity[validityOffset + index] = 0u;
}

fn getSampleDerivative(first: u32, second: u32, interior: bool) -> PlanarDistanceVector {
  var difference = getPlanarDistanceVector(readVelocity(second), readVelocity(first));
  // Central differences span two cells; one-sided differences span one.
  difference.x.exponent -= i32(interior);
  difference.y.exponent -= i32(interior);
  return difference;
}

fn getWorldDerivative(
  columnDerivative: PlanarDistanceVector, rowDerivative: PlanarDistanceVector,
  adjugateColumn: vec2f, groundScale: f32
) -> vec2f {
  // Keep the stencil and affine intermediates scaled until we have a world derivative.
  let weights = getPlanarDistanceVector(adjugateColumn, vec2f(0.0));
  let denominator = multiplyPlanarDistanceValues(
    getPlanarDistanceValue(parameter(6u), 0), getPlanarDistanceValue(groundScale, 0));
  let numeratorU = dotPlanarDistanceVectors(
    PlanarDistanceVector(columnDerivative.x, rowDerivative.x), weights);
  let numeratorV = dotPlanarDistanceVectors(
    PlanarDistanceVector(columnDerivative.y, rowDerivative.y), weights);
  return vec2f(
    convertPlanarDistanceValue(getPlanarDistanceValue(
      numeratorU.significand / denominator.significand, numeratorU.exponent - denominator.exponent)),
    convertPlanarDistanceValue(getPlanarDistanceValue(
      numeratorV.significand / denominator.significand, numeratorV.exponent - denominator.exponent)));
}

fn isCancellationUncertain(
  first: PlanarDistanceValue, second: PlanarDistanceValue, sum: PlanarDistanceValue
) -> bool {
  // Opposing terms can lose the sign to roundoff in the preceding sums and products.
  // An 18-bit exponent gap leaves a guard of several f32 ULPs relative to the larger term.
  return first.significand * second.significand < 0.0 &&
    (sum.significand == 0.0 || sum.exponent <= max(first.exponent, second.exponent) - 18);
}

fn getExactTraceFreeDiscriminant(
  diagonal: PlanarDistanceValue, northOffDiagonal: PlanarDistanceValue,
  eastOffDiagonal: PlanarDistanceValue
) -> PlanarDistanceValue {
  let squareExponent = 2 * diagonal.exponent;
  let productExponent = northOffDiagonal.exponent + eastOffDiagonal.exponent;
  let exponent = max(squareExponent, productExponent);
  // Near cancellation the product exponents are close. Align by powers of two before
  // the exact determinant evaluates diagonal^2 + northOffDiagonal * eastOffDiagonal.
  let first = vec2f(ldexp(diagonal.significand, squareExponent - exponent),
    -ldexp(northOffDiagonal.significand, productExponent - exponent));
  let second = vec2f(eastOffDiagonal.significand, diagonal.significand);
  return getPlanarDistanceValue(orientExactDeterminant(first, second, vec2f(0.0)), exponent);
}
`;

export const TOPOLOGY_DIAGNOSTIC_BODY = /* wgsl */ `
  let column = index % WIDTH;
  let row = index / WIDTH;
  let left = index - u32(column > 0u);
  let right = index + u32(column + 1u < WIDTH);
  let firstRow = index - select(0u, WIDTH, row > 0u);
  let lastRow = index + select(0u, WIDTH, row + 1u < HEIGHT);
  let groundScale = getGroundScale(f32(row));
  if (!isGridUsable() || !isFiniteVector(groundScale) || any(groundScale <= vec2f(0.0)) ||
      !isVelocityUsable(index) || !isVelocityUsable(left) || !isVelocityUsable(right) ||
      !isVelocityUsable(firstRow) || !isVelocityUsable(lastRow)) {
    writeMissingDiagnostic(index);
    return;
  }
  let columnDerivative = getSampleDerivative(left, right, left != index && right != index);
  let rowDerivative = getSampleDerivative(firstRow, lastRow, firstRow != index && lastRow != index);
  let axes = gridAxes();
  let jacobian = mat2x2f(
    getWorldDerivative(columnDerivative, rowDerivative, vec2f(axes[1].y, -axes[0].y), groundScale.x),
    getWorldDerivative(columnDerivative, rowDerivative, vec2f(-axes[1].x, axes[0].x), groundScale.y));
  if (!isFiniteVector(jacobian[0]) || !isFiniteVector(jacobian[1])) {
    writeMissingDiagnostic(index);
    return;
  }
  let eastDiagonal = getPlanarDistanceValue(jacobian[0].x, 0);
  let northDiagonal = getPlanarDistanceValue(jacobian[1].y, 0);
  let northOffDiagonal = getPlanarDistanceValue(jacobian[1].x, 0);
  let eastOffDiagonal = getPlanarDistanceValue(jacobian[0].y, 0);
  let offDiagonalProduct = multiplyPlanarDistanceValues(northOffDiagonal, eastOffDiagonal);
  let diagonalDifference = addPlanarDistanceValues(eastDiagonal, negatePlanarDistanceValue(northDiagonal));
  let halfDifference = getPlanarDistanceValue(diagonalDifference.significand, diagonalDifference.exponent - 1);
  let halfDifferenceSquared = multiplyPlanarDistanceValues(halfDifference, halfDifference);
  var discriminant = addPlanarDistanceValues(halfDifferenceSquared, offDiagonalProduct);
  let vorticity = jacobian[0].y - jacobian[1].x;
  let divergence = jacobian[0].x + jacobian[1].y;
  // Q = (||rotation||_F^2 - ||strain||_F^2)/2, valid also for nonzero divergence.
  let diagonalSquares = addPlanarDistanceValues(
    multiplyPlanarDistanceValues(eastDiagonal, eastDiagonal),
    multiplyPlanarDistanceValues(northDiagonal, northDiagonal));
  let negativeHalfSquares = getPlanarDistanceValue(-diagonalSquares.significand, diagonalSquares.exponent - 1);
  let negatedProduct = negatePlanarDistanceValue(offDiagonalProduct);
  var scaledQ = addPlanarDistanceValues(negativeHalfSquares, negatedProduct);
  if (isCancellationUncertain(halfDifferenceSquared, offDiagonalProduct, discriminant) ||
      isCancellationUncertain(negativeHalfSquares, negatedProduct, scaledQ)) {
    if (jacobian[0].x != -jacobian[1].y) {
      writeMissingDiagnostic(index);
      return;
    }
    // With zero trace, the half-difference is exactly the east diagonal and Q = -W/4.
    discriminant = getExactTraceFreeDiscriminant(eastDiagonal, northOffDiagonal, eastOffDiagonal);
    scaledQ = negatePlanarDistanceValue(discriminant);
  }
  // W = (du/dx - dv/dy)^2 + 4 (du/dy)(dv/dx).
  let okuboWeiss = convertPlanarDistanceValue(getPlanarDistanceValue(
    discriminant.significand, discriminant.exponent + 2));
  let qCriterion = convertPlanarDistanceValue(scaledQ);
  let swirling = getSwirlingStrength(discriminant);
  if (!isFiniteVector(vec2f(vorticity, divergence)) ||
      !isFiniteVector(vec2f(okuboWeiss, qCriterion)) || !isFiniteValue(swirling)) {
    writeMissingDiagnostic(index);
    return;
  }
  let base = diagnosticsOffset + 4u * index;
  diagnostics[base] = vorticity;
  diagnostics[base + 1u] = divergence;
  diagnostics[base + 2u] = okuboWeiss;
  diagnostics[base + 3u] = qCriterion;
  swirlingStrength[swirlingStrengthOffset + index] = swirling;
  validity[validityOffset + index] = 1u;
`;
