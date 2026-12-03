// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SMALLEST_SYMMETRIC_EIGEN_2_WGSL} from '../../analysis-core/kernels/symmetric-eigen-wgsl';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {LCS_AFFINE_DETERMINANT_ERROR_FACTOR} from './variational-lcs-parameters';

export const VARIATIONAL_LCS_FRAME_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
struct LCSFrame {
  origin: vec2f,
  inverse: mat2x2f,
  stepLength: f32,
  eigenvalueGap: f32,
  gradientTolerance: f32,
  minimumCurvature: f32,
  valid: bool,
}

fn finitePair(value: vec2f) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y);
}

fn getLCSFrame() -> LCSFrame {
  var frame: LCSFrame;
  let columnAxis = vec2f(parameters[parametersOffset + 2u], parameters[parametersOffset + 4u]);
  let rowAxis = vec2f(parameters[parametersOffset + 3u], parameters[parametersOffset + 5u]);
  let determinant = parameters[parametersOffset + 6u];
  frame.origin = vec2f(parameters[parametersOffset], parameters[parametersOffset + 1u]);
  frame.stepLength = parameters[parametersOffset + 8u];
  frame.eigenvalueGap = parameters[parametersOffset + 9u];
  frame.gradientTolerance = parameters[parametersOffset + 10u];
  frame.minimumCurvature = parameters[parametersOffset + 11u];
  if (!finitePair(frame.origin) || !finitePair(columnAxis) || !finitePair(rowAxis) ||
      !isFiniteValue(determinant) || determinant == 0.0 ||
      !isFiniteValue(frame.stepLength) || !(frame.stepLength > 0.0) ||
      !isFiniteValue(frame.eigenvalueGap) || frame.eigenvalueGap < 0.0 || frame.eigenvalueGap > 1.0 ||
      !isFiniteValue(frame.gradientTolerance) || frame.gradientTolerance < 0.0 ||
      !isFiniteValue(frame.minimumCurvature) || frame.minimumCurvature < 0.0) {
    return frame;
  }
  // CPU packing rounds the difference of the binary64 products once. Allow the GPU's float32
  // product and subtraction rounding, but require a determinant larger than that error bound.
  let diagonalProduct = columnAxis.x * rowAxis.y;
  let crossProduct = rowAxis.x * columnAxis.y;
  let reconstructed = diagonalProduct - crossProduct;
  let determinantError = max(abs(diagonalProduct), abs(crossProduct)) * ${LCS_AFFINE_DETERMINANT_ERROR_FACTOR};
  if (!isFiniteValue(reconstructed) || !(abs(determinant) > determinantError) ||
      !(abs(determinant - reconstructed) <= determinantError)) { return frame; }
  let inverseColumn = vec2f(rowAxis.y, -columnAxis.y) / determinant;
  let inverseRow = vec2f(-rowAxis.x, columnAxis.x) / determinant;
  let columnStep = frame.stepLength * vec2f(inverseColumn.x, inverseRow.x);
  let rowStep = frame.stepLength * vec2f(inverseColumn.y, inverseRow.y);
  frame.inverse = mat2x2f(inverseColumn, inverseRow);
  // Allow two float32 ulps for the GPU calculation of a packed half-cell step.
  frame.valid = finitePair(inverseColumn) && finitePair(inverseRow) &&
    length(columnStep) <= 0.50000012 && length(rowStep) <= 0.50000012;
  return frame;
}

fn hasDistinctAxes(values: vec2f, frame: LCSFrame) -> bool {
  return values.y - values.x > frame.eigenvalueGap * values.y;
}`;

export function getLCSEigenWGSL(hasValidity: boolean): string {
  return /* wgsl */ `
${VARIATIONAL_LCS_FRAME_WGSL}
${GET_NAN_WGSL}
${SMALLEST_SYMMETRIC_EIGEN_2_WGSL}

struct LCSEigensystem {
  values: vec2f,
  directions: vec4f,
}

fn getEndpoint(cell: u32) -> vec2f {
  ${hasValidity ? 'if (inputValidity[inputValidityOffset + cell] == 0u) { return vec2f(getNaN()); }' : ''}
  let offset = flowPositionsOffset + 2u * cell;
  return vec2f(flowPositions[offset], flowPositions[offset + 1u]);
}

fn getLCSEigensystem(cell: u32, frame: LCSFrame) -> LCSEigensystem {
  let missing = LCSEigensystem(vec2f(getNaN()), vec4f(getNaN()));
  let column = cell % WIDTH;
  let row = cell / WIDTH;
  if (!frame.valid || column == 0u || column + 1u == WIDTH || row == 0u || row + 1u == HEIGHT) {
    return missing;
  }
  let left = getEndpoint(cell - 1u);
  let right = getEndpoint(cell + 1u);
  let rowMinus = getEndpoint(cell - WIDTH);
  let rowPlus = getEndpoint(cell + WIDTH);
  if (!finitePair(getEndpoint(cell)) || !finitePair(left) || !finitePair(right) ||
      !finitePair(rowMinus) || !finitePair(rowPlus)) {
    return missing;
  }

  // D with respect to world coordinates is D with respect to pixels times the inverse affine.
  let pixelGradient = mat2x2f(0.5 * right - 0.5 * left, 0.5 * rowPlus - 0.5 * rowMinus);
  let gradient = pixelGradient * frame.inverse;
  if (!finitePair(gradient[0]) || !finitePair(gradient[1])) { return missing; }
  let componentMaximum = max(abs(gradient[0]), abs(gradient[1]));
  let scale = max(max(componentMaximum.x, componentMaximum.y), 1.17549435e-38);
  let columnGradient = gradient[0] / scale;
  let rowGradient = gradient[1] / scale;
  let first = dot(columnGradient, columnGradient);
  let crossTerm = dot(columnGradient, rowGradient);
  let second = dot(rowGradient, rowGradient);
  let smallest = getSmallestSymmetricEigen2(first, crossTerm, second);
  let tangent = smallest.vector;
  let normal = vec2f(-tangent.y, tangent.x);
  let normalizedMaximum = length(normal.x * columnGradient + normal.y * rowGradient);
  if (!(normalizedMaximum > 0.0)) {
    return LCSEigensystem(vec2f(0.0), vec4f(getNaN()));
  }
  let maximumStretch = normalizedMaximum * scale;
  // The product of the two singular values is abs(det J). This avoids cancellation in
  // lambda1 when the small singular value is orders of magnitude below the large one.
  let absoluteArea = abs(determinant(mat2x2f(columnGradient, rowGradient)));
  let minimumStretch = (absoluteArea / normalizedMaximum) * scale;
  let maximum = maximumStretch * maximumStretch;
  let minimum = min(maximum, minimumStretch * minimumStretch);
  let values = vec2f(minimum, maximum);
  if (!finitePair(values)) { return missing; }
  var directions = vec4f(getNaN());
  if (hasDistinctAxes(values, frame)) { directions = vec4f(tangent, normal); }
  return LCSEigensystem(values, directions);
}`;
}

export const VARIATIONAL_LCS_EIGEN_BODY = /* wgsl */ `
  let eigensystem = getLCSEigensystem(index, getLCSFrame());
  let valueOffset = eigenvaluesOffset + 2u * index;
  eigenvalues[valueOffset] = eigensystem.values.x;
  eigenvalues[valueOffset + 1u] = eigensystem.values.y;
  let directionOffset = eigenvectorsOffset + 4u * index;
  eigenvectors[directionOffset] = eigensystem.directions.x;
  eigenvectors[directionOffset + 1u] = eigensystem.directions.y;
  eigenvectors[directionOffset + 2u] = eigensystem.directions.z;
  eigenvectors[directionOffset + 3u] = eigensystem.directions.w;`;

const VARIATIONAL_LCS_CONDITION_WGSL = /* wgsl */ `
struct LCSDerivatives {
  gradient: vec2f,
  hessian: vec3f,
}

fn getEigenvalues(cell: u32) -> vec2f {
  let offset = eigenvaluesOffset + 2u * cell;
  return vec2f(eigenvalues[offset], eigenvalues[offset + 1u]);
}

fn getTangent(cell: u32) -> vec2f {
  let offset = eigenvectorsOffset + 4u * cell;
  return vec2f(eigenvectors[offset], eigenvectors[offset + 1u]);
}

// 0: rejected, 1: passes, 2: derivatives unavailable in this precision.
fn classifyLCS(values: vec2f, tangent: vec2f, differential: LCSDerivatives, frame: LCSFrame) -> u32 {
  if (!(values.x > 0.0) || !(values.y > 1.0) || !hasDistinctAxes(values, frame)) { return 0u; }
  if (!finitePair(tangent)) { return 2u; }
  // Contract the pixel-space derivatives along the physical normal transformed by A^-1.
  // Equivalently, grad_world = A^-T grad_pixel and H_world = A^-T H_pixel A^-1.
  let normal = frame.inverse * vec2f(-tangent.y, tangent.x);
  let normalGradient = dot(differential.gradient, normal);
  let projectedHessian = vec2f(
    dot(differential.hessian.xy, normal),
    dot(differential.hessian.yz, normal)
  );
  let curvature = dot(normal, projectedHessian);
  if (!isFiniteValue(normalGradient) || !isFiniteValue(curvature)) { return 2u; }
  return u32(abs(normalGradient) <= frame.gradientTolerance && curvature < -frame.minimumCurvature);
}`;

export const VARIATIONAL_LCS_RIDGE_WGSL = /* wgsl */ `
${VARIATIONAL_LCS_FRAME_WGSL}
${VARIATIONAL_LCS_CONDITION_WGSL}
${GET_NAN_WGSL}

fn getMaximumEigenvalue(cell: u32) -> f32 {
  return eigenvalues[eigenvaluesOffset + 2u * cell + 1u];
}

fn getDerivatives(cell: u32) -> LCSDerivatives {
  let center = getMaximumEigenvalue(cell);
  let left = getMaximumEigenvalue(cell - 1u);
  let right = getMaximumEigenvalue(cell + 1u);
  let rowMinus = getMaximumEigenvalue(cell - WIDTH);
  let rowPlus = getMaximumEigenvalue(cell + WIDTH);
  let upperLeft = getMaximumEigenvalue(cell - WIDTH - 1u);
  let upperRight = getMaximumEigenvalue(cell - WIDTH + 1u);
  let lowerLeft = getMaximumEigenvalue(cell + WIDTH - 1u);
  let lowerRight = getMaximumEigenvalue(cell + WIDTH + 1u);
  if (!isFiniteValue(center) || !isFiniteValue(left) || !isFiniteValue(right) ||
      !isFiniteValue(rowMinus) || !isFiniteValue(rowPlus) ||
      !isFiniteValue(upperLeft) || !isFiniteValue(upperRight) ||
      !isFiniteValue(lowerLeft) || !isFiniteValue(lowerRight)) {
    return LCSDerivatives(vec2f(getNaN()), vec3f(getNaN()));
  }
  let gradient = vec2f(0.5 * (right - left), 0.5 * (rowPlus - rowMinus));
  let mixed = 0.25 * (lowerRight - lowerLeft) - 0.25 * (upperRight - upperLeft);
  return LCSDerivatives(gradient, vec3f((right - center) + (left - center),
    mixed, (rowPlus - center) + (rowMinus - center)));
}`;

export const VARIATIONAL_LCS_RIDGE_BODY = /* wgsl */ `
  let offset = derivativesOffset + 5u * index;
  conditionMask[conditionMaskOffset + index] = 0u;
  conditionValidity[conditionValidityOffset + index] = 0u;
  derivatives[offset] = getNaN();
  let column = index % WIDTH;
  let row = index / WIDTH;
  if (column < 2u || column + 2u >= WIDTH || row < 2u || row + 2u >= HEIGHT) { return; }
  let frame = getLCSFrame();
  if (!frame.valid) { return; }
  let differential = getDerivatives(index);
  if (!finitePair(differential.gradient) || !finitePair(differential.hessian.xy) ||
      !isFiniteValue(differential.hessian.z)) { return; }
  derivatives[offset] = differential.gradient.x;
  derivatives[offset + 1u] = differential.gradient.y;
  derivatives[offset + 2u] = differential.hessian.x;
  derivatives[offset + 3u] = differential.hessian.y;
  derivatives[offset + 4u] = differential.hessian.z;
  let classification = classifyLCS(getEigenvalues(index), getTangent(index), differential, frame);
  conditionMask[conditionMaskOffset + index] = u32(classification == 1u);
  conditionValidity[conditionValidityOffset + index] = u32(classification != 2u);`;

export const VARIATIONAL_LCS_TRACE_WGSL = /* wgsl */ `
${VARIATIONAL_LCS_FRAME_WGSL}
${VARIATIONAL_LCS_CONDITION_WGSL}

fn alignLCS(direction: vec2f, heading: vec2f) -> vec2f {
  return select(direction, -direction, dot(direction, heading) < 0.0);
}

fn getTraceDirection(rawPixel: vec2f, heading: vec2f, frame: LCSFrame) -> vec2f {
  let minimum = vec2f(2.0);
  let maximum = vec2f(f32(WIDTH - 3u), f32(HEIGHT - 3u));
  // The inverse affine can round an exact boundary center a few ulps outside the grid.
  let boundaryRoundoff = 4.76837158203125e-7;
  if (!finitePair(rawPixel) || any(rawPixel < minimum - boundaryRoundoff * minimum) ||
      any(rawPixel > maximum + boundaryRoundoff * maximum)) { return vec2f(0.0); }
  let pixel = clamp(rawPixel, minimum, maximum);
  let lower = vec2u(floor(pixel));
  let fraction = pixel - vec2f(lower);
  var tangent = vec2f(0.0);
  var firstTangent = vec2f(0.0);
  var values = vec2f(0.0);
  var differential: LCSDerivatives;
  for (var corner = 0u; corner < 4u; corner++) {
    let delta = vec2u(corner % 2u, corner / 2u);
    let weights = select(vec2f(1.0) - fraction, fraction, delta != vec2u(0u));
    let weight = weights.x * weights.y;
    if (weight == 0.0) { continue; }
    let cell = (lower.y + delta.y) * WIDTH + lower.x + delta.x;
    let cellTangent = getTangent(cell);
    let cellValues = getEigenvalues(cell);
    let offset = derivativesOffset + 5u * cell;
    let firstDerivative = derivatives[offset];
    if (!finitePair(cellTangent) || !(cellValues.x > 0.0) || !isFiniteValue(firstDerivative)) {
      return vec2f(0.0);
    }
    if (all(firstTangent == vec2f(0.0))) { firstTangent = cellTangent; }
    // A common open 45-degree cone, modulo sign, rules out perpendicular contributors and
    // prevents averaging sorted eigenpairs across an unresolved exchange of axes.
    if (!(abs(dot(cellTangent, firstTangent)) > 0.7071068)) { return vec2f(0.0); }
    tangent += weight * alignLCS(cellTangent, firstTangent);
    values += weight * cellValues;
    differential.gradient += weight * vec2f(firstDerivative, derivatives[offset + 1u]);
    differential.hessian += weight * vec3f(derivatives[offset + 2u],
      derivatives[offset + 3u], derivatives[offset + 4u]);
  }
  let magnitude = length(tangent);
  if (!(magnitude > 1e-6) || !finitePair(values)) { return vec2f(0.0); }
  let direction = alignLCS(tangent / magnitude, heading);
  if (classifyLCS(values, direction, differential, frame) != 1u) { return vec2f(0.0); }
  return direction;
}

fn storeTracePoint(base: u32, slot: u32, position: vec2f) {
  let offset = base + 2u + 2u * slot;
  traceRows[offset] = position.x;
  traceRows[offset + 1u] = position.y;
}

// Returns accepted steps and two stopping flags: budget exhausted (bit 0), numerical stall (bit 1).
fn traceLCSBranch(
  base: u32, seed: vec2f, startPixel: vec2f, initialDirection: vec2f, forward: bool, frame: LCSFrame
) -> vec2u {
  var displacement = vec2f(0.0);
  var position = seed;
  var direction = initialDirection;
  var accepted = 0u;
  // One lookahead distinguishes an exhausted budget from a natural stop on the final step.
  for (var iteration = 0u; iteration <= MAXIMUM_ITERATIONS; iteration++) {
    let midpoint = startPixel + frame.inverse * (displacement + 0.5 * frame.stepLength * direction);
    if (!finitePair(midpoint)) { return vec2u(accepted, 2u); }
    let midpointDirection = getTraceDirection(midpoint, direction, frame);
    if (all(midpointDirection == vec2f(0.0))) { break; }
    let nextDisplacement = displacement + frame.stepLength * midpointDirection;
    let nextPixel = startPixel + frame.inverse * nextDisplacement;
    if (!finitePair(nextPixel)) { return vec2u(accepted, 2u); }
    let nextDirection = getTraceDirection(nextPixel, midpointDirection, frame);
    if (all(nextDirection == vec2f(0.0))) { break; }
    let nextPosition = seed + nextDisplacement;
    if (!finitePair(nextPosition) || all(displacement == nextDisplacement) ||
        all(position == nextPosition)) { return vec2u(accepted, 2u); }
    if (iteration == MAXIMUM_ITERATIONS) { return vec2u(accepted, 1u); }
    accepted++;
    let slot = select(MAXIMUM_ITERATIONS - accepted, MAXIMUM_ITERATIONS + accepted, forward);
    storeTracePoint(base, slot, nextPosition);
    displacement = nextDisplacement;
    position = nextPosition;
    direction = nextDirection;
  }
  return vec2u(accepted, 0u);
}`;

export const VARIATIONAL_LCS_TRACE_BODY = /* wgsl */ `
  pointCounts[pointCountsOffset + index] = 0u;
  iterationCodes[iterationCodesOffset + index] = 0u;
  let base = traceRowsOffset + TRACE_WORD_STRIDE * index;
  traceRows[base + 1u] = 0.0;
  let frame = getLCSFrame();
  if (!frame.valid) { return; }
  let seedOffset = seedsOffset + 2u * index;
  let seed = vec2f(seeds[seedOffset], seeds[seedOffset + 1u]);
  let pixel = frame.inverse * (seed - frame.origin);
  let direction = getTraceDirection(pixel, vec2f(0.0), frame);
  if (all(direction == vec2f(0.0))) { return; }
  storeTracePoint(base, MAXIMUM_ITERATIONS, seed);
  let backward = traceLCSBranch(base, seed, pixel, -direction, false, frame);
  let forward = traceLCSBranch(base, seed, pixel, direction, true, frame);
  traceRows[base] = f32(backward.x);
  let outcomes = forward.y | backward.y;
  traceRows[base + 1u] = f32(u32((outcomes & 2u) != 0u));
  let acceptedStepCount = backward.x + forward.x;
  pointCounts[pointCountsOffset + index] = select(0u, acceptedStepCount + 1u, acceptedStepCount != 0u);
  // If either branch has a limit flag it also has the maximum possible iteration count.
  iterationCodes[iterationCodesOffset + index] = 2u * max(forward.x, backward.x) + (outcomes & 1u);`;

export const VARIATIONAL_LCS_SCATTER_WGSL = /* wgsl */ `
fn getPreviousPointEnd(seed: u32) -> u32 {
  if (seed == 0u) { return 0u; }
  return pointEnds[pointEndsOffset + seed - 1u];
}

fn getPreviousRank(seed: u32) -> u32 {
  if (seed == 0u) { return 0u; }
  return lineRanks[lineRanksOffset + seed - 1u];
}

fn fitsResult(rank: u32, pointEnd: u32) -> bool {
  return rank <= LINE_CAPACITY && pointEnd <= VERTEX_CAPACITY;
}`;
