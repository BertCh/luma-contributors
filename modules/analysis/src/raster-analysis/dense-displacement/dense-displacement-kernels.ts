// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getDenseCholeskyWGSL} from '../../analysis-core/kernels/dense-solve-wgsl';
import {SMALLEST_SYMMETRIC_EIGEN_2_WGSL} from '../../analysis-core/kernels/symmetric-eigen-wgsl';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  DENSE_DISPLACEMENT_LINEARIZATION_WORD_COUNT,
  DENSE_DISPLACEMENT_MOMENT_WORD_COUNT
} from './dense-displacement-parameters';

export const DENSE_GRID_WGSL = /* wgsl */ `
override WIDTH: u32;
override HEIGHT: u32;

fn cellPosition(index: u32) -> vec2<i32> {
  return vec2<i32>(i32(index % WIDTH), i32(index / WIDTH));
}

fn cellIndex(position: vec2<i32>) -> u32 {
  return u32(position.y) * WIDTH + u32(position.x);
}

fn boundDisplacement(value: vec2<f32>) -> vec2<f32> {
  let maximum = vec2<f32>(f32(HEIGHT - 1u), f32(WIDTH - 1u));
  return clamp(value, -maximum, maximum);
}

fn clampCell(position: vec2<i32>) -> vec2<i32> {
  return clamp(position, vec2<i32>(0), vec2<i32>(i32(WIDTH) - 1, i32(HEIGHT) - 1));
}
`;

export const DENSE_FINITE_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
fn missingValue() -> f32 {
  var missingBits = 0x7fc00000u;
  return bitcast<f32>(missingBits);
}
`;

export const DENSE_UPSAMPLE_WGSL = /* wgsl */ `
override COARSE_WIDTH: u32;
override COARSE_HEIGHT: u32;

fn coarseFlow(position: vec2<u32>) -> vec2<f32> {
  let address = coarseOffset + 2u * (position.y * COARSE_WIDTH + position.x);
  return vec2<f32>(coarse[address], coarse[address + 1u]);
}
`;

export const DENSE_UPSAMPLE_BODY = /* wgsl */ `
  let position = vec2<u32>(cellPosition(index));
  let fineSpan = vec2<u32>(WIDTH - 1u, HEIGHT - 1u);
  let coarseSpan = vec2<u32>(COARSE_WIDTH - 1u, COARSE_HEIGHT - 1u);
  // Endpoint-aligned nearest index. Integer rounding gives exact half-up ties on both axes.
  let nearest = (2u * position * coarseSpan + fineSpan) / (2u * fineSpan);
  let scale = vec2<f32>(f32(HEIGHT) / f32(COARSE_HEIGHT), f32(WIDTH) / f32(COARSE_WIDTH));
  let result = boundDisplacement(scale * coarseFlow(nearest));
  flow[flowOffset + 2u * index] = result.x;
  flow[flowOffset + 2u * index + 1u] = result.y;
`;

export const DENSE_MEDIAN_BODY = /* wgsl */ `
  let position = cellPosition(index);
  var values: array<vec2<f32>, 9>;
  // Insertion sort each component independently over the fixed 3x3 neighborhood.
  var count = 0u;
  for (var rowDelta = -1; rowDelta <= 1; rowDelta++) {
    for (var columnDelta = -1; columnDelta <= 1; columnDelta++) {
      let address = flowOffset + 2u * cellIndex(clampCell(position + vec2<i32>(columnDelta, rowDelta)));
      let value = vec2<f32>(flow[address], flow[address + 1u]);
      var cursor = count;
      var remaining = value;
      for (var order = 0u; order < 9u; order++) {
        if (cursor == 0u) { break; }
        let previous = values[cursor - 1u];
        values[cursor] = max(remaining, previous);
        remaining = min(remaining, previous);
        cursor -= 1u;
      }
      values[0] = remaining;
      count += 1u;
    }
  }
  filtered[filteredOffset + 2u * index] = values[4].x;
  filtered[filteredOffset + 2u * index + 1u] = values[4].y;
`;

export const DENSE_BILINEAR_WGSL = /* wgsl */ `
fn interpolate(first: f32, second: f32, ratio: f32) -> f32 {
  // A missing value with exactly zero interpolation weight does not invalidate the result.
  if (ratio == 0.0) { return first; }
  if (!isFiniteValue(first) || !isFiniteValue(second)) { return missingValue(); }
  return mix(first, second, ratio);
}

fn sampleDenseImage(position: vec2<f32>, dimensions: vec2<u32>, movingBand: bool) -> f32 {
  let maximum = dimensions - vec2<u32>(1u);
  let bounded = clamp(position, vec2<f32>(0.0), vec2<f32>(maximum));
  let lower = vec2<u32>(floor(bounded));
  let upper = min(lower + vec2<u32>(1u), maximum);
  let ratio = fract(bounded);
  let upperRow = interpolate(
    denseImageValue(lower.y * dimensions.x + lower.x, movingBand),
    denseImageValue(lower.y * dimensions.x + upper.x, movingBand), ratio.x);
  if (ratio.y == 0.0) { return upperRow; }
  let lowerRow = interpolate(
    denseImageValue(upper.y * dimensions.x + lower.x, movingBand),
    denseImageValue(upper.y * dimensions.x + upper.x, movingBand), ratio.x);
  return interpolate(upperRow, lowerRow, ratio.y);
}
`;

export const DENSE_WARP_WGSL = /* wgsl */ `
fn denseImageValue(index: u32, movingBand: bool) -> f32 {
  _ = movingBand;
  return moving[movingOffset + index];
}
${DENSE_BILINEAR_WGSL}
`;

export const DENSE_WARP_BODY = /* wgsl */ `
  let flowAddress = flowOffset + 2u * index;
  let displacement = vec2<f32>(flow[flowAddress + 1u], flow[flowAddress]);
  warped[warpedOffset + index] = sampleDenseImage(vec2<f32>(cellPosition(index)) + displacement, vec2<u32>(WIDTH, HEIGHT), true);
`;

// Seven scalar channels: the normal coefficients, right-hand side, support, and shared exponent.
const DENSE_MOMENT_WGSL = /* wgsl */ `
const MOMENT_WORDS: u32 = ${DENSE_DISPLACEMENT_MOMENT_WORD_COUNT}u;

struct LocalMoments {
  normal: vec3<f32>,
  rightHandSide: vec2<f32>,
  support: f32,
  exponent: i32,
}

fn emptyMoments() -> LocalMoments {
  return LocalMoments(vec3<f32>(0.0), vec2<f32>(0.0), 0.0, 0);
}
`;

export const DENSE_WRITE_MOMENT_WGSL = /* wgsl */ `
fn writeMoments(index: u32, moments: LocalMoments) {
  let address = destinationOffset + MOMENT_WORDS * index;
  destination[address] = moments.normal.x;
  destination[address + 1u] = moments.normal.y;
  destination[address + 2u] = moments.normal.z;
  destination[address + 3u] = moments.rightHandSide.x;
  destination[address + 4u] = moments.rightHandSide.y;
  destination[address + 5u] = moments.support;
  destination[address + 6u] = f32(moments.exponent);
}
`;

const DENSE_LINEARIZATION_WGSL = /* wgsl */ `
const LINEARIZATION_WORDS: u32 = ${DENSE_DISPLACEMENT_LINEARIZATION_WORD_COUNT}u;

struct LocalLinearization {
  gradient: vec2<f32>,
  error: f32,
  support: f32,
  exponent: i32,
}
`;

export const DENSE_READ_LINEARIZATION_WGSL = /* wgsl */ `
${DENSE_LINEARIZATION_WGSL}
fn readLinearization(index: u32) -> LocalLinearization {
  let address = linearizationOffset + LINEARIZATION_WORDS * index;
  return LocalLinearization(vec2<f32>(linearization[address], linearization[address + 1u]),
    linearization[address + 2u], linearization[address + 3u], i32(linearization[address + 4u]));
}
`;

export const DENSE_PRODUCTS_WGSL = /* wgsl */ `
${DENSE_LINEARIZATION_WGSL}
fn writeLinearization(index: u32, value: LocalLinearization) {
  let address = linearizationOffset + LINEARIZATION_WORDS * index;
  linearization[address] = value.gradient.x;
  linearization[address + 1u] = value.gradient.y;
  linearization[address + 2u] = value.error;
  linearization[address + 3u] = value.support;
  linearization[address + 4u] = f32(value.exponent);
}
override INCLUDE_RESIDUAL: u32;

fn warpedValue(position: vec2<i32>) -> f32 {
  return warped[warpedOffset + cellIndex(position)];
}

fn linearize(index: u32) -> LocalLinearization {
  let position = cellPosition(index);
  let referenceValue = reference[referenceOffset + index];
  let movingCenter = warped[warpedOffset + index];
  let before = clampCell(position - vec2<i32>(1));
  let after = clampCell(position + vec2<i32>(1));
  let top = warpedValue(vec2<i32>(position.x, before.y));
  let bottom = warpedValue(vec2<i32>(position.x, after.y));
  let left = warpedValue(vec2<i32>(before.x, position.y));
  let right = warpedValue(vec2<i32>(after.x, position.y));
  if (!(isFiniteValue(referenceValue) && isFiniteValue(movingCenter) &&
      isFiniteValue(top) && isFiniteValue(bottom) &&
      isFiniteValue(left) && isFiniteValue(right))) {
    return LocalLinearization(vec2<f32>(0.0), 0.0, 0.0, 0);
  }
  // Scale operands before subtracting or multiplying. Keeping their magnitudes within 2^32
  // leaves headroom for the flow-weighted error and for accumulating normal products.
  var magnitude = max(max(abs(top), abs(bottom)), max(abs(left), abs(right)));
  if (INCLUDE_RESIDUAL != 0u) {
    magnitude = max(magnitude, max(abs(referenceValue), abs(movingCenter)));
  }
  var exponent = 0;
  var scale = 1.0;
  if (magnitude >= 4294967296.0) {
    exponent = frexp(magnitude).exp - 32;
    scale = ldexp(1.0, -exponent);
  }
  let rowGradient = (bottom * scale - top * scale) / f32(after.y - before.y);
  let columnGradient = (right * scale - left * scale) / f32(after.x - before.x);
  // A flat cell carries valid support without imposing a scale on its neighbors.
  if (rowGradient == 0.0 && columnGradient == 0.0) {
    return LocalLinearization(vec2<f32>(0.0), 0.0, 1.0, 0);
  }
  let gradient = vec2<f32>(rowGradient, columnGradient);
  var error = 0.0;
  if (INCLUDE_RESIDUAL != 0u) {
    let flowAddress = flowOffset + 2u * index;
    let displacement = vec2<f32>(flow[flowAddress], flow[flowAddress + 1u]);
    error = dot(gradient, displacement) + (referenceValue * scale - movingCenter * scale);
  }
  return LocalLinearization(gradient, error, 1.0, exponent);
}
`;

export const DENSE_HORIZONTAL_MOMENTS_WGSL = /* wgsl */ `
${DENSE_READ_LINEARIZATION_WGSL}
fn readMoments(index: u32) -> LocalMoments {
  let value = readLinearization(index);
  let gradient = value.gradient;
  return LocalMoments(vec3<f32>(gradient.x * gradient.x, gradient.x * gradient.y,
    gradient.y * gradient.y), gradient * value.error, value.support, value.exponent);
}
`;

export const DENSE_VERTICAL_MOMENTS_WGSL = /* wgsl */ `
fn readMoments(index: u32) -> LocalMoments {
  let address = sourceOffset + MOMENT_WORDS * index;
  return LocalMoments(vec3<f32>(source[address], source[address + 1u], source[address + 2u]),
    vec2<f32>(source[address + 3u], source[address + 4u]), source[address + 5u],
    i32(source[address + 6u]));
}
`;

export const DENSE_INTEGRATION_WGSL = /* wgsl */ `
${DENSE_MOMENT_WGSL}
override HORIZONTAL: u32;

fn mirrorCoordinate(coordinate: i32, side: i32) -> i32 {
  let period = 2 * (side - 1);
  let wrappedCoordinate = ((coordinate % period) + period) % period;
  return min(wrappedCoordinate, period - wrappedCoordinate);
}

fn rescaleMoments(moments: LocalMoments, shift: i32) -> LocalMoments {
  let normalShift = vec3<i32>(shift);
  let residualShift = vec2<i32>(shift);
  return LocalMoments(ldexp(ldexp(moments.normal, normalShift), normalShift),
    ldexp(ldexp(moments.rightHandSide, residualShift), residualShift),
    moments.support, moments.exponent);
}

fn integrate(index: u32) -> LocalMoments {
  let position = cellPosition(index);
  var accumulated = emptyMoments();
  // WINDOW_RADIUS is at most 31, independent of the raster size.
  for (var delta = -WINDOW_RADIUS; delta <= WINDOW_RADIUS; delta++) {
    var neighbor = position;
    if (HORIZONTAL != 0u) {
      neighbor.x = mirrorCoordinate(position.x + delta, i32(WIDTH));
    } else {
      neighbor.y = mirrorCoordinate(position.y + delta, i32(HEIGHT));
    }
    var moments = readMoments(cellIndex(neighbor));
    let weight = WINDOW_WEIGHTS[u32(delta + WINDOW_RADIUS)];
    // Re-express both sums in the larger intensity scale before applying the window weight.
    let exponent = max(accumulated.exponent, moments.exponent);
    let previousShift = accumulated.exponent - exponent;
    let nextShift = moments.exponent - exponent;
    if (previousShift != 0) {
      accumulated = rescaleMoments(accumulated, previousShift);
    }
    if (nextShift != 0) {
      moments = rescaleMoments(moments, nextShift);
    }
    accumulated.normal += weight * moments.normal;
    accumulated.rightHandSide += weight * moments.rightHandSide;
    accumulated.exponent = exponent;
    accumulated.support += weight * moments.support;
  }
  return accumulated;
}
`;

export const DENSE_SOLVE_WGSL = /* wgsl */ `
${getDenseCholeskyWGSL(2)}

// Subtract the fitted dominant gradient before forming any products. For nearly parallel
// columns this keeps the small independent component instead of subtracting two large moments.
fn solveNearParallel(index: u32, moments: LocalMoments, threshold: f32) -> vec2<f32> {
  let rowDominates = moments.normal.x >= moments.normal.z;
  let slope = moments.normal.y / max(moments.normal.x, moments.normal.z);
  let position = cellPosition(index);
  var normal = vec3<f32>(0.0);
  var rightHandSide = vec2<f32>(0.0);
  for (var rowDelta = -WINDOW_RADIUS; rowDelta <= WINDOW_RADIUS; rowDelta++) {
    let row = mirrorCoordinate(position.y + rowDelta, i32(HEIGHT));
    let rowWeight = WINDOW_WEIGHTS[u32(rowDelta + WINDOW_RADIUS)];
    for (var columnDelta = -WINDOW_RADIUS; columnDelta <= WINDOW_RADIUS; columnDelta++) {
      let column = mirrorCoordinate(position.x + columnDelta, i32(WIDTH));
      let value = readLinearization(cellIndex(vec2<i32>(column, row)));
      let ordered = select(value.gradient.yx, value.gradient, rowDominates);
      let shift = value.exponent - moments.exponent;
      let first = ldexp(ordered.x, shift);
      let second = ldexp(fma(-slope, ordered.x, ordered.y), shift);
      let error = ldexp(value.error, shift);
      let weight = rowWeight * WINDOW_WEIGHTS[u32(columnDelta + WINDOW_RADIUS)];
      normal += weight * vec3<f32>(first * first, first * second, second * second);
      rightHandSide += weight * vec2<f32>(first * error, second * error);
    }
  }
  return solveNormalSystem(normal / moments.support, rightHandSide / moments.support,
    threshold, slope, rowDominates);
}

fn solveNormalSystem(normal: vec3<f32>, rightHandSide: vec2<f32>, threshold: f32,
    slope: f32, rowDominates: bool) -> vec2<f32> {
  if (!(normal.x > 0.0 && normal.z > 0.0)) { return vec2<f32>(0.0); }
  let rowLength = sqrt(normal.x);
  let columnLength = sqrt(normal.z);
  let correlation = (normal.y / rowLength) / columnLength;
  let independent = 1.0 - correlation * correlation;
  if (!(independent > 0.0 && rowLength * columnLength * sqrt(independent) >= threshold)) {
    return vec2<f32>(0.0);
  }
  var matrix = array<f32, 4>(normal.x, normal.y, normal.y, normal.z);
  var solution = array<f32, 2>(rightHandSide.x, rightHandSide.y);
  var factorization = factorDenseCholesky_2(&matrix, 2u, true, 0.0);
  if (factorization.status != 0u || !solveDenseCholesky_2(&matrix, &factorization, &solution)) {
    return vec2<f32>(0.0);
  }
  let flow = vec2<f32>(solution[0] - slope * solution[1], solution[1]);
  return select(flow.yx, flow, rowDominates);
}

fn solveDisplacement(index: u32, moments: LocalMoments) -> vec2<f32> {
  if (!(moments.support > 0.0)) { return vec2<f32>(0.0); }
  let normal = moments.normal / moments.support;
  if (!(normal.x > 0.0 && normal.z > 0.0)) {
    return vec2<f32>(0.0);
  }
  // Test dependence in the equilibrated system. A small axis variance on its own is recoverable.
  let rowLength = sqrt(normal.x);
  let columnLength = sqrt(normal.z);
  let correlation = (normal.y / rowLength) / columnLength;
  let independent = 1.0 - correlation * correlation;
  let threshold = ldexp(ldexp(1e-7, -moments.exponent), -moments.exponent);
  if (!(independent > 1e-6)) {
    return solveNearParallel(index, moments, threshold);
  }
  return solveNormalSystem(normal, moments.rightHandSide / moments.support, threshold, 0.0, true);
}
`;

export const DENSE_SOLVE_BODY = /* wgsl */ `
  let address = flowOffset + 2u * index;
  let previous = vec2<f32>(flow[address], flow[address + 1u]);
  let next = boundDisplacement(solveDisplacement(index, integrate(index)));
  flow[address] = next.x;
  flow[address + 1u] = next.y;
  let suppliedTolerance = parameters[parametersOffset];
  var tolerance = DEFAULT_TOLERANCE;
  if (isFiniteValue(suppliedTolerance)) {
    tolerance = clamp(suppliedTolerance, 0.0, MAXIMUM_TOLERANCE);
  }
  // The shared raster iteration gate consumes this exact parallel any-change flag.
  if (any(abs(next - previous) > vec2<f32>(tolerance)) && atomicLoad(&status[statusOffset]) == 0u) {
    atomicOr(&status[statusOffset], 1u);
  }
`;

export const DENSE_PUBLISH_FLOW_BODY = /* wgsl */ `
  let flowAddress = flowOffset + 2u * index;
  let pixels = vec2<f32>(flow[flowAddress], flow[flowAddress + 1u]);
  let columnAxis = vec2<f32>(parameters[parametersOffset + 1u], parameters[parametersOffset + 3u]);
  let rowAxis = vec2<f32>(parameters[parametersOffset + 2u], parameters[parametersOffset + 4u]);
  let world = pixels.y * columnAxis + pixels.x * rowAxis;
  let valid = summary[summaryOffset + 2u] == 0u &&
    isFiniteValue(reference[referenceOffset + index]) &&
    isFiniteValue(warped[warpedOffset + index]) &&
    isFiniteValue(world.x) && isFiniteValue(world.y);
  let missingVector = vec2<f32>(missingValue());
  let outputPixels = select(missingVector, pixels, valid);
  let outputWorld = select(missingVector, world, valid);
  pixelDisplacement[pixelDisplacementOffset + index * 2u] = outputPixels.x;
  pixelDisplacement[pixelDisplacementOffset + index * 2u + 1u] = outputPixels.y;
  worldDisplacement[worldDisplacementOffset + index * 2u] = outputWorld.x;
  worldDisplacement[worldDisplacementOffset + index * 2u + 1u] = outputWorld.y;
  validity[validityOffset + index] = u32(valid);
`;

export const DENSE_CONFIDENCE_WGSL = /* wgsl */ `
${SMALLEST_SYMMETRIC_EIGEN_2_WGSL}

fn displacementConfidence(moments: LocalMoments) -> f32 {
  if (!(moments.support > 0.0)) { return 0.0; }
  let normal = moments.normal / moments.support;
  if (!(isFiniteValue(normal.x) && isFiniteValue(normal.y) && isFiniteValue(normal.z))) {
    return 0.0;
  }
  let eigenvalue = max(0.0, getSmallestSymmetricEigen2(normal.x, normal.y, normal.z).value);
  // A two-stage reconstruction also handles intensity exponents above half the f32 range.
  let maximumConfidence = 3.402823466e38;
  let limit = ldexp(ldexp(maximumConfidence, -moments.exponent), -moments.exponent);
  if (eigenvalue > limit) { return maximumConfidence; }
  return ldexp(ldexp(eigenvalue, moments.exponent), moments.exponent);
}
`;
