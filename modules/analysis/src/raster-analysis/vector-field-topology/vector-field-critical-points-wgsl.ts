// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {EXACT_ORIENTATION_WGSL} from '../../analysis-core/kernels/exact-orientation-wgsl';
import {GPU_VECTOR_FIELD_CRITICAL_POINT_CLASS as pointClass} from './vector-field-topology-parameters';

// Two three-bit class codes (zero means absent), then the unresolved-cell bit.
export const CRITICAL_POINT_METADATA_WGSL = /* wgsl */ `
const ROOT_CLASS_BITS: u32 = 3u;
const ROOT_CLASS_MASK: u32 = 7u;
const UNRESOLVED_BIT: u32 = 64u;

fn readRootClass(metadata: u32, slot: u32) -> u32 {
  return (metadata >> (ROOT_CLASS_BITS * slot)) & ROOT_CLASS_MASK;
}
`;

export const CRITICAL_POINT_DECLARATIONS = /* wgsl */ `
${EXACT_ORIENTATION_WGSL}
${CRITICAL_POINT_METADATA_WGSL}
const ROOT_GUARD: f32 = 2.0e-6;
// Absolute coefficient error after normalizing each corner component to magnitude <= 1.
// Allow for division (up to 2.5 ULP), differencing corners (deltas of magnitude <= 2),
// and the products and sums in each cross product.
const RESULTANT_CONSTANT_ERROR: f32 = 2.0 * ROOT_GUARD;
const RESULTANT_LINEAR_ERROR: f32 = 6.0 * ROOT_GUARD;
const RESULTANT_QUADRATIC_ERROR: f32 = 6.0 * ROOT_GUARD;

struct CriticalRoot {
  position: vec2f,
  world: vec2f,
  pointClass: u32
}

struct CriticalCell {
  roots: array<CriticalRoot, 2>,
  count: u32,
  unresolved: bool,
  cellOrigin: vec2f
}

struct BilinearCell {
  lowerLeft: vec2f,
  lowerRight: vec2f,
  upperLeft: vec2f,
  upperRight: vec2f
}

fn crossProduct(first: vec2f, second: vec2f) -> f32 {
  return first.x * second.y - first.y * second.x;
}

fn isUsableCell(column: u32, row: u32) -> bool {
  let first = row * WIDTH + column;
  return isVelocityUsable(first) && isVelocityUsable(first + 1u) &&
    isVelocityUsable(first + WIDTH) && isVelocityUsable(first + WIDTH + 1u);
}

fn readCell(column: u32, row: u32) -> BilinearCell {
  let first = row * WIDTH + column;
  return BilinearCell(readVelocity(first), readVelocity(first + 1u),
    readVelocity(first + WIDTH), readVelocity(first + WIDTH + 1u));
}

fn maximumCornerMagnitude(cell: BilinearCell) -> vec2f {
  return max(max(abs(cell.lowerLeft), abs(cell.lowerRight)), max(abs(cell.upperLeft), abs(cell.upperRight)));
}

fn scaleCell(cell: BilinearCell, divisor: vec2f) -> BilinearCell {
  return BilinearCell(cell.lowerLeft / divisor, cell.lowerRight / divisor,
    cell.upperLeft / divisor, cell.upperRight / divisor);
}

fn isZeroVelocity(velocity: vec2f) -> bool {
  return all(velocity == vec2f(0.0));
}

fn getCellDerivatives(cell: BilinearCell, position: vec2f) -> mat2x2f {
  let columnDerivative = mix(cell.lowerRight - cell.lowerLeft,
    cell.upperRight - cell.upperLeft, position.y);
  let rowDerivative = mix(cell.upperLeft - cell.lowerLeft,
    cell.upperRight - cell.lowerRight, position.x);
  return mat2x2f(columnDerivative, rowDerivative);
}

fn hasIsolatedBoundaryRoot(cell: BilinearCell, position: vec2f) -> bool {
  // A nonsingular differential certifies local isolation. Normalize each component separately
  // so a small velocity component does not disappear from the determinant.
  let magnitude = maximumCornerMagnitude(cell);
  if (any(magnitude == vec2f(0.0))) { return false; }
  let derivatives = getCellDerivatives(scaleCell(cell, magnitude), position);
  let determinant = crossProduct(derivatives[0], derivatives[1]);
  return isFiniteValue(determinant) && abs(determinant) > ROOT_GUARD;
}

// Each incident cell uses the derivative of its own interpolant.
fn classifyCriticalRoot(cell: BilinearCell, position: vec2f, row: u32) -> u32 {
  let velocityScale = maxAbsComponent(maximumCornerMagnitude(cell));
  let groundScale = getGroundScale(f32(row) + position.y);
  if (velocityScale == 0.0 || !isFiniteVector(groundScale) || any(groundScale <= vec2f(0.0))) {
    return 0u;
  }
  let scaled = scaleCell(cell, vec2f(velocityScale));
  let derivatives = getCellDerivatives(scaled, position);
  let jacobian = getWorldJacobian(derivatives[0], derivatives[1], groundScale);
  if (!isFiniteVector(jacobian[0]) || !isFiniteVector(jacobian[1])) { return 0u; }
  let scale = jacobianScale(jacobian);
  if (scale == 0.0) { return 0u; }
  let normalized = mat2x2f(jacobian[0] / scale, jacobian[1] / scale);
  let determinant = crossProduct(normalized[0], normalized[1]);
  let tolerance = parameter(7u);
  if (abs(determinant) <= tolerance) { return 0u; }
  if (determinant < 0.0) { return ${pointClass.saddle}u; }
  let trace = normalized[0].x + normalized[1].y;
  if (eigenvalueDiscriminant(normalized) < 0.0) {
    if (abs(trace) <= tolerance) { return ${pointClass.centre}u; }
    return select(${pointClass.spiralSink}u, ${pointClass.spiralSource}u, trace > 0.0);
  }
  return select(${pointClass.sink}u, ${pointClass.source}u, trace > 0.0);
}

fn acceptRoot(
  result: ptr<function, CriticalCell>, position: vec2f, pointClass: u32
) {
  let world = worldPosition((*result).cellOrigin, position);
  if (pointClass == 0u || !isFiniteVector(world) || (*result).count == 2u) {
    (*result).unresolved = true;
    return;
  }
  (*result).roots[(*result).count] = CriticalRoot(position, world, pointClass);
  (*result).count += 1u;
}

fn acceptBoundaryRoot(
  result: ptr<function, CriticalCell>, column: u32, row: u32, position: vec2f
) {
  // The first eligible cell owns the decision, including at mask boundaries. Every eligible
  // incident cell must agree on an isolated root's class before the owner can publish it.
  let left = i32(column) - select(0, 1, position.x == 0.0);
  let right = i32(column) + select(0, 1, position.x == 1.0);
  let bottom = i32(row) - select(0, 1, position.y == 0.0);
  let top = i32(row) + select(0, 1, position.y == 1.0);
  var boundaryClass = 0u;
  for (var rowOffset = 0; rowOffset < 2; rowOffset++) {
    let candidateRow = bottom + rowOffset;
    if (candidateRow < 0 || candidateRow > top || candidateRow >= i32(CELL_HEIGHT)) { continue; }
    for (var columnOffset = 0; columnOffset < 2; columnOffset++) {
      let candidateColumn = left + columnOffset;
      if (candidateColumn < 0 || candidateColumn > right || candidateColumn >= i32(CELL_WIDTH)) { continue; }
      if (!isUsableCell(u32(candidateColumn), u32(candidateRow))) { continue; }
      if (boundaryClass == 0u && (u32(candidateColumn) != column || u32(candidateRow) != row)) { return; }
      let incidentPosition = position + vec2f(f32(i32(column) - candidateColumn), f32(i32(row) - candidateRow));
      let incidentCell = readCell(u32(candidateColumn), u32(candidateRow));
      let incidentClass = classifyCriticalRoot(incidentCell, incidentPosition, u32(candidateRow));
      if (incidentClass == 0u || (boundaryClass != 0u && incidentClass != boundaryClass) ||
          !hasIsolatedBoundaryRoot(incidentCell, incidentPosition)) {
        (*result).unresolved = true;
        return;
      }
      boundaryClass = incidentClass;
    }
  }
  acceptRoot(result, position, boundaryClass);
}

// Second lane: 1 for an interior edge zero, -1 for an uncertified or non-isolated edge, else 0.
// Edges are evaluated in increasing grid order in both incident cells, using the same raw values.
fn edgeZero(first: vec2f, second: vec2f) -> vec2f {
  if (isZeroVelocity(first) && isZeroVelocity(second)) { return vec2f(0.0, -1.0); }
  let straddles = vec2<bool>(
    (first.x < 0.0 && second.x > 0.0) || (first.x > 0.0 && second.x < 0.0),
    (first.y < 0.0 && second.y > 0.0) || (first.y > 0.0 && second.y < 0.0));
  if (!any(straddles)) { return vec2f(0.0); }
  let orientation = orientSign(first, second, vec2f(0.0));
  if (orientation == 2) { return vec2f(0.0, -1.0); }
  if (orientation != 0) { return vec2f(0.0); }
  let magnitude = max(abs(first), abs(second));
  let useColumn = straddles.x && (!straddles.y || magnitude.x >= magnitude.y);
  let divisor = select(magnitude.y, magnitude.x, useColumn);
  let firstMagnitude = select(abs(first.y), abs(first.x), useColumn) / divisor;
  let secondMagnitude = select(abs(second.y), abs(second.x), useColumn) / divisor;
  let fraction = firstMagnitude / (firstMagnitude + secondMagnitude);
  if (!(fraction > 0.0 && fraction < 1.0)) { return vec2f(0.0, -1.0); }
  return vec2f(fraction, 1.0);
}

fn testInteriorRoot(
  result: ptr<function, CriticalCell>, cell: BilinearCell, scaled: BilinearCell,
  row: u32, fractionX: f32
) {
  if (!isFiniteValue(fractionX) || fractionX < -ROOT_GUARD || fractionX > 1.0 + ROOT_GUARD) { return; }
  let bottom = mix(scaled.lowerLeft, scaled.lowerRight, fractionX);
  let top = mix(scaled.upperLeft, scaled.upperRight, fractionX);
  let slope = top - bottom;
  let useColumn = abs(slope.x) >= abs(slope.y);
  let divisor = select(slope.y, slope.x, useColumn);
  if (abs(divisor) <= ROOT_GUARD) {
    if (maxAbsComponent(bottom) <= 2.0 * ROOT_GUARD) { (*result).unresolved = true; }
    return;
  }
  let fractionY = -select(bottom.y, bottom.x, useColumn) / divisor;
  if (fractionY < -ROOT_GUARD || fractionY > 1.0 + ROOT_GUARD) { return; }
  let position = vec2f(fractionX, fractionY);
  if (any(position <= vec2f(ROOT_GUARD)) ||
      any(position >= vec2f(1.0 - ROOT_GUARD)) ||
      maxAbsComponent(mix(bottom, top, fractionY)) > 4.0 * ROOT_GUARD) {
    (*result).unresolved = true;
    return;
  }
  acceptRoot(result, position, classifyCriticalRoot(cell, position, row));
}

fn findCriticalRoots(column: u32, row: u32, cellOrigin: vec2f) -> CriticalCell {
  var result: CriticalCell;
  result.cellOrigin = cellOrigin;
  let cell = readCell(column, row);
  let minimum = min(min(cell.lowerLeft, cell.lowerRight), min(cell.upperLeft, cell.upperRight));
  let maximum = max(max(cell.lowerLeft, cell.lowerRight), max(cell.upperLeft, cell.upperRight));
  if (any(minimum > vec2f(0.0)) || any(maximum < vec2f(0.0))) { return result; }

  let vertices = array<vec2f, 4>(cell.lowerLeft, cell.lowerRight, cell.upperLeft, cell.upperRight);
  let vertexPositions = array<vec2f, 4>(vec2f(0.0, 0.0), vec2f(1.0, 0.0), vec2f(0.0, 1.0), vec2f(1.0, 1.0));
  let edges = array<vec2u, 4>(vec2u(0u, 1u), vec2u(2u, 3u), vec2u(0u, 2u), vec2u(1u, 3u));
  // A zero edge factors both components; any further zeros lie on another line. None are isolated.
  for (var edgeIndex = 0u; edgeIndex < 4u; edgeIndex++) {
    let edge = edges[edgeIndex];
    if (isZeroVelocity(vertices[edge.x]) && isZeroVelocity(vertices[edge.y])) {
      result.unresolved = true;
      return result;
    }
  }
  var boundaryCount = 0u;
  var boundaryColumn = 0.0;
  for (var vertexIndex = 0u; vertexIndex < 4u; vertexIndex++) {
    if (isZeroVelocity(vertices[vertexIndex])) {
      let position = vertexPositions[vertexIndex];
      boundaryCount += 1u;
      boundaryColumn = position.x;
      acceptBoundaryRoot(&result, column, row, position);
    }
  }
  for (var edgeIndex = 0u; edgeIndex < 4u; edgeIndex++) {
    let edge = edges[edgeIndex];
    let zero = edgeZero(vertices[edge.x], vertices[edge.y]);
    if (zero.y < 0.0) { result.unresolved = true; }
    if (zero.y <= 0.0) { continue; }
    let position = vertexPositions[edge.x] + zero.x * (vertexPositions[edge.y] - vertexPositions[edge.x]);
    boundaryCount += 1u;
    boundaryColumn = position.x;
    acceptBoundaryRoot(&result, column, row, position);
  }

  // For a given column s, a zero can occur only when the two row endpoints are collinear
  // with the origin. Their cross product is a quadratic in s (the bilinear resultant).
  let magnitude = maximumCornerMagnitude(cell);
  let scaled = scaleCell(cell, select(magnitude, vec2f(1.0), magnitude == vec2f(0.0)));
  let bottomDelta = scaled.lowerRight - scaled.lowerLeft;
  let topDelta = scaled.upperRight - scaled.upperLeft;
  let constant = crossProduct(scaled.lowerLeft, scaled.upperLeft);
  let linear = crossProduct(bottomDelta, scaled.upperLeft) + crossProduct(scaled.lowerLeft, topDelta);
  let quadratic = crossProduct(bottomDelta, topDelta);
  let polynomialScale = max(abs(constant), max(abs(linear), abs(quadratic)));
  if (polynomialScale <= 0.25 * ROOT_GUARD) {
    result.unresolved = true;
    return result;
  }
  if (boundaryCount >= 2u) { return result; }
  if (boundaryCount == 1u) {
    // Factor out the already certified edge/vertex root. Vieta's product avoids cancellation
    // when the certified root is farther from zero than the remaining root.
    if (quadratic != 0.0) {
      var remaining = -linear / quadratic - boundaryColumn;
      if (abs(boundaryColumn) >= 0.5) { remaining = (constant / boundaryColumn) / quadratic; }
      testInteriorRoot(&result, cell, scaled, row, remaining);
    }
    return result;
  }

  // The constant can exclude zeros on [0, 1] even when the discriminant is uncertain.
  if (abs(constant) > abs(linear) + abs(quadratic) +
      RESULTANT_CONSTANT_ERROR + RESULTANT_LINEAR_ERROR + RESULTANT_QUADRATIC_ERROR) {
    return result;
  }
  let scaledQuadratic = quadratic / polynomialScale;
  let scaledLinear = linear / polynomialScale;
  let scaledConstant = constant / polynomialScale;
  let squaredLinear = scaledLinear * scaledLinear;
  let product = 4.0 * scaledQuadratic * scaledConstant;
  let discriminant = squaredLinear - product;
  let constantError = RESULTANT_CONSTANT_ERROR / polynomialScale;
  let linearError = RESULTANT_LINEAR_ERROR / polynomialScale;
  let quadraticError = RESULTANT_QUADRATIC_ERROR / polynomialScale;
  // Propagate coefficient error through b^2 - 4ac, then allow for scaling and f32 arithmetic.
  let coefficientError = linearError * (2.0 * abs(scaledLinear) + linearError) +
    4.0 * (abs(scaledQuadratic) * constantError + abs(scaledConstant) * quadraticError +
      quadraticError * constantError);
  let error = coefficientError + ROOT_GUARD * (squaredLinear + abs(product) + coefficientError);
  if (discriminant < -error) { return result; }
  if (discriminant <= error) {
    // A candidate at the projected midpoint says nothing about the two possible
    // transverse coordinates. Certify neither absence nor a double root in this guard band.
    result.unresolved = true;
    return result;
  }
  if (scaledQuadratic == 0.0) {
    testInteriorRoot(&result, cell, scaled, row, -scaledConstant / scaledLinear);
    return result;
  }
  let magnitudeRoot = sqrt(discriminant);
  let stableRoot = -0.5 * (scaledLinear + select(magnitudeRoot, -magnitudeRoot, scaledLinear < 0.0));
  testInteriorRoot(&result, cell, scaled, row, stableRoot / scaledQuadratic);
  testInteriorRoot(&result, cell, scaled, row, scaledConstant / stableRoot);
  return result;
}
`;

export const CRITICAL_POINT_BODY = /* wgsl */ `
  let column = index % CELL_WIDTH;
  let row = index / CELL_WIDTH;
  rootMetadata[rootMetadataOffset + index] = 0u;
  if (!isGridUsable() || !isUsableCell(column, row)) { return; }
  // Load the origin stored by the preceding dispatch before replacing it with the root rows.
  let base = rootPositionsOffset + 4u * index;
  let cellOrigin = vec2f(rootPositions[base], rootPositions[base + 1u]);
  let result = findCriticalRoots(column, row, cellOrigin);
  var first = result.roots[0];
  var second = result.roots[1];
  if (result.count == 2u && (second.position.x < first.position.x ||
      (second.position.x == first.position.x && second.position.y < first.position.y))) {
    let swap = first;
    first = second;
    second = swap;
  }
  rootMetadata[rootMetadataOffset + index] =
    first.pointClass | (second.pointClass << ROOT_CLASS_BITS) | select(0u, UNRESOLVED_BIT, result.unresolved);
  if (result.count > 0u) {
    rootPositions[base] = first.world.x;
    rootPositions[base + 1u] = first.world.y;
    if (result.count == 2u) {
      rootPositions[base + 2u] = second.world.x;
      rootPositions[base + 3u] = second.world.y;
    }
  }
`;
