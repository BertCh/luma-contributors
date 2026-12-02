// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {GPU_RESIDENCE_TIME_MAXIMUM_CELL_VISITS_PER_ITERATION} from './residence-time-parameters';

/**
 * Raster events along the cubic RK4 dense path. Each axis has at most two turns, so
 * their combined turning times give at most five intervals monotone along both axes.
 */
export const RESIDENCE_TIME_EVENT_WGSL = /* wgsl */ `
${UINT64_WGSL}
const MAXIMUM_CELL_VISITS_PER_ITERATION = ${GPU_RESIDENCE_TIME_MAXIMUM_CELL_VISITS_PER_ITERATION}u;
// Twenty-four bisections suffice to bracket a normalized time to within a few f32 ULPs.
const MAXIMUM_EVENT_BISECTIONS = 24u;
const EVENT_TIME_TOLERANCE = ${2 ** -21};

struct StepCurve {
  initial: vec2<f32>,
  linear: vec2<f32>,
  quadratic: vec2<f32>,
  cubic: vec2<f32>,
  valid: bool,
  retryAtBoundary: bool,
  endTime: f32,
}

struct CurveAxis {
  initial: f32,
  linear: f32,
  quadratic: f32,
  cubic: f32,
}

struct Crossing {
  lower: f32,
  upper: f32,
}

struct CrossingProduct {
  significand: vec2<u32>,
  exponent: i32,
}

struct PathMeasurement {
  firstExitFraction: f32,
  insideFraction: f32,
  coveredFraction: f32,
  originRegionId: u32,
  valid: bool,
  outsideField: bool,
  limitReached: bool,
}

fn getCurvePosition(curve: StepCurve, fraction: f32) -> vec2<f32> {
  return curve.initial + fraction * (curve.linear + fraction * (curve.quadratic + fraction * curve.cubic));
}

fn getInteriorTurn(value: f32) -> f32 {
  return select(1.0, value, value > 0.0 && value < 1.0);
}

fn getTurningPoints(axis: CurveAxis) -> vec2<f32> {
  if (axis.quadratic == 0.0 && axis.cubic == 0.0) { return vec2<f32>(1.0); }
  // Normalize before constructing the derivative and discriminant to avoid overflow.
  let scale = max(abs(axis.linear), max(abs(axis.quadratic), abs(axis.cubic)));
  if (scale == 0.0) { return vec2<f32>(1.0); }
  let quadratic = 3.0 * (axis.cubic / scale);
  let linear = 2.0 * (axis.quadratic / scale);
  let constant = axis.linear / scale;
  if (quadratic == 0.0) {
    if (linear == 0.0) { return vec2<f32>(1.0); }
    return vec2<f32>(getInteriorTurn(-constant / linear), 1.0);
  }
  let discriminant = linear * linear - 4.0 * quadratic * constant;
  if (discriminant <= 0.0) { return vec2<f32>(1.0); }
  let radical = sqrt(discriminant);
  let stableRootNumerator = -0.5 * (linear + select(-radical, radical, linear >= 0.0));
  if (stableRootNumerator == 0.0) { return vec2<f32>(1.0); }
  return vec2<f32>(
    getInteriorTurn(stableRootNumerator / quadratic),
    getInteriorTurn(constant / stableRootNumerator)
  );
}

fn sortTurningPoints(column: vec2<f32>, row: vec2<f32>) -> vec4<f32> {
  let columnLower = min(column.x, column.y);
  let columnUpper = max(column.x, column.y);
  let rowLower = min(row.x, row.y);
  let rowUpper = max(row.x, row.y);
  let middleFirst = max(columnLower, rowLower);
  let middleSecond = min(columnUpper, rowUpper);
  return vec4<f32>(
    min(columnLower, rowLower), min(middleFirst, middleSecond),
    max(middleFirst, middleSecond), max(columnUpper, rowUpper)
  );
}

fn getBoundary(cell: i32, direction: i32) -> f32 {
  return f32(cell + select(0, 1, direction > 0));
}

fn hasExactOffset(initial: f32, boundary: f32, offset: f32) -> bool {
  // The rounding-error helper omits errors from very small operands. A nonzero integer
  // boundary absorbs an initial coordinate that small, so the offset is inexact in that case.
  let magnitude = bitcast<u32>(initial) & 0x7fffffffu;
  return (boundary == 0.0 || magnitude == 0u || magnitude >> 23u >= 24u) &&
    getAdditionRoundingError(initial, -boundary, offset) == 0.0;
}

fn getCrossingProduct(distance: f32, speed: f32) -> CrossingProduct {
  let distanceBits = bitcast<u32>(distance) & 0x7fffffffu;
  let speedBits = bitcast<u32>(speed) & 0x7fffffffu;
  if (distanceBits == 0u || speedBits == 0u) {
    return CrossingProduct(vec2<u32>(0u), -300i);
  }
  let distanceExponent = distanceBits >> 23u;
  let speedExponent = speedBits >> 23u;
  let product = multiplyUint32Wide(
    (distanceBits & 0x7fffffu) | select(0u, 0x800000u, distanceExponent != 0u),
    (speedBits & 0x7fffffu) | select(0u, 0x800000u, speedExponent != 0u)
  );
  let leadingBit = select(firstLeadingBit(product.y), 32u + firstLeadingBit(product.x), product.x != 0u);
  return CrossingProduct(
    shiftLeftUint64(product, 47u - leadingBit),
    i32(max(distanceExponent, 1u) + max(speedExponent, 1u) + leadingBit) - 300i
  );
}

// Compare |columnOffset / columnSpeed| and |rowOffset / rowSpeed| without dividing.
fn compareLinearCrossings(columnOffset: f32, columnSpeed: f32, rowOffset: f32, rowSpeed: f32) -> i32 {
  let columnProduct = getCrossingProduct(columnOffset, rowSpeed);
  let rowProduct = getCrossingProduct(rowOffset, columnSpeed);
  if (columnProduct.exponent != rowProduct.exponent) {
    return select(-1i, 1i, columnProduct.exponent > rowProduct.exponent);
  }
  return compareUint64(columnProduct.significand, rowProduct.significand);
}

fn getCrossing(
  axis: CurveAxis, cell: i32, direction: i32, intervalEndValue: f32, entryTime: f32, endTime: f32
) -> Crossing {
  let boundary = getBoundary(cell, direction);
  if (direction == 0 || (intervalEndValue - boundary) * f32(direction) <= 0.0) {
    return Crossing(2.0, 2.0);
  }
  // Solve the residual in local coordinates. A linear root needs no bisection.
  let offset = axis.initial - boundary;
  if (axis.quadratic == 0.0 && axis.cubic == 0.0) {
    let fraction = clamp(-offset / axis.linear, entryTime, endTime);
    return Crossing(fraction, fraction);
  }
  var lower = entryTime;
  var upper = endTime;
  for (var search = 0u; search < MAXIMUM_EVENT_BISECTIONS; search += 1u) {
    let middle = (lower + upper) * 0.5;
    if (middle == lower || middle == upper) { break; }
    let residual = offset + middle * (axis.linear + middle * (axis.quadratic + middle * axis.cubic));
    if (residual == 0.0) { return Crossing(middle, middle); }
    if (residual * f32(direction) < 0.0) {
      lower = middle;
    } else {
      upper = middle;
    }
  }
  return Crossing(lower, upper);
}

fn measurePath(
  anchor: vec2<i32>, curve: StepCurve, previousRegion: u32, traceSources: bool
) -> PathMeasurement {
  let column = CurveAxis(curve.initial.x, curve.linear.x, curve.quadratic.x, curve.cubic.x);
  let row = CurveAxis(curve.initial.y, curve.linear.y, curve.quadratic.y, curve.cubic.y);
  let linearPair = all(curve.quadratic == vec2<f32>(0.0)) && all(curve.cubic == vec2<f32>(0.0));
  let turns = sortTurningPoints(getTurningPoints(column), getTurningPoints(row));
  var result = PathMeasurement(-1.0, 0.0, 0.0, previousRegion, true, false, false);
  var priorCellIndex = NO_REGION;
  var visitCount = 0u;
  var intervalStart = 0.0;
  for (var piece = 0u; piece < 5u; piece += 1u) {
    if (intervalStart == 1.0) { break; }
    let intervalEnd = select(turns[min(piece, 3u)], 1.0, piece == 4u);
    if (intervalEnd <= intervalStart) { continue; }
    let startPosition = getCurvePosition(curve, intervalStart);
    let endPosition = getCurvePosition(curve, intervalEnd);
    if (!isFiniteVector(startPosition) || !isFiniteVector(endPosition)) {
      result.valid = false;
      return result;
    }
    let direction = vec2<i32>(sign(endPosition - startPosition));
    let startFloor = floor(startPosition);
    // At a boundary use the cell on the side occupied immediately after the join.
    // A stationary axis uses its half-open cell. No endpoint-only cell is visited.
    var cell = vec2<i32>(startFloor) - vec2<i32>(
      i32(direction.x < 0 && startPosition.x == startFloor.x),
      i32(direction.y < 0 && startPosition.y == startFloor.y)
    );
    var entered = intervalStart;
    var hasCertifiedDuration = false;
    // One extra probe detects the field exit or the first cell after the visit cap.
    for (var visit = 0u; visit <= MAXIMUM_CELL_VISITS_PER_ITERATION; visit += 1u) {
      let absoluteCell = anchor + cell;
      if (!isFieldCell(absoluteCell)) {
        result.outsideField = true;
        if (result.firstExitFraction < 0.0) { result.firstExitFraction = entered; }
        return result;
      }
      let columnCrossing = getCrossing(column, cell.x, direction.x, endPosition.x, entered, intervalEnd);
      let rowCrossing = getCrossing(row, cell.y, direction.y, endPosition.y, entered, intervalEnd);
      let earlier = min(columnCrossing.lower, rowCrossing.lower);
      let columnTime = (columnCrossing.lower + columnCrossing.upper) * 0.5;
      let rowTime = (rowCrossing.lower + rowCrossing.upper) * 0.5;
      var order = i32(sign(columnTime - rowTime));
      var orderUnresolved = false;
      var certifiedOrder = false;
      if (columnCrossing.lower < 2.0 && rowCrossing.lower < 2.0 && (
          (columnCrossing.lower <= rowCrossing.upper && rowCrossing.lower <= columnCrossing.upper) ||
          (linearPair && abs(columnTime - rowTime) <= EVENT_TIME_TOLERANCE))) {
        let boundary = vec2<f32>(getBoundary(cell.x, direction.x), getBoundary(cell.y, direction.y));
        let offset = curve.initial - boundary;
        let offsetsExact = hasExactOffset(column.initial, boundary.x, offset.x) &&
          hasExactOffset(row.initial, boundary.y, offset.y);
        let orientation = f32(direction.x * direction.y);
        let sameOffset = (column.initial == orientation * row.initial && boundary.x == orientation * boundary.y) ||
          (offsetsExact && offset.x == orientation * offset.y);
        if (sameOffset && column.linear == orientation * row.linear &&
            column.quadratic == orientation * row.quadratic && column.cubic == orientation * row.cubic) {
          // Identical oriented residual polynomials have the same crossing on this piece.
          order = 0i;
        } else if (offsetsExact && linearPair) {
          order = compareLinearCrossings(offset.x, column.linear, offset.y, row.linear);
          certifiedOrder = order != 0i;
        } else {
          orderUnresolved = true;
        }
      }
      let crossingUnresolved = orderUnresolved ||
        columnCrossing.upper - columnCrossing.lower > EVENT_TIME_TOLERANCE ||
        rowCrossing.upper - rowCrossing.lower > EVENT_TIME_TOLERANCE;
      // A linear quotient without an exact comparison is only a rounded estimate.
      let prefixEnd = select(earlier, earlier - EVENT_TIME_TOLERANCE, orderUnresolved && linearPair);
      let leaving = max(entered, min(intervalEnd, select(min(columnTime, rowTime), prefixEnd, crossingUnresolved)));
      if (leaving > entered || hasCertifiedDuration) {
        let cellIndex = getCellIndex(absoluteCell);
        if (cellIndex != priorCellIndex) {
          if (visitCount == MAXIMUM_CELL_VISITS_PER_ITERATION) {
            result.limitReached = true;
            return result;
          }
          visitCount += 1u;
          priorCellIndex = cellIndex;
        }
        let membership = readMask(cellIndex);
        if (membership == UNKNOWN_ROI) {
          result.valid = false;
          return result;
        }
        if (membership == INSIDE_ROI) {
          result.insideFraction += leaving - entered;
        } else if (result.firstExitFraction < 0.0) {
          result.firstExitFraction = entered;
        }
        result.coveredFraction = leaving;
        result.originRegionId = getOriginRegion(cellIndex, result.originRegionId, traceSources);
      }
      if (crossingUnresolved) {
        result.limitReached = true;
        return result;
      }
      entered = leaving;
      if (leaving >= intervalEnd) { break; }
      // An exactly ordered pair certifies a positive-duration cell between the events
      // even if rounding left no representable time between them.
      hasCertifiedDuration = certifiedOrder;
      cell += vec2<i32>(
        select(0, direction.x, order <= 0i),
        select(0, direction.y, order >= 0i)
      );
    }
    if (entered < intervalEnd) {
      result.limitReached = true;
      return result;
    }
    intervalStart = intervalEnd;
  }
  return result;
}
`;
