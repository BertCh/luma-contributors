// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import {EXACT_ORIENTATION_WGSL} from '../../analysis-core/kernels/exact-orientation-wgsl';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  MAXIMUM_RASTER_AXIS,
  MAXIMUM_RASTER_ORIGIN,
  MINIMUM_RASTER_AXIS
} from './prediction-reconciliation-parameters';

export const ZONE_ISSUES_WGSL = /* wgsl */ `
const BAD_ZONE_LAYOUT: u32 = 0u;
const UNCERTIFIED_ZONES: u32 = 1u;
`;

export const RECONCILIATION_LOCAL_FRAME_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${ADDITION_ROUNDING_ERROR_WGSL}
struct LocalCoordinate {
  value: f32,
  exact: bool,
}
const MAXIMUM_LOCAL_COORDINATE: f32 = 1e20;
// An inactive centroid is outside every admitted zone bound, even under finite-math rules.
const INACTIVE_ZONE_QUERY: f32 = 2.0 * MAXIMUM_LOCAL_COORDINATE;

// The shared rounding-error routine deliberately declines corrections below this scale.
fn supportedLocalOperand(value: f32) -> bool {
  return isFiniteValue(value) &&
    ((bitcast<u32>(value) & 0x7fffffffu) == 0u ||
      (abs(value) >= 9.860761315262648e-32 && abs(value) <= MAXIMUM_LOCAL_COORDINATE));
}
fn translateCoordinate(high: f32, low: f32, origin: f32) -> LocalCoordinate {
  let shiftedHigh = high - origin;
  let shifted = shiftedHigh + low;
  if (!(supportedLocalOperand(high) && supportedLocalOperand(low) &&
      supportedLocalOperand(origin) && supportedLocalOperand(shiftedHigh) &&
      supportedLocalOperand(shifted))) {
    return LocalCoordinate(0.0, false);
  }
  let firstError = getAdditionRoundingError(high, -origin, shiftedHigh);
  let secondError = getAdditionRoundingError(shiftedHigh, low, shifted);
  return LocalCoordinate(shifted, firstError == -secondError);
}
`;

// Enclose operations on the stored dyadic coefficients. Exact float32 operations keep singleton
// intervals so a centroid exactly at an edge can select the cell on the increasing-index side.
export const RECONCILIATION_RASTER_EDGE_WGSL = /* wgsl */ `
${EXACT_ORIENTATION_WGSL}
${ADDITION_ROUNDING_ERROR_WGSL}
const MINIMUM_NORMAL: f32 = 1.175494351e-38;
const MINIMUM_ROUNDING_OPERAND: f32 = 9.860761315262648e-32;

fn around(value: f32) -> vec2f {
  if (abs(value) < MINIMUM_NORMAL) { return vec2f(-MINIMUM_NORMAL, MINIMUM_NORMAL); }
  let bits = bitcast<u32>(value);
  let smallerMagnitude = bitcast<f32>(bits - 1u);
  let largerMagnitude = bitcast<f32>(bits + 1u);
  let inner = select(0.0, smallerMagnitude, abs(smallerMagnitude) >= MINIMUM_NORMAL);
  return select(vec2f(largerMagnitude, inner), vec2f(inner, largerMagnitude), value > 0.0);
}
fn addPoints(first: f32, second: f32) -> vec2f {
  if (first == 0.0) { return vec2f(second); }
  if (second == 0.0) { return vec2f(first); }
  let sum = first + second;
  if (min(abs(first), abs(second)) >= MINIMUM_ROUNDING_OPERAND &&
      getAdditionRoundingError(first, second, sum) == 0.0) {
    return vec2f(sum);
  }
  return around(sum);
}
fn addIntervals(first: vec2f, second: vec2f) -> vec2f {
  return vec2f(addPoints(first.x, second.x).x, addPoints(first.y, second.y).y);
}
fn negateInterval(value: vec2f) -> vec2f {
  return -value.yx;
}
fn splitWord(value: f32) -> vec2f {
  let magnitude = bitcast<u32>(value) & 0x7fffffffu;
  if (magnitude > 0u && magnitude < 0x00800000u) {
    return select(vec2f(-MINIMUM_NORMAL, 0.0), vec2f(0.0, MINIMUM_NORMAL),
      (bitcast<u32>(value) >> 31u) == 0u);
  }
  return vec2f(value);
}
fn multiplyPoints(first: f32, second: f32) -> vec2f {
  if (first == 0.0 || second == 0.0) { return vec2f(0.0); }
  let product = first * second;
  if (abs(product) >= MINIMUM_NORMAL) {
    let firstSignificand = (bitcast<u32>(first) & 0x7fffffu) | 0x800000u;
    let secondSignificand = (bitcast<u32>(second) & 0x7fffffu) | 0x800000u;
    let words = multiply24(firstSignificand, secondSignificand);
    let highest = 64u - countLeadingZeros(words.y);
    let lowest = select(countTrailingZeros(words.x), 32u + countTrailingZeros(words.y), words.x == 0u);
    if (highest - lowest <= 24u) { return vec2f(product); }
  }
  return around(product);
}
fn multiplyIntervals(first: vec2f, second: vec2f) -> vec2f {
  if (first.x == first.y && second.x == second.y) { return multiplyPoints(first.x, second.x); }
  var enclosure = vec2f(1e37, -1e37);
  // Four endpoint products enclose the product of two real intervals.
  for (var corner = 0u; corner < 4u; corner++) {
    let bounds = multiplyPoints(first[corner & 1u], second[corner >> 1u]);
    enclosure = vec2f(min(enclosure.x, bounds.x), max(enclosure.y, bounds.y));
  }
  return enclosure;
}
fn subtractProducts(first: vec2f, second: vec2f, third: vec2f, fourth: vec2f) -> vec2f {
  return addIntervals(multiplyIntervals(first, second), negateInterval(multiplyIntervals(third, fourth)));
}
fn affineCoefficient(word: u32) -> vec2f {
  let base = rasterParametersOffset + word;
  return addIntervals(splitWord(rasterParameters[base]),
    addIntervals(splitWord(rasterParameters[base + 6u]), splitWord(rasterParameters[base + 12u])));
}
fn affineWordsValid() -> bool {
  for (var word = 0u; word < 18u; word++) {
    let value = rasterParameters[rasterParametersOffset + word];
    let axis = word % 6u >= 2u;
    let maximum = select(${getWGSLFloatLiteral(MAXIMUM_RASTER_ORIGIN)},
      ${getWGSLFloatLiteral(MAXIMUM_RASTER_AXIS)}, axis);
    if (!isFiniteBits(value) || abs(value) > maximum ||
        (axis && word < 6u && value != 0.0 && abs(value) < ${getWGSLFloatLiteral(MINIMUM_RASTER_AXIS)})) {
      return false;
    }
  }
  return true;
}
fn rasterCell(numerator: vec2f, positiveDeterminant: vec2f, size: u32) -> i32 {
  // Find the first edge strictly after the centroid. At most 25 comparisons, including the
  // final edge, because each raster axis is capped at 2^24 cells.
  var lower = 0u;
  var upper = size + 1u;
  for (var step = 0u; step < 25u && lower < upper; step++) {
    let middle = lower + (upper - lower) / 2u;
    let edge = addPoints(f32(middle), -CELL_SHIFT);
    let product = multiplyIntervals(edge, positiveDeterminant);
    if (numerator.x >= product.y) {
      lower = middle + 1u;
    } else if (numerator.y < product.x) {
      upper = middle;
    } else {
      return -2;
    }
  }
  if (lower == 0u || lower > size) { return -1; }
  return i32(lower - 1u);
}
`;

export function getReconciliationRasterAssignWGSL(residentCount: boolean): string {
  return /* wgsl */ `
  rawZones[rawZonesOffset + index] = NO_ROW;
  if (${residentCount ? 'isInactivePrediction(index) || ' : ''}control[controlOffset + GLOBAL_VALID] == 0u ||
      atomicLoad(&zoneIssues[zoneIssuesOffset + BAD_ZONE_LAYOUT]) != 0u) { return; }
  let address = centersOffset + index * 4u;
  let differenceX = addIntervals(addIntervals(splitWord(centers[address]),
    negateInterval(affineCoefficient(0u))), splitWord(centers[address + 2u]));
  let differenceY = addIntervals(addIntervals(splitWord(centers[address + 1u]),
    negateInterval(affineCoefficient(1u))), splitWord(centers[address + 3u]));
  let columnX = affineCoefficient(2u);
  let rowX = affineCoefficient(3u);
  let columnY = affineCoefficient(4u);
  let rowY = affineCoefficient(5u);
  let determinant = subtractProducts(columnX, rowY, rowX, columnY);
  let columnNumerator = subtractProducts(differenceX, rowY, rowX, differenceY);
  let rowNumerator = subtractProducts(columnX, differenceY, differenceX, columnY);
  let negative = determinant.y < 0.0;
  let positiveDeterminant = select(determinant, negateInterval(determinant), negative);
  let column = rasterCell(select(columnNumerator, negateInterval(columnNumerator), negative),
    positiveDeterminant, WIDTH);
  let row = rasterCell(select(rowNumerator, negateInterval(rowNumerator), negative),
    positiveDeterminant, HEIGHT);
  if (column == -1 || row == -1) { return; }
  if (column == -2 || row == -2) {
    atomicAdd(&zoneIssues[zoneIssuesOffset + UNCERTIFIED_ZONES], 1u);
    return;
  }
  let cell = u32(row) * WIDTH + u32(column);
  let zone = labels[labelsOffset + cell];
  if (zone < ZONE_COUNT && zone != NO_DATA && cellIsValid(cell)) {
    rawZones[rawZonesOffset + index] = zone;
  }
`;
}
