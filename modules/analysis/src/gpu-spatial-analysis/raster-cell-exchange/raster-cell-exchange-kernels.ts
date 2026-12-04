// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {dggs} from '@luma.gl/shaders';
import {EXACT_ORIENTATION_WGSL} from '../../analysis-core/kernels/exact-orientation-wgsl';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getRasterFractionalClippingWGSL} from '../../raster-analysis/fractional-coverage/raster-fractional-coverage-index';
import {RASTER_FRACTIONAL_INVERSE_WGSL} from '../../raster-analysis/fractional-coverage/raster-fractional-inverse-wgsl';

const EXCHANGE_POSITION_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
fn finitePoint(position: vec2f) -> bool {
  return isFiniteValue(position.x) && isFiniteValue(position.y);
}
fn exchangePosition(vertex: u32) -> vec2f {
  let base = positionsOffset + 2u * vertex;
  return vec2f(positions[base], positions[base + 1u]);
}`;

const EXCHANGE_AFFINE_WGSL = /* wgsl */ `
${RASTER_FRACTIONAL_INVERSE_WGSL}
fn setting(slot: u32) -> f32 { return settings[settingsOffset + slot]; }
`;

/** Polygon clipping and burn use the shared boundary lattice for supplied vertices. */
export function getExchangePixelCoordinatesWGSL(pixelInterpretation: 'area' | 'point'): string {
  return /* wgsl */ `
${EXCHANGE_POSITION_WGSL}
${getRasterFractionalClippingWGSL(pixelInterpretation)}
fn edgePixelCoordinates(vertex: u32) -> vec2f {
  return point(vertex) - vec2f(FRACTIONAL_BOUNDARY_SHIFT);
}`;
}

/** An unsnapped inverse preserves which side of a pixel edge the center lies on. */
export const EXCHANGE_CENTER_COORDINATES_WGSL = /* wgsl */ `
${EXCHANGE_POSITION_WGSL}
${EXCHANGE_AFFINE_WGSL}
fn centerPixelCoordinates(vertex: u32) -> vec2f {
  let position = exchangePosition(vertex) - vec2f(setting(0u), setting(1u));
  let columnX = setting(2u);
  let rowX = setting(3u);
  let columnY = setting(4u);
  let rowY = setting(5u);
  if (rowX == 0.0 && columnY == 0.0) {
    return vec2f(
      fractionalDivide(fractionalValue(position.x), fractionalValue(columnX)),
      fractionalDivide(fractionalValue(position.y), fractionalValue(rowY))
    );
  }
  let determinant = fractionalProductDifference(columnX, rowY, rowX, columnY);
  let column = fractionalProductDifference(rowY, position.x, rowX, position.y);
  let row = fractionalProductDifference(columnX, position.y, columnY, position.x);
  return vec2f(fractionalDivide(column, determinant), fractionalDivide(row, determinant));
}
`;

/** Row modes shared by ring preparation and raster-to-H3 publication. */
export const EXCHANGE_CELL_ROW_MODE = {
  polygon: 1,
  sampleCenter: 2,
  outside: 3,
  unresolved: 4
} as const;

/** Validate the current packet and every quantity used by the shared affine inverse. */
export function getExchangeAffineValidityWGSL(): string {
  return /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${EXCHANGE_AFFINE_WGSL}
fn usableAffine() -> bool {
  if (!isFiniteValue(setting(0u)) || !isFiniteValue(setting(1u)) ||
      !isFiniteValue(setting(2u)) || !isFiniteValue(setting(3u)) ||
      !isFiniteValue(setting(4u)) || !isFiniteValue(setting(5u)) ||
      !isFiniteValue(setting(6u)) || setting(6u) == 0.0) {
    return false;
  }
  let determinant = fractionalProductDifference(setting(2u), setting(5u), setting(3u), setting(4u));
  return isFiniteValue(determinant.significand) && determinant.significand != 0.0;
}`;
}

export function getExchangeCellKeyWGSL(wordOrder: 'little-endian' | 'high-low'): string {
  return /* wgsl */ `
${dggs.source}
fn validCellKey(row: u32) -> bool {
  let base = cellsOffset + 2u * row;
  let words = vec2u(cells[base], cells[base + 1u]);
  return dggs_h3_is_valid_cell_id(${wordOrder === 'high-low' ? 'words' : 'words.yx'});
}`;
}

/** Validate the supplied projected ring before transforming it into pixel coordinates. */
export function getPrepareExchangeRingWGSL(
  boundaryStride: number,
  writeCellArea: boolean,
  gridWidth: number,
  gridHeight: number
): string {
  const {outside, polygon, unresolved} = EXCHANGE_CELL_ROW_MODE;
  const recordPixelLoss = writeCellArea
    ? `modes[modesOffset + row] = ${unresolved}u;`
    : 'atomicAdd(&unresolvedCount[unresolvedCountOffset], 1u);';
  return /* wgsl */ `
${writeCellArea ? GET_NAN_WGSL : ''}
${EXACT_ORIENTATION_WGSL}
const BOUNDARY_STRIDE: u32 = ${boundaryStride}u;

fn ringEdgesConflict(firstStart: vec2f, firstEnd: vec2f, secondStart: vec2f, secondEnd: vec2f) -> bool {
  if (any(max(firstStart, firstEnd) < min(secondStart, secondEnd)) ||
      any(max(secondStart, secondEnd) < min(firstStart, firstEnd))) {
    return false;
  }
  let firstSide = orientSign(firstStart, firstEnd, secondStart);
  let secondSide = orientSign(firstStart, firstEnd, secondEnd);
  let thirdSide = orientSign(secondStart, secondEnd, firstStart);
  let fourthSide = orientSign(secondStart, secondEnd, firstEnd);
  // An uncertified predicate cannot establish that a ring is simple. With overlapping bounds,
  // the two closed straddle tests also catch collinear overlap and endpoint contact.
  return firstSide == 2 || secondSide == 2 || thirdSide == 2 || fourthSide == 2 ||
    (firstSide * secondSide <= 0 && thirdSide * fourthSide <= 0);
}

fn prepareRing(row: u32) -> u32 {
  var count = counts[countsOffset + row];
  if (count < 3u || count > BOUNDARY_STRIDE) { return 0u; }
  let first = row * BOUNDARY_STRIDE;
  let anchor = exchangePosition(first);
  if (!finitePoint(anchor)) { return 0u; }
  if (all(exchangePosition(first + count - 1u) == anchor)) { count -= 1u; }
  if (count < 3u) { return 0u; }

  var doubleArea = 0.0;
  for (var corner = 0u; corner < count; corner++) {
    let previous = exchangePosition(first + corner);
    let following = exchangePosition(first + (corner + 1u) % count);
    if (!finitePoint(previous) || !finitePoint(following) || all(previous == following)) { return 0u; }
    let relativePrevious = previous - anchor;
    let relativeFollowing = following - anchor;
    doubleArea += relativePrevious.x * relativeFollowing.y - relativePrevious.y * relativeFollowing.x;
    // At most 44 nonadjacent pairs in an 11-vertex ring. The closing edge is adjacent to edge zero.
    let end = select(count, count - 1u, corner == 0u);
    for (var other = corner + 2u; other < end; other++) {
      let otherStart = exchangePosition(first + other);
      let otherEnd = exchangePosition(first + (other + 1u) % count);
      if (ringEdgesConflict(previous, following, otherStart, otherEnd)) { return 0u; }
    }
  }
  let area = 0.5 * abs(doubleArea);
  if (!isFiniteValue(area) || area <= 0.0) { return 0u; }
  ${
    writeCellArea
      ? `cellArea[cellAreaOffset + row] = area;
  modes[modesOffset + row] = ${polygon}u;
  if (affineValid[affineValidOffset] == 0u) { return 0u; }`
      : ''
  }

  let pixelAnchor = edgePixelCoordinates(first);
  var minimum = pixelAnchor;
  var maximum = pixelAnchor;
  var previous = vec2f(0.0);
  var pixelDoubleArea = 0.0;
  for (var corner = 0u; corner < count; corner++) {
    let position = edgePixelCoordinates(first + corner);
    if (!finitePoint(position)) {
      ${recordPixelLoss}
      return 0u;
    }
    minimum = min(minimum, position);
    maximum = max(maximum, position);
    let relative = position - pixelAnchor;
    pixelDoubleArea += previous.x * relative.y - previous.y * relative.x;
    previous = relative;
    let base = preparedOffset + 2u * (first + corner);
    prepared[base] = position.x;
    prepared[base + 1u] = position.y;
  }
  if (any(maximum <= vec2f(0.0)) || any(minimum >= vec2f(${gridWidth}.0, ${gridHeight}.0))) {
    ${writeCellArea ? `modes[modesOffset + row] = ${outside}u;` : ''}
    return 0u;
  }
  if (!isFiniteValue(pixelDoubleArea) || pixelDoubleArea == 0.0) {
    ${recordPixelLoss}
    return 0u;
  }
  return count;
}`;
}
