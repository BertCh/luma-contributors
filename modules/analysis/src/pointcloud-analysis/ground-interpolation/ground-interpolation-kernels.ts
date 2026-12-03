// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  EXACT_ORIENTATION_MAGNITUDE_WGSL,
  EXACT_ORIENTATION_WGSL
} from '../../analysis-core/kernels/exact-orientation-wgsl';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {RASTER_FRACTIONAL_INVERSE_WGSL} from '../../raster-analysis/fractional-coverage/raster-fractional-inverse-wgsl';
import {POINT_CLOUD_NORM_COMPARISON_WGSL} from '../operations/pointcloud-norm-comparison-wgsl';

/** Per-query status codes. Invalid outputs have zero height and zero validity. */
export const GPU_POINT_CLOUD_GROUND_HEIGHT_STATUS = {
  /** A usable signed height was written. */
  valid: 0,
  /** A query XYZ component is nonfinite. */
  invalidPoint: 1,
  /** No eligible nearest site or containing triangle. */
  unsupportedTerrain: 2,
  /** Barycentric weights or height could not be computed in supported float32 arithmetic. */
  nonfinite: 3,
  /** Outside the geoid's sample-center rectangle or a required tap is missing. */
  unsupportedGeoid: 4,
  /** The internal Delaunay tessellation failed certification or overflowed. */
  inputIncomplete: 5,
  /** The visit budget expired before the search could resolve the query. */
  searchLimitReached: 6,
  /** An intermediate exceeds the supported float32 arithmetic range. */
  arithmeticLimitReached: 7
} as const;

export const FINITE_POINT_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
fn finitePoint(position: vec3f) -> bool {
  return isFiniteValue(position.x) && isFiniteValue(position.y) && isFiniteValue(position.z);
}`;

export const GROUND_HEIGHT_RANGE_WGSL = /* wgsl */ `
fn canAddGroundHeights(first: f32, second: f32) -> bool {
  if (((bitcast<u32>(first) ^ bitcast<u32>(second)) & 0x80000000u) != 0u) {
    return true;
  }
  let larger = max(abs(first), abs(second));
  let smaller = min(abs(first), abs(second));
  // If overflow is possible, larger is at least half the limit, so this subtraction is exact.
  return smaller <= bitcast<f32>(0x7f7fffffu) - larger;
}
`;

export const READ_XYZ_WGSL = /* wgsl */ `
fn readPosition(row: u32) -> vec3f {
  let word = positionsOffset + 3u * row;
  return vec3f(positions[word], positions[word + 1u], positions[word + 2u]);
}`;

export const READ_GROUND_WGSL = /* wgsl */ `
fn readGround(row: u32) -> vec3f {
  let word = groundPositionsOffset + 3u * row;
  return vec3f(groundPositions[word], groundPositions[word + 1u], groundPositions[word + 2u]);
}`;

export const READ_TRIANGLE_WGSL = /* wgsl */ `
fn readTriangle(row: u32) -> vec3u {
  let word = trianglesOffset + 3u * row;
  return vec3u(triangles[word], triangles[word + 1u], triangles[word + 2u]);
}`;

export const WRITE_BOUNDS_WGSL = /* wgsl */ `
fn writeBounds(row: u32, minimum: vec2f, maximum: vec2f) {
  let word = 2u * row;
  minima[minimaOffset + word] = minimum.x;
  minima[minimaOffset + word + 1u] = minimum.y;
  maxima[maximaOffset + word] = maximum.x;
  maxima[maximaOffset + word + 1u] = maximum.y;
}
fn skipBounds(row: u32) {
  let limit = bitcast<f32>(0x7f7fffffu);
  writeBounds(row, vec2f(limit), vec2f(-limit));
}`;

export function getGroundSearchWGSL(
  method: 'nearest' | 'delaunay',
  leafCapacity: number,
  maximumVisits: number
): string {
  const status = GPU_POINT_CLOUD_GROUND_HEIGHT_STATUS;
  const nearest = method === 'nearest';
  const advance = nearest
    ? 'popGroundNode(&deferred, &deferredCount)'
    : 'nextGroundSubtree(cursor)';
  return /* wgsl */ `
${FINITE_POINT_WGSL}
${GROUND_HEIGHT_RANGE_WGSL}
${READ_XYZ_WGSL}
${READ_GROUND_WGSL}
${
  method === 'nearest'
    ? POINT_CLOUD_NORM_COMPARISON_WGSL
    : `
${READ_TRIANGLE_WGSL}
${EXACT_ORIENTATION_WGSL}
${EXACT_ORIENTATION_MAGNITUDE_WGSL}
`
}
const MISSING_ROW: u32 = 0xffffffffu;
const LEAF_CAPACITY: u32 = ${leafCapacity}u;
const MAXIMUM_NODE_VISITS: u32 = ${maximumVisits}u;

struct GroundSample { height: f32, code: u32 }

fn writeSample(row: u32, result: GroundSample) {
  let word = samplesOffset + 2u * row;
  samples[word] = bitcast<u32>(result.height);
  samples[word + 1u] = result.code;
}

fn subtractGroundElevation(queryElevation: f32, groundElevation: f32) -> GroundSample {
  if (!canAddGroundHeights(queryElevation, -groundElevation)) {
    return GroundSample(0.0, ${status.arithmeticLimitReached}u);
  }
  return GroundSample(queryElevation - groundElevation, ${status.valid}u);
}

${
  nearest
    ? `
// A depth-first walk defers at most one sibling per level of the complete heap.
const STACK_DEPTH: u32 = ${Math.max(1, Math.log2(leafCapacity))}u;

fn popGroundNode(
  deferred: ptr<function, array<u32, STACK_DEPTH>>, deferredCount: ptr<function, u32>
) -> u32 {
  if (*deferredCount == 0u) { return 0u; }
  (*deferredCount) -= 1u;
  return (*deferred)[(*deferredCount)];
}

fn compareGroundDistances(point: vec2f, first: vec2f, second: vec2f) -> i32 {
  // At most 2^61 per coordinate gives differences <= 2^62 and squared XY norms <= 2^125.
  // Decide from the inputs so the fast arithmetic cannot overflow before the exact fallback.
  let magnitudeLimit = vec2u(0x5e000000u);
  let magnitudeMask = vec2u(0x7fffffffu);
  let largest = max(bitcast<vec2u>(point) & magnitudeMask,
    max(bitcast<vec2u>(first) & magnitudeMask, bitcast<vec2u>(second) & magnitudeMask));
  if (all(largest <= magnitudeLimit)) {
    let firstDifference = first - point;
    let secondDifference = second - point;
    let firstSquared = dot(firstDifference, firstDifference);
    let secondSquared = dot(secondDifference, secondDifference);
    if (pointCloudNormKeysSeparated(firstSquared, secondSquared)) {
      return select(-1, 1, firstSquared > secondSquared);
    }
  }
  let query = vec3f(point, 0.0);
  return comparePointCloudNorms(vec3f(first, 0.0), query, vec3f(second, 0.0), query);
}`
    : `
// One-based heap indices. Pop trailing right-child bits to find the next sibling.
fn nextGroundSubtree(cursor: u32) -> u32 {
  let leftAncestor = cursor >> countTrailingZeros(~cursor);
  return select(leftAncestor + 1u, 0u, leftAncestor == 0u);
}

fn interpolateGroundTriangle(
  query: vec3f, first: vec3f, second: vec3f, third: vec3f
) -> GroundSample {
  let point = query.xy;
  // The tessellator publishes CCW triangles. Each weight is proportional to
  // the oriented area formed by the opposite edge and the query.
  let signs = vec3i(
    orientSign(second.xy, third.xy, point),
    orientSign(third.xy, first.xy, point),
    orientSign(first.xy, second.xy, point)
  );
  if (any(signs < vec3i(0))) { return GroundSample(0.0, ${status.unsupportedTerrain}u); }
  if (any(signs > vec3i(1))) { return GroundSample(0.0, ${status.nonfinite}u); }
  // An exact vertex hit needs no area magnitude, even for a very small triangle.
  if (signs.y == 0 && signs.z == 0) { return subtractGroundElevation(query.z, first.z); }
  if (signs.z == 0 && signs.x == 0) { return subtractGroundElevation(query.z, second.z); }
  if (signs.x == 0 && signs.y == 0) { return subtractGroundElevation(query.z, third.z); }
  var areas = vec3f(0.0);
  if (signs.x > 0) { areas.x = orientExactDeterminant(second.xy, third.xy, point); }
  if (signs.y > 0) { areas.y = orientExactDeterminant(third.xy, first.xy, point); }
  if (signs.z > 0) { areas.z = orientExactDeterminant(first.xy, second.xy, point); }
  if (!finitePoint(areas)) { return GroundSample(0.0, ${status.nonfinite}u); }
  let largest = max(areas.x, max(areas.y, areas.z));
  if (!(largest > 0.0)) { return GroundSample(0.0, ${status.nonfinite}u); }
  let scaled = areas / largest;
  let weights = scaled / (scaled.x + scaled.y + scaled.z);
  // Form each query-relative height before weighting. The small difference may be representable
  // even when rounding an interpolated absolute elevation would erase it.
  let elevations = vec3f(first.z, second.z, third.z);
  var relativeHeights = vec3f(0.0);
  for (var vertex = 0u; vertex < 3u; vertex++) {
    if (signs[vertex] == 0) { continue; }
    let relative = subtractGroundElevation(query.z, elevations[vertex]);
    // Leave headroom for up to three weighted components even when weights round upwards.
    if (relative.code != ${status.valid}u || abs(relative.height) > bitcast<f32>(0x7e800000u)) {
      return GroundSample(0.0, ${status.arithmeticLimitReached}u);
    }
    relativeHeights[vertex] = relative.height;
  }
  let height = dot(weights, relativeHeights);
  if (!isFiniteValue(height)) { return GroundSample(0.0, ${status.nonfinite}u); }
  return GroundSample(height, ${status.valid}u);
}`
}

struct GroundBounds { minimum: vec2f, maximum: vec2f, valid: bool }

fn readGroundBounds(cursor: u32) -> GroundBounds {
  let word = 2u * (cursor - 1u);
  let lower = vec2f(nodeMinima[nodeMinimaOffset + word], nodeMinima[nodeMinimaOffset + word + 1u]);
  let upper = vec2f(nodeMaxima[nodeMaximaOffset + word], nodeMaxima[nodeMaximaOffset + word + 1u]);
  // A native BVH min/max may collapse a subnormal edge to zero. Widen that
  // edge conservatively; leaf evaluation still uses the original coordinates.
  let normalBits = vec2u(0x00800000u);
  let magnitudeMask = vec2u(0x7fffffffu);
  let minimum = select(lower, vec2f(-bitcast<f32>(0x00800000u)),
    (bitcast<vec2u>(lower) & magnitudeMask) < normalBits);
  let maximum = select(upper, vec2f(bitcast<f32>(0x00800000u)),
    (bitcast<vec2u>(upper) & magnitudeMask) < normalBits);
  return GroundBounds(minimum, maximum, all(lower <= upper));
}

${
  nearest
    ? `
fn closestGroundBoxPoint(point: vec2f, bounds: GroundBounds) -> vec2f {
  // Select the original point when inside the box, preserving its subnormal bits.
  return select(select(point, bounds.minimum, point < bounds.minimum),
    bounds.maximum, point > bounds.maximum);
}`
    : ''
}

fn searchGround(query: vec3f) -> GroundSample {
  let point = query.xy;
  var cursor = 1u;
  ${
    nearest
      ? `
  var deferred: array<u32, STACK_DEPTH>;
  var deferredCount = 0u;
  var bestRow = MISSING_ROW;
  var bestPoint = vec3f(0.0);`
      : `var failureCode = ${status.unsupportedTerrain}u;`
  }
  for (var visit = 0u; visit < MAXIMUM_NODE_VISITS && cursor != 0u; visit++) {
    let bounds = readGroundBounds(cursor);
    if (!bounds.valid) {
      cursor = ${advance};
      continue;
    }
    ${
      nearest
        ? `
    // Keep boxes at equal distance so a smaller source row can still win the tie.
    let closest = closestGroundBoxPoint(point, bounds);
    if (bestRow != MISSING_ROW &&
        compareGroundDistances(point, closest, bestPoint.xy) > 0) {
      cursor = ${advance};
      continue;
    }`
        : `
    if (any(point < bounds.minimum) || any(point > bounds.maximum)) {
      cursor = ${advance};
      continue;
    }`
    }
    if (cursor < LEAF_CAPACITY) {
      ${
        nearest
          ? `
      let left = cursor * 2u;
      let right = left + 1u;
      let leftBounds = readGroundBounds(left);
      let rightBounds = readGroundBounds(right);
      if (!leftBounds.valid) { cursor = right; continue; }
      if (!rightBounds.valid) { cursor = left; continue; }
      let leftFirst = compareGroundDistances(
        point, closestGroundBoxPoint(point, leftBounds), closestGroundBoxPoint(point, rightBounds)
      ) <= 0;
      deferred[deferredCount] = select(left, right, leftFirst);
      deferredCount++;
      cursor = select(right, left, leftFirst);`
          : 'cursor *= 2u;'
      }
      continue;
    }
    let row = leafIds[leafIdsOffset + cursor - LEAF_CAPACITY];
    cursor = ${advance};
    if (row == MISSING_ROW) { continue; }
    ${
      method === 'nearest'
        ? `
    let candidate = readGround(row);
    var comparison = -1;
    if (bestRow != MISSING_ROW) {
      comparison = compareGroundDistances(point, candidate.xy, bestPoint.xy);
    }
    if (comparison < 0 || (comparison == 0 && row < bestRow)) {
      bestRow = row;
      bestPoint = candidate;
    }`
        : `
    let triangle = readTriangle(row);
    let result = interpolateGroundTriangle(
      query, readGround(triangle.x), readGround(triangle.y), readGround(triangle.z)
    );
    if (result.code == ${status.valid}u) { return result; }
    failureCode = max(failureCode, result.code);`
    }
  }
  if (cursor != 0u) { return GroundSample(0.0, ${status.searchLimitReached}u); }
  ${
    nearest
      ? `if (bestRow != MISSING_ROW) { return subtractGroundElevation(query.z, bestPoint.z); }
  return GroundSample(0.0, ${status.unsupportedTerrain}u);`
      : 'return GroundSample(0.0, failureCode);'
  }
}`;
}

export function getGroundGeoidWGSL(
  width: number,
  height: number,
  centerOffset: 0 | 0.5,
  hasValidity: boolean
): string {
  const status = GPU_POINT_CLOUD_GROUND_HEIGHT_STATUS;
  return /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${GROUND_HEIGHT_RANGE_WGSL}
${RASTER_FRACTIONAL_INVERSE_WGSL}

struct GeoidSample { undulation: f32, code: u32 }

fn readGeoidParameter(word: u32) -> f32 {
  return params[paramsOffset + word];
}

fn isFiniteGeoidPoint(point: vec2f) -> bool {
  return isFiniteValue(point.x) && isFiniteValue(point.y);
}

fn sampleGeoid(point: vec2f) -> GeoidSample {
  let missing = GeoidSample(0.0, ${status.unsupportedGeoid}u);
  let rangeLimit = GeoidSample(0.0, ${status.arithmeticLimitReached}u);
  if (!isFiniteGeoidPoint(point)) { return missing; }
  let origin = vec2f(readGeoidParameter(0u), readGeoidParameter(1u));
  let delta = point - origin;
  let inverseColumn = vec2f(readGeoidParameter(6u), readGeoidParameter(7u));
  let inverseRow = vec2f(readGeoidParameter(8u), readGeoidParameter(9u));
  let center = vec2f(${centerOffset.toFixed(1)});
  let approximate = vec2f(dot(delta, inverseColumn), dot(delta, inverseRow)) - center;
  if (!isFiniteGeoidPoint(approximate)) { return missing; }
  let last = vec2f(${width - 1}.0, ${height - 1}.0);
  let anchor = clamp(round(approximate), vec2f(0.0), last);
  let anchorCenter = anchor + center;
  let columnAxis = vec2f(readGeoidParameter(2u), readGeoidParameter(4u));
  let rowAxis = vec2f(readGeoidParameter(3u), readGeoidParameter(5u));

  // The rounded inverse only selects an anchor. Recalculate the displacement from its
  // forward-affine location, then solve it with the packed forward axes. Keep the displacement
  // separate from the integer anchor so a tiny offset at the outer sample cannot round away.
  let residual = fma(vec2f(-anchorCenter.x), columnAxis,
    fma(vec2f(-anchorCenter.y), rowAxis, delta));
  let determinant = fractionalProductDifference(columnAxis.x, rowAxis.y, columnAxis.y, rowAxis.x);
  let displacement = vec2f(
    fractionalDivide(
      fractionalProductDifference(residual.x, rowAxis.y, residual.y, rowAxis.x), determinant),
    fractionalDivide(
      fractionalProductDifference(columnAxis.x, residual.y, columnAxis.y, residual.x), determinant)
  );
  if (!isFiniteGeoidPoint(displacement) ||
      any(displacement < -anchor) || any(displacement > last - anchor)) { return missing; }

  let integral = floor(displacement);
  let lower = vec2i(anchor) + vec2i(integral);
  let upperWeight = displacement - integral;
  let lowerWeight = (integral + vec2f(1.0)) - displacement;
  let noData = readGeoidParameter(12u);
  var undulation = 0.0;
  for (var vertical = 0; vertical < 2; vertical++) {
    let rowWeight = select(lowerWeight.y, upperWeight.y, vertical != 0);
    if (!(rowWeight > 0.0)) { continue; }
    for (var horizontal = 0; horizontal < 2; horizontal++) {
      let columnWeight = select(lowerWeight.x, upperWeight.x, horizontal != 0);
      if (!(columnWeight > 0.0)) { continue; }
      let cell = lower + vec2i(horizontal, vertical);
      if (any(cell < vec2i(0)) || any(cell > vec2i(last))) { return missing; }
      let cellIndex = u32(cell.y * ${width} + cell.x);
      let sampleValue = raster[rasterOffset + cellIndex];
      if (!isFiniteValue(sampleValue) || (isFiniteValue(noData) && sampleValue == noData)
          ${hasValidity ? '|| validity[validityOffset + cellIndex] == 0u' : ''}) { return missing; }
      let weighted = (rowWeight * columnWeight) * sampleValue;
      if (!canAddGroundHeights(undulation, weighted)) { return rangeLimit; }
      undulation += weighted;
    }
  }

  let scale = readGeoidParameter(10u);
  let offset = readGeoidParameter(11u);
  if (!isFiniteValue(scale) || !isFiniteValue(offset)) { return rangeLimit; }
  if (abs(scale) > 1.0 && abs(undulation) > bitcast<f32>(0x7f000000u) / abs(scale)) {
    return rangeLimit;
  }
  let scaled = undulation * scale;
  if (!canAddGroundHeights(scaled, offset)) { return rangeLimit; }
  return GeoidSample(scaled + offset, ${status.valid}u);
}
`;
}
