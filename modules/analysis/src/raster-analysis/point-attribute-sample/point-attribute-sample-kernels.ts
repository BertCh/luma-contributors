// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getExactFloat32ProductWGSL} from '../../analysis-core/kernels/exact-float32-product-wgsl';
import {FOREST_EXACT_SQUARED_DISTANCE_WGSL} from '../../analysis-core/kernels/exact-planar-squared-distance-wgsl';
import {SCALED_PLANAR_DISTANCE_WGSL} from '../../analysis-core/kernels/scaled-planar-distance-wgsl';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';

export const POINT_ATTRIBUTE_SAMPLE_WGSL = /* wgsl */ `
${GET_NAN_WGSL}
${IS_FINITE_VALUE_WGSL}
${FOREST_EXACT_SQUARED_DISTANCE_WGSL}
override WIDTH: i32;
override HEIGHT: i32;
override SEARCH_RADIUS: i32;
// Each delta is smaller than nine pixels in magnitude. A delta's f32 ulp is at most 2^-20,
// its square's at most 2^-17 and the two-axis sum's at most 2^-16. The two squared
// distances' combined error, including subtraction and multiplication, is below 2^-12.
const FALLBACK_COMPARISON_BAND = 0x1p-12f;

struct PixelGeometry {
  position: vec3f,
  direction: vec3f,
  valid: bool,
}

fn missingGeometry() -> PixelGeometry {
  let missing = vec3f(getNaN());
  return PixelGeometry(missing, missing, false);
}

fn finiteComponents(value: vec3f) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y) && isFiniteValue(value.z);
}

fn scaledNormal(direction: vec3f) -> vec3f {
  let magnitude = max(abs(direction.x), max(abs(direction.y), abs(direction.z)));
  // The lower divisor tests the same 1e-12 minimum normal length as image geometry.
  // Cap it at 2^125 so the reciprocal is also a normal float32 at the upper extreme.
  return direction / clamp(magnitude, 1e-12, 0x1p125f);
}

fn hasDirection(direction: vec3f) -> bool {
  if (!finiteComponents(direction)) { return false; }
  let magnitude = max(abs(direction.x), max(abs(direction.y), abs(direction.z)));
  return magnitude >= 1e-12 || length(scaledNormal(direction)) >= 1.0;
}

fn readPixel(pixel: vec2i) -> PixelGeometry {
  let pixelRow = u32(pixel.y * WIDTH + pixel.x);
  if (geometryValidity[geometryValidityOffset + pixelRow] == 0u) {
    return missingGeometry();
  }
  let pointWord = pointMapOffset + pixelRow * 3u;
  let normalWord = normalsOffset + pixelRow * 3u;
  let position = vec3f(pointMap[pointWord], pointMap[pointWord + 1u], pointMap[pointWord + 2u]);
  let direction = vec3f(normals[normalWord], normals[normalWord + 1u], normals[normalWord + 2u]);
  let valid = finiteComponents(position) && position.z > 0.0 && hasDirection(direction);
  return PixelGeometry(position, direction, valid);
}

fn interpolatePixel(pixel: vec2f, lower: vec2i) -> PixelGeometry {
  // Ceil equals floor on exact pixel centers and on an integral axis of a fractional query.
  // This makes the four reads cover only the corners with strictly positive weights.
  let upper = vec2i(ceil(pixel));
  let topLeft = readPixel(lower);
  let topRight = readPixel(vec2i(upper.x, lower.y));
  let bottomLeft = readPixel(vec2i(lower.x, upper.y));
  let bottomRight = readPixel(upper);
  if (!(topLeft.valid && topRight.valid && bottomLeft.valid && bottomRight.valid)) {
    return missingGeometry();
  }
  let fraction = pixel - vec2f(lower);
  let position = mix(
    mix(topLeft.position, topRight.position, vec3f(fraction.x)),
    mix(bottomLeft.position, bottomRight.position, vec3f(fraction.x)),
    vec3f(fraction.y)
  );
  let direction = mix(
    mix(topLeft.direction, topRight.direction, vec3f(fraction.x)),
    mix(bottomLeft.direction, bottomRight.direction, vec3f(fraction.x)),
    vec3f(fraction.y)
  );
  let valid = finiteComponents(position) && position.z > 0.0 && hasDirection(direction);
  return PixelGeometry(position, direction, valid);
}

fn findNearestPixel(pixel: vec2f, pixelWords: vec2u, lower: vec2i) -> PixelGeometry {
  // A zero-radius center has already been tested by interpolation, if one exists.
  if (SEARCH_RADIUS == 0) { return missingGeometry(); }
  var nearest = missingGeometry();
  var bestSquared = f32(SEARCH_RADIUS * SEARCH_RADIUS);
  var bestCenter = vec2i(0);
  // At most (2 * SEARCH_RADIUS + 1)^2 candidates. Centers outside this square cannot
  // fall within the radius, including when the query is fractional.
  for (var vertical = -SEARCH_RADIUS; vertical <= SEARCH_RADIUS; vertical++) {
    let imageRow = lower.y + vertical;
    if (imageRow < 0 || imageRow >= HEIGHT) { continue; }
    for (var horizontal = -SEARCH_RADIUS; horizontal <= SEARCH_RADIUS; horizontal++) {
      let imageColumn = lower.x + horizontal;
      if (imageColumn < 0 || imageColumn >= WIDTH) { continue; }
      let center = vec2i(imageColumn, imageRow);
      let delta = vec2f(center) - pixel;
      let squared = dot(delta, delta);
      let difference = squared - bestSquared;
      if (difference > FALLBACK_COMPARISON_BAND) { continue; }
      let candidate = readPixel(center);
      if (!candidate.valid) { continue; }
      if (difference >= -FALLBACK_COMPARISON_BAND) {
        var candidateSquared = getForestSquaredDistance(pixelWords, bitcast<vec2u>(vec2f(center)));
        var comparisonSquared: ForestSquaredDistance;
        if (nearest.valid) {
          comparisonSquared = getForestSquaredDistance(pixelWords, bitcast<vec2u>(vec2f(bestCenter)));
        } else {
          let radiusWords = bitcast<vec2u>(vec2f(f32(SEARCH_RADIUS), 0.0));
          comparisonSquared = getForestSquaredDistance(vec2u(0u), radiusWords);
        }
        let order = compareForestSquaredDistances(&candidateSquared, &comparisonSquared);
        // The radius includes equality. Against an incumbent, equality keeps its row-major order.
        if (order > 0 || (nearest.valid && order == 0)) { continue; }
      }
      nearest = candidate;
      bestSquared = squared;
      bestCenter = center;
    }
  }
  return nearest;
}

fn getPixelGeometry(pixelWords: vec2u) -> PixelGeometry {
  let pixel = bitcast<vec2f>(pixelWords);
  if (!isFiniteValue(pixel.x) || !isFiniteValue(pixel.y)) { return missingGeometry(); }
  let imageSize = vec2f(f32(WIDTH), f32(HEIGHT));
  if (any(pixel < vec2f(-0.5)) || any(pixel >= imageSize - vec2f(0.5))) {
    return missingGeometry();
  }
  let lower = vec2i(floor(pixel));
  if (all(pixel >= vec2f(0.0)) && all(pixel <= imageSize - vec2f(1.0))) {
    let interpolated = interpolatePixel(pixel, lower);
    if (interpolated.valid) { return interpolated; }
  }
  return findNearestPixel(pixel, pixelWords, lower);
}
`;

export function getPointAttributeSampleBody(hasInputComplete: boolean): string {
  return /* wgsl */ `
let pixelWords = getPointWords(index);
${
  hasInputComplete
    ? /* wgsl */ `
var geometry = missingGeometry();
if (inputComplete[inputCompleteOffset] == 1u) {
  geometry = getPixelGeometry(pixelWords);
}`
    : 'let geometry = getPixelGeometry(pixelWords);'
}
var direction = geometry.direction;
if (geometry.valid) { direction = normalize(scaledNormal(direction)); }
let positionWord = positionRowsOffset + index * 3u;
positionRows[positionWord] = geometry.position.x;
positionRows[positionWord + 1u] = geometry.position.y;
positionRows[positionWord + 2u] = geometry.position.z;
let normalWord = normalRowsOffset + index * 3u;
normalRows[normalWord] = direction.x;
normalRows[normalWord + 1u] = direction.y;
normalRows[normalWord + 2u] = direction.z;
validityRows[validityRowsOffset + index] = u32(geometry.valid);
`;
}

// Three finite float32 differences each have magnitude below 2^129. Their sum of
// squares is below 2^260, so 18 words cover it in units of 2^-298.
const CAMERA_DISTANCE_PRODUCT_WORDS = 18;

/** Euclidean distance between finite camera-frame XYZ positions. @internal */
export const CAMERA_POINT_DISTANCE_WGSL = /* wgsl */ `
${SCALED_PLANAR_DISTANCE_WGSL}
${UINT64_WGSL}
${getExactFloat32ProductWGSL(CAMERA_DISTANCE_PRODUCT_WORDS)}

fn getCameraDistanceBoundaryWord(first: vec3u, second: vec3u) -> u32 {
  var squared: array<u32, ${CAMERA_DISTANCE_PRODUCT_WORDS}>;
  for (var axis = 0u; axis < 3u; axis++) {
    if (first[axis] == second[axis]) { continue; }
    // (a - b)^2 = a*a + b*b - 2*a*b, with all terms accumulated exactly.
    addExactFloat32Product(&squared, first[axis], first[axis], 1u, false);
    addExactFloat32Product(&squared, second[axis], second[axis], 1u, false);
    addExactFloat32Product(&squared, first[axis], second[axis], 2u, true);
  }

  // The midpoints on either side of FLT_MAX are (2^25 - 3)*2^103 and (2^25 - 1)*2^103.
  // Their squares share a shift of 2*103 + 298 = 504 accumulator bits (word 15, bit 24).
  let leading = vec2u((squared[17] << 8u) | (squared[16] >> 24u),
    (squared[16] << 8u) | (squared[15] >> 24u));
  let upperMidpoint = multiplyUint32Wide(0x1ffffffu, 0x1ffffffu);
  if (compareUint64(leading, upperMidpoint) >= 0) { return 0x7f800000u; }
  let lowerMidpoint = multiplyUint32Wide(0x1fffffdu, 0x1fffffdu);
  let lowerOrder = compareUint64(leading, lowerMidpoint);
  if (lowerOrder > 0) { return 0x7f7fffffu; }
  if (lowerOrder == 0) {
    // A tie at the lower midpoint rounds to the even predecessor of FLT_MAX.
    if ((squared[15] & 0xffffffu) != 0u) { return 0x7f7fffffu; }
    for (var word = 0u; word < 15u; word++) {
      if (squared[word] != 0u) { return 0x7f7fffffu; }
    }
    return 0x7f7ffffeu;
  }
  return 0u;
}

fn getCameraPointDistance(first: vec3f, second: vec3f) -> f32 {
  // Below 2^126 on every endpoint component, distance is below sqrt(3)*2^127,
  // safely below both midpoints. For larger inputs classify from the original float32 words:
  // rounding the scaled differences or square roots can cross either midpoint.
  if (any(abs(first) >= vec3f(0x1p126f)) || any(abs(second) >= vec3f(0x1p126f))) {
    let boundary = getCameraDistanceBoundaryWord(bitcast<vec3u>(first), bitcast<vec3u>(second));
    if (boundary != 0u) { return bitcast<f32>(boundary); }
  }
  // Retain the significand and exponent through both norms and convert only the result.
  let planarLength = getPlanarDistanceVectorLength(getPlanarDistanceVector(first.xy, second.xy));
  let axialDifference = getPlanarDistanceDifference(first.z, second.z);
  let distance = getPlanarDistanceVectorLength(PlanarDistanceVector(planarLength, axialDifference));
  if (distance.exponent >= 128) {
    // The exact comparison bounded the result by FLT_MAX's predecessor. Apply the
    // exponent in the encoding so an overestimate cannot overflow an intermediate.
    let bits = bitcast<u32>(distance.significand) + (u32(distance.exponent) << 23u);
    return bitcast<f32>(min(bits, 0x7f7ffffeu));
  }
  return convertPlanarDistanceValue(distance);
}
`;

export const POINT_ATTRIBUTE_METRIC_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${CAMERA_POINT_DISTANCE_WGSL}

fn readPosition(row: u32) -> vec3f {
  let word = positionRowsOffset + row * 3u;
  return vec3f(positionRows[word], positionRows[word + 1u], positionRows[word + 2u]);
}
`;

export const POINT_ATTRIBUTE_DEPTH_BODY = /* wgsl */ `
depthRows[depthRowsOffset + index] = positionRows[positionRowsOffset + index * 3u + 2u];
`;

export const POINT_ATTRIBUTE_RANGE_BODY = /* wgsl */ `
let position = readPosition(index);
var result = getNaN();
// Invalid camera positions have NaN Z; valid XYZ rows always have positive finite Z.
if (isFiniteValue(position.z)) {
  let measured = getCameraPointDistance(position, vec3f(0.0));
  if (isFiniteValue(measured)) { result = measured; }
}
rangeRows[rangeRowsOffset + index] = result;
`;

export function getPointAttributeDistanceBody(hasPoints: boolean): string {
  return /* wgsl */ `
var result = getNaN();
var valid = false;
${
  hasPoints
    ? /* wgsl */ `
let pairWord = pairIndicesOffset + index * 2u;
let leftRow = pairIndices[pairWord];
let rightRow = pairIndices[pairWord + 1u];
if (leftRow < POINT_COUNT && rightRow < POINT_COUNT) {
  if (validityRows[validityRowsOffset + leftRow] != 0u && validityRows[validityRowsOffset + rightRow] != 0u) {
    let measured = getCameraPointDistance(readPosition(leftRow), readPosition(rightRow));
    if (isFiniteValue(measured)) {
      result = measured;
      valid = true;
    }
  }
}`
    : ''
}
distanceRows[distanceRowsOffset + index] = result;
pairValidityRows[pairValidityRowsOffset + index] = u32(valid);
`;
}
