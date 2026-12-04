// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GET_ORDERED_KEY_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {VOLUME_ISOSURFACE_EXACT_WGSL} from './volume-isosurface-exact-wgsl';
import {VOLUME_ISOSURFACE_PARAMETERS_WGSL} from './volume-isosurface-parameters';

/** Shared grid addressing and parameter decoding. @internal */
export const VOLUME_ISOSURFACE_GRID_WGSL = /* wgsl */ `
override VOLUME_COLUMNS: u32;
override VOLUME_ROWS: u32;
fn getVolumeLocation(index: u32, columns: u32, rows: u32) -> vec3u {
  return vec3u(index % columns, index / columns % rows, index / (columns * rows));
}
fn getVolumeCell(index: u32) -> vec3u {
  return getVolumeLocation(index, VOLUME_COLUMNS - 1u, VOLUME_ROWS - 1u);
}
fn getVolumeSampleIndex(location: vec3u) -> u32 {
  return location.x + VOLUME_COLUMNS * (location.y + VOLUME_ROWS * location.z);
}
`;

/** Per-submission affine and isovalue validation. @internal */
export const VOLUME_ISOSURFACE_SETTINGS_WGSL = /* wgsl */ `
override VOLUME_LAYERS: u32;
${IS_FINITE_VALUE_WGSL}
${VOLUME_ISOSURFACE_EXACT_WGSL}
${VOLUME_ISOSURFACE_PARAMETERS_WGSL}
fn getVolumeDimensions() -> vec3u {
  return vec3u(VOLUME_COLUMNS, VOLUME_ROWS, VOLUME_LAYERS);
}
`;

/** Shared finite float32 classification and range-scaled interpolation arithmetic. @internal */
export const VOLUME_ISOSURFACE_FIELD_WGSL = /* wgsl */ `
${GET_ORDERED_KEY_WGSL}
const VOLUME_FLOAT32_EXPONENT_BIAS: i32 = 127;

fn getVolumeFieldKey(value: f32) -> u32 {
  // The integer key preserves subnormal order and treats the two zero encodings as equal.
  if ((bitcast<u32>(value) & 0x7fffffffu) == 0u) { return 0x80000000u; }
  return getOrderedKey(value);
}
fn getVolumeExponent(value: f32) -> i32 {
  // The exponent field of zero/subnormals uses the minimum normal scale without a hidden bit.
  return i32(max((bitcast<u32>(value) >> 23u) & 255u, 1u)) - VOLUME_FLOAT32_EXPONENT_BIAS;
}
fn getVolumeScaledValue(value: f32, sharedExponent: i32) -> f32 {
  let bits = bitcast<u32>(value);
  let significand: f32 = f32(getExactFloat32Significand(bits)) * 0x1p-23f;
  let magnitude = ldexp(significand, getVolumeExponent(value) - sharedExponent);
  return select(magnitude, -magnitude, (bits & 0x80000000u) != 0u);
}
fn getVolumeDistance(first: f32, second: f32) -> VolumeMagnitude {
  if (getVolumeFieldKey(first) == getVolumeFieldKey(second)) {
    return VolumeMagnitude(0.0, 0);
  }
  let sharedExponent = max(getVolumeExponent(first), getVolumeExponent(second));
  let scaled = abs(getVolumeScaledValue(first, sharedExponent) -
    getVolumeScaledValue(second, sharedExponent));
  let parts = frexp(scaled);
  // Restore the shared unbiased scale before using this span in original field units.
  return VolumeMagnitude(parts.fract, parts.exp + sharedExponent);
}
fn getVolumeMagnitudeProduct(first: VolumeMagnitude, second: VolumeMagnitude) -> VolumeMagnitude {
  let parts = frexp(first.significand * second.significand);
  return VolumeMagnitude(parts.fract, parts.exp + first.exponent + second.exponent);
}
fn isVolumeMagnitudeLess(first: VolumeMagnitude, second: VolumeMagnitude) -> bool {
  if (first.significand == 0.0 || second.significand == 0.0) {
    return first.significand < second.significand;
  }
  return first.exponent < second.exponent ||
    (first.exponent == second.exponent && first.significand < second.significand);
}

fn connectFirstVolumeDiagonal(samples: vec4f, isovalue: f32) -> bool {
  // In a checkerboard both products are nonnegative. Compare their magnitudes at a shared
  // implicit scale so products at opposite extremes can be compared without overflow/underflow.
  let firstProduct = getVolumeMagnitudeProduct(
    getVolumeDistance(samples.x, isovalue), getVolumeDistance(samples.z, isovalue)
  );
  let secondProduct = getVolumeMagnitudeProduct(
    getVolumeDistance(samples.y, isovalue), getVolumeDistance(samples.w, isovalue)
  );
  let exponent = max(firstProduct.exponent, secondProduct.exponent);
  let first = ldexp(firstProduct.significand, firstProduct.exponent - exponent);
  let second = ldexp(secondProduct.significand, secondProduct.exponent - exponent);
  // Each range-scaled difference and the product lose at most a few ulps in total.
  // Use a wider margin before accepting the f32 sign.
  if (abs(first - second) > 0x1p-18f * max(first, second)) { return first > second; }

  // (A-I)(C-I) - (B-I)(D-I) = AC - BD - AI - CI + BI + DI.
  var determinant: array<u32, 19>;
  addVolumeProduct(&determinant, samples.x, samples.z, 1u, false);
  addVolumeProduct(&determinant, samples.y, samples.w, 1u, true);
  addVolumeProduct(&determinant, samples.x, isovalue, 1u, true);
  addVolumeProduct(&determinant, samples.z, isovalue, 1u, true);
  addVolumeProduct(&determinant, samples.y, isovalue, 1u, false);
  addVolumeProduct(&determinant, samples.w, isovalue, 1u, false);
  return !isVolumeIntegerNegative(&determinant);
}
`;

/** Shared face connectivity and bounded directed contour walks. @internal */
export const VOLUME_ISOSURFACE_TOPOLOGY_WGSL = /* wgsl */ `
const VOLUME_EDGE_COUNT = 12u;
const VOLUME_FACE_COUNT = 6u;
const VOLUME_CORNER_COUNT = 8u;
const MAXIMUM_VOLUME_LOOPS = 4u;
const NO_VOLUME_EDGE = 12u;

// Corner bits are x + 2*y + 4*z. Each edge goes from its lower sample to its higher sample.
const VOLUME_EDGES = array<vec2u, 12>(
  vec2u(0u, 1u), vec2u(0u, 2u), vec2u(0u, 4u), vec2u(1u, 3u),
  vec2u(1u, 5u), vec2u(2u, 3u), vec2u(2u, 6u), vec2u(3u, 7u),
  vec2u(4u, 5u), vec2u(4u, 6u), vec2u(5u, 7u), vec2u(6u, 7u)
);
// Both cells see the identical cyclic corner order on their shared face.
const VOLUME_FACE_CORNERS = array<vec4u, 6>(
  vec4u(0u, 1u, 3u, 2u), vec4u(4u, 5u, 7u, 6u),
  vec4u(0u, 1u, 5u, 4u), vec4u(2u, 3u, 7u, 6u),
  vec4u(0u, 2u, 6u, 4u), vec4u(1u, 3u, 7u, 5u)
);
const VOLUME_FACE_EDGES = array<vec4u, 6>(
  vec4u(0u, 3u, 5u, 1u), vec4u(8u, 10u, 11u, 9u),
  vec4u(0u, 4u, 8u, 2u), vec4u(5u, 7u, 11u, 6u),
  vec4u(1u, 6u, 9u, 2u), vec4u(3u, 7u, 10u, 4u)
);
const VOLUME_EDGE_FACE_MASKS = array<u32, 12>(
  5u, 17u, 20u, 33u, 36u, 9u, 24u, 40u, 6u, 18u, 34u, 10u
);
// Canonical face order has outward normal on upper Z, lower Y and upper X.
const OUTWARD_VOLUME_FACE_MASK = (1u << 1u) | (1u << 2u) | (1u << 5u);

fn getVolumeCornerLocation(corner: u32) -> vec3u {
  return vec3u(corner & 1u, (corner >> 1u) & 1u, corner >> 2u);
}
fn getVolumeEdgeSlot(cell: vec3u, edge: u32) -> u32 {
  let corners = VOLUME_EDGES[edge];
  let axisBit = corners.x ^ corners.y;
  let axis = axisBit >> 1u;
  return 3u * getVolumeSampleIndex(cell + getVolumeCornerLocation(corners.x)) + axis;
}
fn isBelowVolumeIso(code: u32, corner: u32) -> bool {
  return (code & (1u << corner)) != 0u;
}
fn linkVolumeFacePair(
  links: ptr<function, array<u32, 12>>, code: u32, face: u32, first: u32, second: u32
) {
  let edges = VOLUME_FACE_EDGES[face];
  let outward = (OUTWARD_VOLUME_FACE_MASK & (1u << face)) != 0u;
  // Opposite cell sides traverse the same face segment in opposite directions.
  let forward = isBelowVolumeIso(code, VOLUME_FACE_CORNERS[face][first]) != outward;
  (*links)[edges[select(second, first, forward)]] = edges[select(first, second, forward)];
}

struct VolumeLoops {
  edges: array<u32, 12>,
  lengths: array<u32, 4>,
  count: u32,
}
fn getVolumeLoops(code: u32) -> VolumeLoops {
  var result: VolumeLoops;
  if ((code & 255u) == 0u || (code & 255u) == 255u) { return result; }

  var links = array<u32, 12>(
    NO_VOLUME_EDGE, NO_VOLUME_EDGE, NO_VOLUME_EDGE, NO_VOLUME_EDGE,
    NO_VOLUME_EDGE, NO_VOLUME_EDGE, NO_VOLUME_EDGE, NO_VOLUME_EDGE,
    NO_VOLUME_EDGE, NO_VOLUME_EDGE, NO_VOLUME_EDGE, NO_VOLUME_EDGE
  );
  // contract-allow: single-invocation A cube has 6 faces.
  for (var face = 0u; face < VOLUME_FACE_COUNT; face++) {
    let corners = VOLUME_FACE_CORNERS[face];
    var crossings: array<u32, 4>;
    var crossingCount = 0u;
    // contract-allow: single-invocation A square face has 4 sides.
    for (var side = 0u; side < 4u; side++) {
      if (isBelowVolumeIso(code, corners[side]) != isBelowVolumeIso(code, corners[(side + 1u) % 4u])) {
        crossings[crossingCount] = side;
        crossingCount++;
      }
    }
    if (crossingCount == 2u) {
      linkVolumeFacePair(&links, code, face, crossings[0], crossings[1]);
    } else if (crossingCount == 4u) {
      if ((code & (1u << (VOLUME_CORNER_COUNT + face))) != 0u) {
        linkVolumeFacePair(&links, code, face, 0u, 1u);
        linkVolumeFacePair(&links, code, face, 2u, 3u);
      } else {
        linkVolumeFacePair(&links, code, face, 0u, 3u);
        linkVolumeFacePair(&links, code, face, 1u, 2u);
      }
    }
  }

  var visited = 0u;
  var cursor = 0u;
  // contract-allow: single-invocation A cube has 12 edges.
  for (var start = 0u; start < VOLUME_EDGE_COUNT; start++) {
    if (links[start] == NO_VOLUME_EDGE || (visited & (1u << start)) != 0u) { continue; }
    var edge = start;
    let first = cursor;
    // contract-allow: single-invocation A cube contour has at most 12 edges.
    for (var step = 0u; step < VOLUME_EDGE_COUNT; step++) {
      result.edges[cursor] = edge;
      cursor++;
      visited |= 1u << edge;
      edge = links[edge];
      if (edge == start) { break; }
    }
    result.lengths[result.count] = cursor - first;
    result.count++;
  }
  return result;
}

// Return a boundary fan root only when every new diagonal is off the cube faces.
fn getVolumeFanRoot(loops: VolumeLoops, first: u32, length: u32) -> u32 {
  // contract-allow: single-invocation A cube contour has at most 12 edges.
  for (var root = 0u; root < VOLUME_EDGE_COUNT; root++) {
    if (root >= length) { break; }
    let rootFaces = VOLUME_EDGE_FACE_MASKS[loops.edges[first + root]];
    var allowed = true;
    // contract-allow: single-invocation A cube contour has at most 12 edges.
    for (var step = 2u; step < VOLUME_EDGE_COUNT; step++) {
      if (step + 1u >= length) { break; }
      let edge = loops.edges[first + (root + step) % length];
      if ((rootFaces & VOLUME_EDGE_FACE_MASKS[edge]) != 0u) {
        allowed = false;
        break;
      }
    }
    if (allowed) { return root; }
  }
  return NO_VOLUME_EDGE;
}
`;

/** Vertex interpolation and gradient evaluation. @internal */
export const VOLUME_ISOSURFACE_VERTEX_WGSL = /* wgsl */ `
struct VolumeVertex {
  position: vec3f,
  normal: vec3f,
}
struct VolumeWeights {
  first: VolumeMagnitude,
  second: VolumeMagnitude,
}
struct VolumeEdgeCrossing {
  endpoint: vec3u,
  displacement: vec3f,
  weights: VolumeWeights,
  fromUpper: bool,
  lowerValue: f32,
  upperValue: f32,
}
fn getVolumeCoordinateWeights(coordinate: f32) -> VolumeWeights {
  return VolumeWeights(getVolumeDistance(1.0, coordinate), getVolumeDistance(coordinate, 0.0));
}
fn mixVolumeMagnitudes(first: VolumeMagnitude, second: VolumeMagnitude, weights: VolumeWeights) -> VolumeMagnitude {
  let firstTerm = getVolumeMagnitudeProduct(first, weights.first);
  let secondTerm = getVolumeMagnitudeProduct(second, weights.second);
  if (firstTerm.significand == 0.0) { return secondTerm; }
  if (secondTerm.significand == 0.0) { return firstTerm; }
  let exponent = max(firstTerm.exponent, secondTerm.exponent);
  let sum = frexp(ldexp(firstTerm.significand, firstTerm.exponent - exponent) +
    ldexp(secondTerm.significand, secondTerm.exponent - exponent));
  return VolumeMagnitude(sum.fract, exponent + sum.exp);
}
fn getVolumeAxisDirection(axis: u32) -> vec3u {
  return select(vec3u(0u), vec3u(1u), vec3u(0u, 1u, 2u) == vec3u(axis));
}
fn getVolumeUnitNormal(direction: vec3f, fallback: vec3f) -> vec3f {
  let magnitude = max(max(abs(direction.x), abs(direction.y)), abs(direction.z));
  if (magnitude < 0x1p-126f || !isFiniteValue(magnitude)) { return fallback; }
  let scaled = direction / magnitude;
  return scaled * inverseSqrt(dot(scaled, scaled));
}
fn getVolumeSignedDerivative(first: f32, second: f32, exponentAdjustment: i32) -> VolumeMagnitude {
  let distance = getVolumeDistance(first, second);
  return VolumeMagnitude(
    select(distance.significand, -distance.significand, getVolumeFieldKey(first) < getVolumeFieldKey(second)),
    distance.exponent + exponentAdjustment
  );
}
fn getVolumeDerivative(location: vec3u, axis: u32, centre: f32) -> VolumeMagnitude {
  var lower = location;
  var upper = location;
  lower[axis] = max(lower[axis], 1u) - 1u;
  upper[axis] = min(upper[axis] + 1u, getVolumeDimensions()[axis] - 1u);
  let lowerIndex = getVolumeSampleIndex(lower);
  let upperIndex = getVolumeSampleIndex(upper);
  let lowerValue = field[fieldOffset + lowerIndex];
  let upperValue = field[fieldOffset + upperIndex];
  let hasLower = lower[axis] != location[axis] && isVolumeSampleUsable(lowerIndex, lowerValue);
  let hasUpper = upper[axis] != location[axis] && isVolumeSampleUsable(upperIndex, upperValue);
  if (hasLower && hasUpper) { return getVolumeSignedDerivative(upperValue, lowerValue, -1); }
  if (hasLower) { return getVolumeSignedDerivative(centre, lowerValue, 0); }
  if (hasUpper) { return getVolumeSignedDerivative(upperValue, centre, 0); }
  return VolumeMagnitude(0.0, 0);
}
fn getVolumeWorldDerivative(local: VolumeMagnitude, axis: u32) -> VolumeMagnitude {
  let spacing = frexp(getVolumeSpacing()[axis]);
  let quotient = frexp(local.significand / spacing.fract);
  return VolumeMagnitude(quotient.fract, local.exponent + quotient.exp - spacing.exp);
}
fn getVolumeEdgeDerivative(
  nearPoint: vec3u, farPoint: vec3u, nearValue: f32, farValue: f32, weights: VolumeWeights, axis: u32
) -> VolumeMagnitude {
  return getVolumeWorldDerivative(
    mixVolumeMagnitudes(
      getVolumeDerivative(nearPoint, axis, nearValue), getVolumeDerivative(farPoint, axis, farValue), weights
    ),
    axis
  );
}
fn getVolumeWorldNormal(
  horizontal: VolumeMagnitude, vertical: VolumeMagnitude, depth: VolumeMagnitude, fallback: vec3f
) -> vec3f {
  let significands = vec3f(horizontal.significand, vertical.significand, depth.significand);
  let nonzero = significands != vec3f(0.0);
  if (!any(nonzero)) { return fallback; }
  let exponents = vec3i(horizontal.exponent, vertical.exponent, depth.exponent);
  let nonzeroExponents = select(vec3i(-1024), exponents, nonzero);
  let commonExponent = max(max(nonzeroExponents.x, nonzeroExponents.y), nonzeroExponents.z);
  return getVolumeUnitNormal(ldexp(significands, min(vec3i(0), exponents - commonExponent)), fallback);
}

fn getVolumeAffineCoordinate(origin: f32, spacing: f32, index: u32) -> f32 {
  if (index == 0u) { return origin; }
  var coordinate: array<u32, 19>;
  addVolumeProduct(&coordinate, origin, 1.0, 1u, false);
  addVolumeProduct(&coordinate, spacing, 1.0, index, false);
  let magnitude = getVolumeIntegerMagnitude(&coordinate);
  // Every subnormal affine sample is an exact multiple of the smallest binary32 value.
  if (magnitude.exponent <= -126) {
    let word = u32(ldexp(abs(magnitude.significand), magnitude.exponent + 149));
    return bitcast<f32>(word | select(0u, VOLUME_SIGN_BIT, magnitude.significand < 0.0));
  }
  return ldexp(magnitude.significand, magnitude.exponent);
}

fn compareVolumeQuotientToMidpoint(
  numerator: array<u32, 19>, negativeNumerator: bool, fieldMinimum: f32,
  fieldMaximum: f32, lowerWord: u32, upperWord: u32
) -> i32 {
  // Compare 2*abs(numerator) against (lower+upper)*abs(second-first) exactly.
  var difference = numerator;
  let lower = bitcast<f32>(lowerWord);
  let upper = bitcast<f32>(upperWord);
  addVolumeProduct(&difference, lower, fieldMaximum, 1u, !negativeNumerator);
  addVolumeProduct(&difference, upper, fieldMaximum, 1u, !negativeNumerator);
  addVolumeProduct(&difference, lower, fieldMinimum, 1u, negativeNumerator);
  addVolumeProduct(&difference, upper, fieldMinimum, 1u, negativeNumerator);
  return getVolumeIntegerSign(&difference) * select(1, -1, negativeNumerator);
}

fn getVolumeCrossingCoordinate(
  origin: f32, spacing: f32, lowerIndex: u32, first: f32, second: f32, isovalue: f32
) -> f32 {
  // Form the numerator before rounding or dividing. This retains a residual as small as
  // the isovalue when the two large coordinate contributions cancel around the midpoint.
  // world = (origin*(second-first) + spacing*(index*second-(index+1)*first+iso)) / (second-first).
  var twiceNumerator: array<u32, 19>;
  addVolumeProduct(&twiceNumerator, origin, second, 2u, false);
  addVolumeProduct(&twiceNumerator, origin, first, 2u, true);
  addVolumeProduct(&twiceNumerator, spacing, second, 2u * lowerIndex, false);
  addVolumeProduct(&twiceNumerator, spacing, first, 2u * (lowerIndex + 1u), true);
  addVolumeProduct(&twiceNumerator, spacing, isovalue, 2u, false);
  let magnitude = getVolumeIntegerMagnitude(&twiceNumerator);
  if (magnitude.significand == 0.0) { return 0.0; }
  let negativeNumerator = magnitude.significand < 0.0;
  let descending = getVolumeFieldKey(second) < getVolumeFieldKey(first);
  let fieldMinimum = select(first, second, descending);
  let fieldMaximum = select(second, first, descending);
  let span = getVolumeDistance(first, second);
  let quotient = frexp(abs(magnitude.significand) / span.significand);
  let exponent = magnitude.exponent - span.exponent + quotient.exp - 1;
  let maximumWord = bitcast<u32>(VOLUME_MAXIMUM_FINITE);
  var word = maximumWord;
  if (exponent <= -126) {
    // Form the bits directly so subnormal coordinates do not depend on ldexp preserving them.
    word = u32(round(ldexp(quotient.fract, exponent + 149)));
  } else if (exponent <= 128) {
    word = min(maximumWord, bitcast<u32>(ldexp(quotient.fract, exponent)));
  }
  // The normalized division gives a seed within a few ulps. Use the exact remainder,
  // including discarded field and numerator bits, to choose between adjacent values.
  // contract-allow: single-invocation Eight corrections cover the error of the normalized f32 division.
  for (var correction = 0u; correction < 8u; correction++) {
    let odd = (word & 1u) != 0u;
    if (word > 0u) {
      let side = compareVolumeQuotientToMidpoint(twiceNumerator, negativeNumerator,
        fieldMinimum, fieldMaximum, word - 1u, word);
      if (side < 0 || (side == 0 && odd)) { word--; continue; }
    }
    if (word < maximumWord) {
      let side = compareVolumeQuotientToMidpoint(twiceNumerator, negativeNumerator,
        fieldMinimum, fieldMaximum, word, word + 1u);
      if (side > 0 || (side == 0 && odd)) { word++; continue; }
    }
    break;
  }
  let coordinate = bitcast<f32>(word | select(0u, VOLUME_SIGN_BIT, negativeNumerator != descending));
  let lower = getVolumeAffineCoordinate(origin, spacing, lowerIndex);
  let upper = getVolumeAffineCoordinate(origin, spacing, lowerIndex + 1u);
  if (getVolumeFieldKey(coordinate) < getVolumeFieldKey(lower)) { return lower; }
  if (getVolumeFieldKey(coordinate) > getVolumeFieldKey(upper)) { return upper; }
  return coordinate;
}

fn getVolumeEdgeCrossing(lower: vec3u, axis: u32) -> VolumeEdgeCrossing {
  let direction = getVolumeAxisDirection(axis);
  let upper = lower + direction;
  let lowerValue = field[fieldOffset + getVolumeSampleIndex(lower)];
  let upperValue = field[fieldOffset + getVolumeSampleIndex(upper)];
  let isovalue = getVolumeIsovalue();
  let lowerDistance = getVolumeDistance(lowerValue, isovalue);
  let upperDistance = getVolumeDistance(upperValue, isovalue);
  let fromUpper = isVolumeMagnitudeLess(upperDistance, lowerDistance);
  let near = select(lower, upper, fromUpper);
  var nearDistance = lowerDistance;
  var farDistance = upperDistance;
  if (fromUpper) {
    nearDistance = upperDistance;
    farDistance = lowerDistance;
  }
  var weights = VolumeWeights(VolumeMagnitude(0.5, 1), VolumeMagnitude(0.0, 0));
  if (nearDistance.significand != 0.0) {
    let ratio = frexp(nearDistance.significand / farDistance.significand);
    let exponent = nearDistance.exponent - farDistance.exponent + ratio.exp;
    let denominator = 1.0 + ldexp(ratio.fract, exponent);
    let nearWeight = frexp(1.0 / denominator);
    let farWeight = frexp(ratio.fract / denominator);
    weights = VolumeWeights(VolumeMagnitude(nearWeight.fract, nearWeight.exp),
      VolumeMagnitude(farWeight.fract, exponent + farWeight.exp));
  }
  let fraction = ldexp(weights.second.significand, weights.second.exponent);
  let displacement = vec3f(direction) * select(fraction, -fraction, fromUpper);
  return VolumeEdgeCrossing(near, displacement, weights, fromUpper, lowerValue, upperValue);
}

fn getVolumeAffinePosition(location: vec3u) -> vec3f {
  let origin = getVolumeOrigin();
  let spacing = getVolumeSpacing();
  return vec3f(
    getVolumeAffineCoordinate(origin.x, spacing.x, location.x),
    getVolumeAffineCoordinate(origin.y, spacing.y, location.y),
    getVolumeAffineCoordinate(origin.z, spacing.z, location.z)
  );
}

fn getVolumeEdgeDirection(axis: u32, crossing: VolumeEdgeCrossing) -> vec3f {
  return vec3f(getVolumeAxisDirection(axis)) *
    select(-1.0, 1.0, getVolumeFieldKey(crossing.lowerValue) < getVolumeFieldKey(crossing.upperValue));
}

fn getVolumeEdgeVertex(lower: vec3u, axis: u32) -> VolumeVertex {
  let crossing = getVolumeEdgeCrossing(lower, axis);
  let upper = lower + getVolumeAxisDirection(axis);
  let near = crossing.endpoint;
  let far = select(upper, lower, crossing.fromUpper);
  let nearValue = select(crossing.lowerValue, crossing.upperValue, crossing.fromUpper);
  let farValue = select(crossing.upperValue, crossing.lowerValue, crossing.fromUpper);
  let normal = getVolumeWorldNormal(
    getVolumeEdgeDerivative(near, far, nearValue, farValue, crossing.weights, 0u),
    getVolumeEdgeDerivative(near, far, nearValue, farValue, crossing.weights, 1u),
    getVolumeEdgeDerivative(near, far, nearValue, farValue, crossing.weights, 2u),
    getVolumeEdgeDirection(axis, crossing)
  );
  var position = getVolumeAffinePosition(lower);
  position[axis] = getVolumeCrossingCoordinate(getVolumeOrigin()[axis], getVolumeSpacing()[axis],
    lower[axis], crossing.lowerValue, crossing.upperValue, getVolumeIsovalue());
  return VolumeVertex(position, normal);
}

fn getVolumeTrilinearValue(samples: array<VolumeMagnitude, 8>, point: vec3f) -> VolumeMagnitude {
  let horizontal = getVolumeCoordinateWeights(point.x);
  let vertical = getVolumeCoordinateWeights(point.y);
  let depth = getVolumeCoordinateWeights(point.z);
  let lower = mixVolumeMagnitudes(
    mixVolumeMagnitudes(samples[0], samples[1], horizontal),
    mixVolumeMagnitudes(samples[2], samples[3], horizontal), vertical
  );
  let upper = mixVolumeMagnitudes(
    mixVolumeMagnitudes(samples[4], samples[5], horizontal),
    mixVolumeMagnitudes(samples[6], samples[7], horizontal), vertical
  );
  return mixVolumeMagnitudes(lower, upper, depth);
}

fn getVolumeHubCrossing(
  rawSamples: array<f32, 8>, loops: VolumeLoops, first: u32, length: u32, centre: vec3f
) -> vec3f {
  let isovalue = getVolumeIsovalue();
  var samples: array<VolumeMagnitude, 8>;
  // contract-allow: single-invocation A cube has 8 corner samples.
  for (var corner = 0u; corner < VOLUME_CORNER_COUNT; corner++) {
    samples[corner] = getVolumeSignedDerivative(rawSamples[corner], isovalue, 0);
  }
  let value = getVolumeTrilinearValue(samples, centre);
  if (value.significand == 0.0) { return centre; }
  let below = value.significand < 0.0;
  var bracket = NO_VOLUME_EDGE;
  var equalCorner = NO_VOLUME_EDGE;
  // Try corners belonging to this contour before leaving its neighbourhood.
  // contract-allow: single-invocation A cube contour has at most 12 edges.
  for (var step = 0u; step < VOLUME_EDGE_COUNT; step++) {
    if (step >= length) { break; }
    let corners = VOLUME_EDGES[loops.edges[first + step]];
    let firstValue = samples[corners.x].significand;
    let secondValue = samples[corners.y].significand;
    if ((firstValue < 0.0) != below && firstValue != 0.0) { bracket = corners.x; break; }
    if ((secondValue < 0.0) != below && secondValue != 0.0) { bracket = corners.y; break; }
    if (firstValue == 0.0) { equalCorner = corners.x; }
    if (secondValue == 0.0) { equalCorner = corners.y; }
  }
  // A level attained only at the cube boundary can have no strictly interior root.
  if (bracket == NO_VOLUME_EDGE) {
    if (equalCorner != NO_VOLUME_EDGE) { return vec3f(getVolumeCornerLocation(equalCorner)); }
    return centre;
  }
  var lower = centre;
  var upper = vec3f(getVolumeCornerLocation(bracket));
  var lowerValue = value;
  var upperValue = samples[bracket];
  // contract-allow: single-invocation 150 halvings span binary32 precision from 1 to the smallest subnormal in [0, 1].
  for (var iteration = 0u; iteration < 150u; iteration++) {
    let midpoint = 0.5 * lower + 0.5 * upper;
    if (all(midpoint == lower) || all(midpoint == upper)) { break; }
    let midpointValue = getVolumeTrilinearValue(samples, midpoint);
    if (midpointValue.significand == 0.0) { return midpoint; }
    if ((midpointValue.significand < 0.0) == below) {
      lower = midpoint;
      lowerValue = midpointValue;
    } else {
      upper = midpoint;
      upperValue = midpointValue;
    }
  }
  let lowerResidual = VolumeMagnitude(abs(lowerValue.significand), lowerValue.exponent);
  let upperResidual = VolumeMagnitude(abs(upperValue.significand), upperValue.exponent);
  return select(upper, lower, isVolumeMagnitudeLess(lowerResidual, upperResidual));
}

fn getVolumeHubDerivative(samples: array<f32, 8>, point: vec3f, axis: u32) -> VolumeMagnitude {
  // Differentiation along an axis leaves the bilinear interpolation of its four axial differences.
  let axisBit = 1u << axis;
  let firstOtherAxis = (axis + 1u) % 3u;
  let secondOtherAxis = (axis + 2u) % 3u;
  let firstBit = 1u << firstOtherAxis;
  let secondBit = 1u << secondOtherAxis;
  let bothBits = firstBit | secondBit;
  let firstWeights = getVolumeCoordinateWeights(point[firstOtherAxis]);
  let lower = mixVolumeMagnitudes(
    getVolumeSignedDerivative(samples[axisBit], samples[0], 0),
    getVolumeSignedDerivative(samples[axisBit | firstBit], samples[firstBit], 0), firstWeights
  );
  let upper = mixVolumeMagnitudes(
    getVolumeSignedDerivative(samples[axisBit | secondBit], samples[secondBit], 0),
    getVolumeSignedDerivative(samples[axisBit | bothBits], samples[bothBits], 0), firstWeights
  );
  return getVolumeWorldDerivative(
    mixVolumeMagnitudes(lower, upper, getVolumeCoordinateWeights(point[secondOtherAxis])), axis
  );
}

fn getVolumeHubPosition(cell: vec3u, crossing: vec3f) -> vec3f {
  let base = getVolumeAffinePosition(cell);
  let spacing = getVolumeSpacing();
  var position = vec3f(0.0);
  // contract-allow: single-invocation The affine has exactly 3 axes.
  for (var axis = 0u; axis < 3u; axis++) {
    if (max(base[axis], spacing[axis]) <= 0x1p126f) {
      position[axis] = fma(crossing[axis], spacing[axis], base[axis]);
    } else {
      // Keep rounded intermediates finite at the end of the preflighted affine range.
      let halfPosition = fma(crossing[axis], 0.5 * spacing[axis], 0.5 * base[axis]);
      position[axis] = 2.0 * min(halfPosition, 0.5 * VOLUME_MAXIMUM_FINITE);
    }
  }
  return position;
}

fn getVolumeHubVertex(cell: vec3u, loops: VolumeLoops, first: u32, length: u32) -> VolumeVertex {
  var samples: array<f32, 8>;
  // contract-allow: single-invocation A cube has 8 corner samples.
  for (var corner = 0u; corner < VOLUME_CORNER_COUNT; corner++) {
    let sampleIndex = getVolumeSampleIndex(cell + getVolumeCornerLocation(corner));
    samples[corner] = field[fieldOffset + sampleIndex];
  }
  var localSum = vec3f(0.0);
  var fallback = vec3f(0.0);
  // contract-allow: single-invocation A cube contour has at most 12 edges.
  for (var step = 0u; step < VOLUME_EDGE_COUNT; step++) {
    if (step >= length) { break; }
    let corners = VOLUME_EDGES[loops.edges[first + step]];
    let axis = (corners.x ^ corners.y) >> 1u;
    let edge = getVolumeEdgeCrossing(cell + getVolumeCornerLocation(corners.x), axis);
    localSum += vec3f(edge.endpoint - cell) + edge.displacement;
    if (step == 0u) { fallback = getVolumeEdgeDirection(axis, edge); }
  }
  let crossing = getVolumeHubCrossing(samples, loops, first, length, localSum / f32(length));
  let normal = getVolumeWorldNormal(
    getVolumeHubDerivative(samples, crossing, 0u),
    getVolumeHubDerivative(samples, crossing, 1u),
    getVolumeHubDerivative(samples, crossing, 2u),
    fallback
  );
  return VolumeVertex(getVolumeHubPosition(cell, crossing), normal);
}
`;
