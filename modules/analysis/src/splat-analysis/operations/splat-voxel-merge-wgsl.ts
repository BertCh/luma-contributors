// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';

/** Helpers shared by merge passes that read the packed frame parameters. @internal */
export const SPLAT_MERGE_GRID_WGSL = /* wgsl */ `
fn isMergeVectorFinite(value: vec3f) -> bool {
  return isSplatFinite(value.x) && isSplatFinite(value.y) && isSplatFinite(value.z);
}
fn getMergeOrigin() -> vec3f {
  return vec3f(parameters[parametersOffset], parameters[parametersOffset + 1u],
    parameters[parametersOffset + 2u]);
}
fn getMergeCellSize() -> f32 { return parameters[parametersOffset + 3u]; }
fn getMergeMinimumScale() -> f32 { return parameters[parametersOffset + 4u]; }
fn isMergeParametersValid() -> bool {
  let cellSize = getMergeCellSize();
  let minimumScale = getMergeMinimumScale();
  return isMergeVectorFinite(getMergeOrigin()) &&
    isSplatFinite(cellSize) && cellSize >= 0x1p-126 &&
    isSplatFinite(minimumScale) && minimumScale >= 0x1p-126;
}
`;

/** Exact positive float32 significands and spacings, including subnormals. @internal */
export const SPLAT_MERGE_DYADIC_WGSL = /* wgsl */ `
${UINT64_WGSL}

fn getMergeMagnitudeBits(value: f32) -> u32 { return bitcast<u32>(value) & 0x7fffffffu; }
fn getMergeSignificand(bits: u32) -> u32 {
  return (bits & 0x7fffffu) | select(0u, 0x800000u, bits >= 0x800000u);
}
fn getMergeSpacing(bits: u32) -> i32 { return i32(max(1u, bits >> 23u)) - 150; }
`;

/** Resolves voxel faces with exact comparisons between dyadic quantities. @internal */
export const SPLAT_MERGE_FACE_WGSL = /* wgsl */ `
${SPLAT_MERGE_DYADIC_WGSL}

struct MergeFaceTerm {
  words: vec2u,
  exponent: i32,
}

fn makeMergeFaceTerm(words: vec2u, spacing: i32) -> MergeFaceTerm {
  if (all(words == vec2u(0u))) { return MergeFaceTerm(words, -1024); }
  let highest = select(31u - countLeadingZeros(words.y), 63u - countLeadingZeros(words.x), words.x != 0u);
  // Put the leading bit at 62 to leave room for addition.
  return MergeFaceTerm(shiftLeftUint64(words, 62u - highest), spacing + i32(highest));
}

fn compareMergeFaceSum(first: MergeFaceTerm, second: MergeFaceTerm, boundary: MergeFaceTerm) -> i32 {
  let exponent = max(max(first.exponent, second.exponent), boundary.exponent);
  let firstShift = u32(exponent - first.exponent);
  let secondShift = u32(exponent - second.exponent);
  let targetShift = u32(exponent - boundary.exponent);
  let firstWords = shiftRightUint64(first.words, firstShift);
  let secondWords = shiftRightUint64(second.words, secondShift);
  let targetWords = shiftRightUint64(boundary.words, targetShift);
  // If the boundary is largest, it has no discarded bits and at most one summand can
  // discard bits in a close comparison. If a summand is largest and the boundary has
  // discarded bits, their normalized mantissas are already far apart.
  let comparison = compareUint64(addUint64(firstWords, secondWords), targetWords);
  if (comparison != 0) { return comparison; }
  let lost = any(shiftLeftUint64(firstWords, firstShift) != first.words) ||
    any(shiftLeftUint64(secondWords, secondShift) != second.words);
  return select(0, 1, lost);
}

fn isMergeAtOrAboveFace(position: f32, origin: f32, cellSize: f32, face: u32) -> bool {
  let positionBits = getMergeMagnitudeBits(position);
  let originBits = getMergeMagnitudeBits(origin);
  let sizeBits = getMergeMagnitudeBits(cellSize);
  let positionTerm = makeMergeFaceTerm(vec2u(0u, getMergeSignificand(positionBits)), getMergeSpacing(positionBits));
  let originTerm = makeMergeFaceTerm(vec2u(0u, getMergeSignificand(originBits)), getMergeSpacing(originBits));
  let distance = makeMergeFaceTerm(multiplyUint32Wide(getMergeSignificand(sizeBits), face), getMergeSpacing(sizeBits));
  let negativeOrigin = (bitcast<u32>(origin) >> 31u) != 0u && originBits != 0u;
  if ((bitcast<u32>(position) >> 31u) != 0u && positionBits != 0u) {
    return negativeOrigin && compareMergeFaceSum(positionTerm, distance, originTerm) <= 0;
  }
  if (negativeOrigin) {
    return compareMergeFaceSum(positionTerm, originTerm, distance) >= 0;
  }
  return compareMergeFaceSum(originTerm, distance, positionTerm) <= 0;
}
`;

/** Exact 96-bit mass key and its normalized float32 approximation. @internal */
export const SPLAT_MERGE_MASS_WGSL = /* wgsl */ `
${SPLAT_MERGE_DYADIC_WGSL}
struct MergeMass {
  fraction: f32,
  exponent: i32,
  words: vec3u,
}

fn makeMergeMass(words: vec3u, exponent: i32) -> MergeMass {
  let mantissa = words.x >> 8u;
  let remainder = words.x & 255u;
  let roundUp = remainder > 128u ||
    (remainder == 128u && (words.y != 0u || words.z != 0u || (mantissa & 1u) != 0u));
  return MergeMass(f32(mantissa + u32(roundUp)) * 0x1p-24, exponent, words);
}
fn getMergeScaleOrder(scale: vec3f) -> vec3u {
  let words = bitcast<vec3u>(scale);
  var order = vec3u(0u, 1u, 2u);
  if (words[order.x] > words[order.y]) { order = order.yxz; }
  if (words[order.y] > words[order.z]) { order = order.xzy; }
  if (words[order.x] > words[order.y]) { order = order.yxz; }
  return order;
}
fn getMergeMass(scale: vec3f, opacity: f32) -> MergeMass {
  if (getMergeMagnitudeBits(opacity) == 0u) { return makeMergeMass(vec3u(0u), 0); }
  let bits = bitcast<vec4u>(vec4f(scale, opacity));
  let significands = vec4u(getMergeSignificand(bits.x), getMergeSignificand(bits.y),
    getMergeSignificand(bits.z), getMergeSignificand(bits.w));
  let shifts = countLeadingZeros(significands) - vec4u(8u);
  let normalized = significands << shifts;
  let pair = multiplyUint32Wide(normalized.x, normalized.y);
  let tripleLow = multiplyUint32Wide(pair.y, normalized.z);
  let tripleHigh = addUint64(multiplyUint32Wide(pair.x, normalized.z), vec2u(0u, tripleLow.x));
  let low = multiplyUint32Wide(tripleLow.y, normalized.w);
  let middle = addUint64(multiplyUint32Wide(tripleHigh.y, normalized.w), vec2u(0u, low.x));
  let high = tripleHigh.x * normalized.w + middle.x;
  // Each normalized factor has 24 bits, so the 96-bit product needs at most three left shifts.
  let shift = countLeadingZeros(high);
  let words = vec3u(high << shift, middle.y << shift, low.y << shift) |
    (vec3u(middle.y >> 1u, low.y >> 1u, 0u) >> vec3u(31u - shift));
  let exponent = getMergeSpacing(bits.x) + getMergeSpacing(bits.y) +
    getMergeSpacing(bits.z) + getMergeSpacing(bits.w) -
    i32(shifts.x + shifts.y + shifts.z + shifts.w + shift) + 96;
  return makeMergeMass(words, exponent);
}

fn isMergeMassGreater(left: MergeMass, right: MergeMass) -> bool {
  if (right.words.x == 0u) { return left.words.x != 0u; }
  if (left.exponent != right.exponent) { return left.exponent > right.exponent; }
  if (left.words.x != right.words.x) { return left.words.x > right.words.x; }
  return isLessUint64(right.words.yz, left.words.yz);
}

struct MergeAlignedMass {
  words: vec4u,
  discarded: bool,
}

// Store 96 fraction bits at the largest input exponent and leave a word for the sum of 4096
// rows. Keep track of each term with omitted bits for a conservative saturation comparison.
fn shiftMergeMass(words: vec3u, shift: i32) -> MergeAlignedMass {
  if (shift == 0) { return MergeAlignedMass(vec4u(0u, words), false); }
  if (shift < 0) {
    let bits = u32(-shift); // The volume comparison bounds this to at most 12.
    let carry = vec4u(words, 0u) >> vec4u(32u - bits);
    return MergeAlignedMass((vec4u(0u, words) << vec4u(bits)) | carry, false);
  }
  if (shift >= 96) { return MergeAlignedMass(vec4u(0u), any(words != vec3u(0u))); }
  let whole = u32(shift) / 32u;
  let bits = u32(shift) % 32u;
  var retained = words;
  var lost = false;
  if (whole == 2u) {
    retained = vec3u(0u, 0u, words.x);
    lost = words.y != 0u || words.z != 0u;
  } else if (whole == 1u) {
    retained = vec3u(0u, words.xy);
    lost = words.z != 0u;
  }
  if (bits != 0u) {
    lost = lost || (retained.z & ((1u << bits) - 1u)) != 0u;
    retained = (retained >> vec3u(bits)) | (vec3u(0u, retained.xy) << vec3u(32u - bits));
  }
  return MergeAlignedMass(vec4u(0u, retained), lost);
}

fn addMergeMassWords(first: vec4u, second: vec4u) -> vec4u {
  let low = addUint64(first.zw, second.zw);
  let high = addUint64(addUint64(first.xy, second.xy),
    vec2u(0u, u32(isLessUint64(low, first.zw))));
  return vec4u(high, low);
}
fn compareMergeMassWords(first: vec4u, second: vec4u) -> i32 {
  let high = compareUint64(first.xy, second.xy);
  return select(compareUint64(first.zw, second.zw), high, high != 0);
}

fn classifyMergeSaturation(sum: vec4u, discardedCount: u32, exponent: i32, volume: MergeMass) -> u32 {
  if (volume.exponent > exponent + 12) { return 0u; }
  let volumeLimit = shiftMergeMass(volume.words, exponent - volume.exponent);
  let comparison = compareMergeMassWords(sum, volumeLimit.words);
  if (comparison > 0 || (comparison == 0 && !volumeLimit.discarded && discardedCount != 0u)) {
    return 1u;
  }
  if (discardedCount != 0u && compareMergeMassWords(
      addMergeMassWords(sum, vec4u(0u, 0u, 0u, discardedCount)), volumeLimit.words) > 0) {
    return 2u; // The sub-quantum terms could change the comparison.
  }
  return 0u;
}

`;

/** Reads precomputed weights in sorted input-row order. @internal */
export const SPLAT_MERGE_READ_MASS_WGSL = /* wgsl */ `
fn readMergeMass(row: u32) -> MergeMass {
  let offset = weightsOffset + 4u * row;
  return makeMergeMass(vec3u(weights[offset], weights[offset + 1u], weights[offset + 2u]),
    bitcast<i32>(weights[offset + 3u]));
}
fn getMergeWeight(mass: MergeMass, maximumExponent: i32) -> f32 {
  if (mass.fraction == 0.0) { return 0.0; }
  return ldexp(mass.fraction, mass.exponent - maximumExponent);
}
`;

/** Reads the packed scale and position columns. @internal */
export const SPLAT_MERGE_POSITION_WGSL = /* wgsl */ `
fn getMergePosition(row: u32) -> vec3f {
  let offset = positionsOffset + 3u * row;
  return vec3f(positions[offset], positions[offset + 1u], positions[offset + 2u]);
}
fn getMergeScale(row: u32) -> vec3f {
  let offset = scalesOffset + 3u * row;
  return vec3f(scales[offset], scales[offset + 1u], scales[offset + 2u]);
}
`;

/** The x-fastest bounded uint32 grid key. @internal */
export const SPLAT_MERGE_CELL_WGSL = /* wgsl */ `
fn getMergeCellKey(cell: vec3u) -> u32 {
  return cell.x + COLUMNS * (cell.y + ROWS * cell.z);
}

`;

/** Loads a quaternion from the packed (not 16-byte-aligned per view) input words. @internal */
export const SPLAT_MERGE_ROTATION_WGSL = /* wgsl */ `
fn getMergeRotation(row: u32) -> vec4f {
  let offset = rotationsOffset + 4u * row;
  return vec4f(rotations[offset], rotations[offset + 1u], rotations[offset + 2u],
    rotations[offset + 3u]);
}
`;

/** Shared mass and covariance fitting for voxel merge and simplify. @internal */
export const SPLAT_MERGE_FIT_WGSL = /* wgsl */ `
${ADDITION_ROUNDING_ERROR_WGSL}

fn addMergeWeight(sum: ptr<function, f32>, error: ptr<function, f32>, weight: f32) {
  let next = *sum + weight;
  *error += getAdditionRoundingError(*sum, weight, next);
  *sum = next;
}
fn getMergeWeightTotal(sum: f32, error: f32) -> f32 {
  return sum + error;
}

struct MergeFittedOpacity {
  opacity: f32,
  lostPositiveMass: bool,
}

// The caller checks for zero source mass and classifies exact saturation before this conversion.
fn getMergeFittedOpacity(weightSum: f32, massExponent: i32, volume: MergeMass) -> MergeFittedOpacity {
  let total = frexp(weightSum);
  let exponent = total.exp + massExponent - volume.exponent;
  if (exponent > 1) { return MergeFittedOpacity(1.0, false); }
  let opacity = min(1.0, ldexp(total.fract / volume.fraction, exponent));
  return MergeFittedOpacity(opacity, opacity == 0.0);
}

fn getMergeMaximumComponent(value: vec3f) -> f32 {
  let magnitudes = abs(value);
  return max(magnitudes.x, max(magnitudes.y, magnitudes.z));
}
fn getMergeUnitVector(value: vec3f, exponent: i32) -> vec3f {
  return vec3f(ldexp(value.x, exponent), ldexp(value.y, exponent), ldexp(value.z, exponent));
}
fn getMergeVectorAddError(first: vec3f, second: vec3f, sum: vec3f) -> vec3f {
  return vec3f(getAdditionRoundingError(first.x, second.x, sum.x),
    getAdditionRoundingError(first.y, second.y, sum.y),
    getAdditionRoundingError(first.z, second.z, sum.z));
}

fn getMergeNorm(value: vec3f) -> f32 {
  let largest = getMergeMaximumComponent(value);
  if (!(largest > 0.0)) { return 0.0; }
  let exponent = frexp(largest).exp;
  return ldexp(length(getMergeUnitVector(value, clamp(-exponent, -128, 128))), exponent);
}

// Append a weighted row to a triangular covariance factor using Givens rotations. Store the
// factor as three rows, so the next update can use the same row orientation as the input.
fn appendMergeFactor(rows: ptr<function, mat3x3f>, value: vec3f) {
  var pending = value;
  for (var axis = 0u; axis < 3u; axis++) {
    let offDiagonal = pending[axis];
    if (offDiagonal == 0.0) { continue; }
    let row = (*rows)[axis];
    let diagonal = row[axis];
    if (diagonal == 0.0) {
      (*rows)[axis] = pending;
      return;
    }
    let normal = getMergeNorm(vec3f(diagonal, offDiagonal, 0.0));
    if (!(normal > 0.0)) { continue; }
    let exponent = frexp(normal).exp;
    let shift = clamp(-exponent, -128, 128);
    let rotation = vec2f(ldexp(diagonal, shift), ldexp(offDiagonal, shift)) / ldexp(normal, shift);
    var updated = row * rotation.x + pending * rotation.y;
    updated[axis] = normal;
    (*rows)[axis] = updated;
    pending = pending * rotation.x - row * rotation.y;
    pending[axis] = 0.0;
  }
}

fn rotateMergeFactor(columns: ptr<function, mat3x3f>, axes: ptr<function, mat3x3f>,
  firstAxis: u32, secondAxis: u32) -> bool {
  let first = (*columns)[firstAxis];
  let second = (*columns)[secondAxis];
  let firstLength = getMergeNorm(first);
  let secondLength = getMergeNorm(second);
  if (!(min(firstLength, secondLength) > 0.0)) { return false; }
  // Pair-local normalization tests correlation even beside a much longer third axis.
  let firstShift = clamp(-frexp(firstLength).exp, -128, 128);
  let secondShift = clamp(-frexp(secondLength).exp, -128, 128);
  let correlation = dot(getMergeUnitVector(first, firstShift) / ldexp(firstLength, firstShift),
    getMergeUnitVector(second, secondShift) / ldexp(secondLength, secondShift));
  if (abs(correlation) <= 2.5e-7) { return false; }
  let sharedShift = clamp(-frexp(max(firstLength, secondLength)).exp, -128, 128);
  let firstNorm = ldexp(firstLength, sharedShift);
  let secondNorm = ldexp(secondLength, sharedShift);
  let difference = (secondNorm - firstNorm) * (secondNorm + firstNorm);
  let coupling = 2.0 * firstNorm * secondNorm * correlation;
  let denominator = abs(difference) + getMergeNorm(vec3f(difference, coupling, 0.0));
  if (!(denominator > 0.0) || coupling == 0.0) { return false; }
  let tangent = select(-coupling, coupling, difference >= 0.0) / denominator;
  let cosine = inverseSqrt(1.0 + tangent * tangent);
  let sine = tangent * cosine;
  (*columns)[firstAxis] = first * cosine - second * sine;
  (*columns)[secondAxis] = first * sine + second * cosine;
  let firstVector = (*axes)[firstAxis];
  let secondVector = (*axes)[secondAxis];
  (*axes)[firstAxis] = firstVector * cosine - secondVector * sine;
  (*axes)[secondAxis] = firstVector * sine + secondVector * cosine;
  return true;
}

fn getMergeQuaternion(first: vec3f, second: vec3f) -> vec4f {
  // A cross product fixes the handedness without changing the covariance of the third axis.
  let third = cross(first, second);
  // Select the largest quaternion component before normalizing. This avoids division by the
  // trace near a half turn. Each branch constructs the quaternion times four times that component.
  let magnitudes = vec4f(
    1.0 + first.x + second.y + third.z,
    1.0 + first.x - second.y - third.z,
    1.0 - first.x + second.y - third.z,
    1.0 - first.x - second.y + third.z);
  let largest = max(max(magnitudes.x, magnitudes.y), max(magnitudes.z, magnitudes.w));
  var quaternion: vec4f;
  if (largest == magnitudes.x) {
    quaternion = vec4f(magnitudes.x, second.z - third.y, third.x - first.z, first.y - second.x);
  } else if (largest == magnitudes.y) {
    quaternion = vec4f(second.z - third.y, magnitudes.y, first.y + second.x, first.z + third.x);
  } else if (largest == magnitudes.z) {
    quaternion = vec4f(third.x - first.z, first.y + second.x, magnitudes.z, second.z + third.y);
  } else {
    quaternion = vec4f(first.y - second.x, first.z + third.x, second.z + third.y, magnitudes.w);
  }
  let unit = getSplatUnitQuaternion(quaternion);
  let canonical = select(unit, -unit, unit.x < 0.0);
  return vec4f(abs(canonical.x), canonical.yzw);
}
`;
