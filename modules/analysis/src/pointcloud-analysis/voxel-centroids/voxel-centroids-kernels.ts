// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';

export function getVoxelGridValidityWGSL(gridSize: readonly [number, number, number]): string {
  // The power-of-two bound ensures every grid axis spans at most 2^127.
  const maximumSizeExponent = 127 - Math.ceil(Math.log2(Math.max(...gridSize)));
  return /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
fn validVoxelGrid() -> bool {
  let sizeWord = bitcast<u32>(readParameters(3u));
  return sizeWord >= 0x00800000u && sizeWord <= bitcast<u32>(0x1p+${maximumSizeExponent}f) &&
    isFiniteValue(readParameters(0u)) && isFiniteValue(readParameters(1u)) &&
    isFiniteValue(readParameters(2u));
}`;
}

const VOXEL_FACE_COMPARISON_WGSL = /* wgsl */ `
${UINT64_WGSL}
// In units of 2^-149, a float32 significand is shifted by at most 253 bits.
// Multiplying it by a face index <= 2^24 still fits in ten signed words.
fn addVoxelFaceTerm(total: ptr<function, array<u32, 10>>, word: u32, factor: u32, negate: bool) {
  let magnitude = word & 0x7fffffffu;
  if (magnitude == 0u || factor == 0u) { return; }
  let exponent = magnitude >> 23u;
  let significand = (magnitude & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
  let shift = max(exponent, 1u) - 1u;
  let product = multiplyUint32Wide(significand, factor);
  let bit = shift % 32u;
  let words = shiftLeftUint64(product, bit);
  var top = 0u;
  if (bit != 0u) { top = product.x >> (32u - bit); }
  let firstWord = shift / 32u;
  let subtract = ((word & 0x80000000u) != 0u) != negate;
  var carry = 0u;
  for (var slot = firstWord; slot < 10u; slot++) {
    let relative = slot - firstWord;
    var addend = 0u;
    if (relative == 0u) { addend = words.y; }
    else if (relative == 1u) { addend = words.x; }
    else if (relative == 2u) { addend = top; }
    else if (carry == 0u) { break; }
    let previous = (*total)[slot];
    if (subtract) {
      let difference = previous - addend;
      (*total)[slot] = difference - carry;
      carry = u32(previous < addend || difference < carry);
    } else {
      let partial = previous + addend;
      let sum = partial + carry;
      (*total)[slot] = sum;
      carry = u32(partial < previous || sum < partial);
    }
  }
}

fn isBelowVoxelFace(pointWord: u32, originWord: u32, sizeWord: u32, face: u32) -> bool {
  var difference: array<u32, 10>;
  addVoxelFaceTerm(&difference, pointWord, 1u, false);
  addVoxelFaceTerm(&difference, originWord, 1u, true);
  addVoxelFaceTerm(&difference, sizeWord, face, true);
  return (difference[9] & 0x80000000u) != 0u;
}

fn getVoxelAxis(point: f32, origin: f32, voxelSize: f32, dimension: u32) -> u32 {
  let pointWord = bitcast<u32>(point);
  let originWord = bitcast<u32>(origin);
  let pointMagnitude = pointWord & 0x7fffffffu;
  let originMagnitude = originWord & 0x7fffffffu;
  if (pointWord == originWord || (pointMagnitude | originMagnitude) == 0u) { return 0u; }
  let magnitude = max(pointMagnitude, originMagnitude);
  // Opposite signs at this magnitude either place the point below the origin or at least
  // 2^127 away. A valid grid excludes it, so no potentially overflowing subtraction is needed.
  if (((pointWord ^ originWord) & 0x80000000u) != 0u && magnitude >= 0x7f000000u) {
    return dimension;
  }
  let sizeWord = bitcast<u32>(voxelSize);
  let hasSubnormalOperand = (pointMagnitude != 0u && pointMagnitude < 0x00800000u) ||
    (originMagnitude != 0u && originMagnitude < 0x00800000u);
  if (!hasSubnormalOperand) {
    let delta = point - origin;
    if (voxelSize <= 0x1p+102f && abs(delta) >= voxelSize * 0x1p+25f) { return dimension; }
    // Keep scaled division away from underflow. Use exact face comparisons if the offset
    // is very small or the hardware may have flushed the subtraction to zero.
    if (abs(delta) >= voxelSize) {
      let coordinate = getScaledQuotient(delta, voxelSize, 1.0, 0);
      let margin = max(1.0, abs(coordinate)) * 0x1p-18f;
      let nearestFace = round(coordinate);
      if (abs(coordinate - nearestFace) > margin) {
        if (coordinate < 0.0 || coordinate >= f32(dimension)) { return dimension; }
        return u32(floor(coordinate));
      }
      // With an error envelope below half a cell there is only one ambiguous face.
      if (margin < 0.5) {
        if (nearestFace < 0.0 || nearestFace > f32(dimension)) { return dimension; }
        let face = u32(nearestFace);
        if (!isBelowVoxelFace(pointWord, originWord, sizeWord, face)) { return face; }
        return select(face - 1u, dimension, face == 0u);
      }
    }
  }
  // First face strictly above the point, among faces 0 through dimension inclusive.
  var lower = 0u;
  var upper = dimension + 1u;
  for (var step = 0u; step < 25u && lower < upper; step++) {
    let face = lower + (upper - lower) / 2u;
    if (isBelowVoxelFace(pointWord, originWord, sizeWord, face)) { upper = face; }
    else { lower = face + 1u; }
  }
  return select(lower - 1u, dimension, lower == 0u);
}`;

export function getVoxelKeyWGSL(gridSize: readonly [number, number, number]): string {
  const [width, height, depth] = gridSize;
  return /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${VOXEL_FACE_COMPARISON_WGSL}
fn getVoxelKey(point: vec3f) -> u32 {
  if (!(isFiniteValue(point.x) && isFiniteValue(point.y) && isFiniteValue(point.z))) {
    return ${width * height * depth}u;
  }
  let origin = vec3f(readParameters(0u), readParameters(1u), readParameters(2u));
  let voxelSize = readParameters(3u);
  let dimensions = vec3u(${width}u, ${height}u, ${depth}u);
  var cell = vec3u(0u);
  for (var axis = 0u; axis < 3u; axis++) {
    cell[axis] = getVoxelAxis(point[axis], origin[axis], voxelSize, dimensions[axis]);
    if (cell[axis] >= dimensions[axis]) { return ${width * height * depth}u; }
  }
  return (cell.z * ${height}u + cell.y) * ${width}u + cell.x;
}`;
}

export const VOXEL_MEAN_MERGE_WGSL = /* wgsl */ `
fn blendVoxelCoordinate(first: f32, second: f32, firstWeight: f32, secondWeight: f32) -> f32 {
  // A same-sign difference is finite. Opposite signs instead use a sum of two
  // weighted terms, whose addition also cannot overflow.
  var result: f32;
  if (((bitcast<u32>(first) ^ bitcast<u32>(second)) & 0x80000000u) == 0u) {
    // At the top binade, keep interpolation roundoff away from the overflow boundary.
    if (max(abs(first), abs(second)) >= 0x1p+127f) {
      let firstHalf = first * 0.5;
      let secondHalf = second * 0.5;
      let resultHalf = firstHalf + (secondHalf - firstHalf) * secondWeight;
      return 2.0 * clamp(resultHalf, min(firstHalf, secondHalf), max(firstHalf, secondHalf));
    }
    result = first + (second - first) * secondWeight;
  } else {
    result = first * firstWeight + second * secondWeight;
  }
  return clamp(result, min(first, second), max(first, second));
}

fn mergeVoxelMeans(first: vec3f, second: vec3f, firstCount: u32, secondCount: u32) -> vec3f {
  if (firstCount == 0u) { return second; }
  if (secondCount == 0u) { return first; }
  let count = f32(firstCount + secondCount);
  let firstWeight = f32(firstCount) / count;
  let secondWeight = f32(secondCount) / count;
  return vec3f(
    blendVoxelCoordinate(first.x, second.x, firstWeight, secondWeight),
    blendVoxelCoordinate(first.y, second.y, firstWeight, secondWeight),
    blendVoxelCoordinate(first.z, second.z, firstWeight, secondWeight)
  );
}`;

export function getVoxelCentroidPublicationWGSL(pointCount: number, levelCount: number): string {
  return /* wgsl */ `
var begin = readSegmentOffsets(index);
var end = readSegmentOffsets(index + 1u);
let count = end - begin;
writeCounts(index, count);
if (count == 0u) {
  writeCentroids(index, vec3f(0.0));
  writeRepresentatives(index, 0xffffffffu);
  return;
}
writeRepresentatives(index, readSortedRows(begin));
var firstMean = vec3f(0.0);
var secondMean = vec3f(0.0);
var firstCount = 0u;
var secondCount = 0u;
var levelOffset = 0u;
var levelLength = ${pointCount}u;
var span = 1u;
// Peel boundary blocks until [begin, end) is empty. After removing odd boundaries,
// each pair of remaining blocks exists as a full parent on the next level.
for (var level = 0u; level < ${levelCount}u && begin < end; level++) {
  if ((begin & 1u) != 0u) {
    firstMean = mergeVoxelMeans(firstMean, readMeanTree(levelOffset + begin), firstCount, span);
    firstCount += span;
    begin += 1u;
  }
  if ((end & 1u) != 0u) {
    end -= 1u;
    secondMean = mergeVoxelMeans(readMeanTree(levelOffset + end), secondMean, span, secondCount);
    secondCount += span;
  }
  begin /= 2u;
  end /= 2u;
  levelOffset += levelLength;
  levelLength /= 2u;
  span *= 2u;
}
writeCentroids(index, mergeVoxelMeans(firstMean, secondMean, firstCount, secondCount));`;
}
