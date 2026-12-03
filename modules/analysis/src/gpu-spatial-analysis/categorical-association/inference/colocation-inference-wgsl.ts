// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GET_NAN_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {PHILOX_WGSL} from '../../../analysis-core/kernels/philox-random';
import {
  FIXED_POINT_WGSL,
  FIXED_POINT_WORD_COUNT,
  getFixedPointHeadroomBits
} from '../../../analysis-core/kernels/fixed-point-accumulator';
import {
  COLOCATION_SHARE_SCALE_EXPONENT_BITS,
  COLOCATION_WEIGHT_SCALE_WGSL
} from '../colocation-weight-scale-wgsl';
import {getCategoricalPermutationWGSL} from './categorical-permutation-wgsl';

export function getColocationGlobalScoreStride(categoryCount: number): number {
  return categoryCount + FIXED_POINT_WORD_COUNT * categoryCount ** 2;
}

export function getColocationDrawWGSL(
  rowCount: number,
  categoryCount: number,
  permutationCount: number,
  scope: 'global' | 'local'
) {
  return {
    declarations: /* wgsl */ `
${getCategoricalPermutationWGSL(rowCount, categoryCount)}
${COLOCATION_WEIGHT_SCALE_WGSL}
const DRAWS: u32 = ${permutationCount + 1}u;
${
  scope === 'global'
    ? `
const GLOBAL_STRIDE: u32 = ${getColocationGlobalScoreStride(categoryCount)}u;
const SHARE_WORDS: u32 = ${FIXED_POINT_WORD_COUNT}u;
${FIXED_POINT_WGSL}`
    : ''
}

struct Shares {
  values: array<f32, ${categoryCount}>,
  valid: bool,
}
fn getShares(
  row: u32,
  labels: ptr<function, array<u32, ${rowCount}>>
) -> Shares {
  var result: Shares;
  if ((*labels)[row] >= CATEGORIES) { return result; }
  let first = offsets[offsetsOffset + row];
  let last = offsets[offsetsOffset + row + 1u];
  var maximumWeightBits = 0u;
  for (var slot = first; slot < last; slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    let bits = bitcast<u32>(weights[weightsOffset + slot]);
    if (neighbor != row && (*labels)[neighbor] < CATEGORIES && bits > 0u && bits < 0x7f800000u) {
      maximumWeightBits = max(maximumWeightBits, bits);
    }
  }
  if (maximumWeightBits == 0u) { return result; }
  let scaleDown = maximumWeightBits >= 0x5f800000u;
  let scaleUp = maximumWeightBits < 0x1f800000u;
  var total = 0.0;
  for (var slot = first; slot < last; slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    let label = (*labels)[neighbor];
    let weight = weights[weightsOffset + slot];
    let bits = bitcast<u32>(weight);
    if (neighbor == row || label >= CATEGORIES || bits == 0u || bits >= 0x7f800000u) { continue; }
    var scaled = weight;
    if (scaleDown) { scaled = getScaledColocationWeight(weight); }
    if (scaleUp) { scaled = getRaisedColocationWeight(weight); }
    result.values[label] += scaled;
    total += scaled;
  }
  for (var other = 0u; other < CATEGORIES; other++) { result.values[other] /= total; }
  result.valid = true;
  return result;
}`,
    body: /* wgsl */ `
  if (inputState[inputStateOffset] != 0u) { return; }
  ${
    scope === 'global'
      ? `
  let replicate = index;
  let cell = 0x80000000u;
  let focal = MISSING;
  `
      : `
  let replicate = index % DRAWS;
  let focal = index / DRAWS;
  let cell = 0x80000100u + focal;
  `
  }
  var sequence: array<u32, ${rowCount}>;
  var labels: array<u32, ${rowCount}>;
  var eligible = 0u;
  for (var row = 0u; row < ROWS; row++) {
    let label = categories[categoriesOffset + row];
    labels[row] = MISSING;
    if (label < CATEGORIES) {
      labels[row] = label;
      if (row != focal) {
        sequence[eligible] = label;
        eligible++;
      }
    }
  }
  if (replicate != 0u) {
    shuffleCategories(&sequence, eligible, cell, replicate);
    var position = 0u;
    for (var row = 0u; row < ROWS; row++) {
      if (row != focal && labels[row] != MISSING) {
        labels[row] = sequence[position];
        position++;
      }
    }
  }

  ${
    scope === 'global'
      ? `
  var focalCounts: array<u32, ${categoryCount}>;
  var shareSums: array<vec3<u32>, ${categoryCount ** 2}>;
  // Use the same unit as GPUColocationQuotient for row shares bounded by one.
  let unitExponent = getFixedPointUnitExponent(
    ${COLOCATION_SHARE_SCALE_EXPONENT_BITS}u, ${getFixedPointHeadroomBits(rowCount)}u);
  for (var row = 0u; row < ROWS; row++) {
    var shares = getShares(row, &labels);
    if (!shares.valid) { continue; }
    let own = labels[row];
    focalCounts[own]++;
    for (var other = 0u; other < CATEGORIES; other++) {
      let pair = own * CATEGORIES + other;
      let share = quantizeFixedPoint(shares.values[other], unitExponent);
      shareSums[pair] = addFixedPoint(shareSums[pair], share);
    }
  }
  let base = scoresOffset + replicate * GLOBAL_STRIDE;
  for (var category = 0u; category < CATEGORIES; category++) {
    scores[base + category] = focalCounts[category];
  }
  for (var pair = 0u; pair < CATEGORIES * CATEGORIES; pair++) {
    let start = base + CATEGORIES + SHARE_WORDS * pair;
    let sum = shareSums[pair];
    scores[start] = sum.x;
    scores[start + 1u] = sum.y;
    scores[start + 2u] = sum.z;
  }
  `
      : `
  var shares = getShares(focal, &labels);
  let base = scoresOffset + index * CATEGORIES;
  for (var other = 0u; other < CATEGORIES; other++) {
    scores[base + other] = select(MISSING, bitcast<u32>(shares.values[other]), shares.valid);
  }
  `
  }`
  };
}

export function getColocationTailWGSL(
  rowCount: number,
  categoryCount: number,
  permutationCount: number,
  scope: 'global' | 'local'
) {
  return {
    declarations: /* wgsl */ `
const ROWS: u32 = ${rowCount}u;
const CATEGORIES: u32 = ${categoryCount}u;
const DRAWS: u32 = ${permutationCount + 1}u;
${GET_NAN_WGSL}
${
  scope === 'global'
    ? `
const GLOBAL_STRIDE: u32 = ${getColocationGlobalScoreStride(categoryCount)}u;
const SHARE_WORDS: u32 = ${FIXED_POINT_WORD_COUNT}u;
${PHILOX_WGSL}
fn readShareSum(base: u32, pair: u32) -> vec3<u32> {
  let start = base + CATEGORIES + SHARE_WORDS * pair;
  return vec3<u32>(scores[start], scores[start + 1u], scores[start + 2u]);
}
// Products are unsigned: a share sum is nonnegative and a linked focal count is at most 64.
// Keep the fourth word, since a product need not fit the accumulator's three words.
fn multiplyShareByCount(sum: vec3<u32>, count: u32) -> vec4<u32> {
  let lowProduct = philoxMulHiLo(sum.x, count);
  let middleProduct = philoxMulHiLo(sum.y, count);
  let highProduct = philoxMulHiLo(sum.z, count);
  let middleWord = middleProduct.y + lowProduct.x;
  let middleCarry = select(0u, 1u, middleWord < middleProduct.y);
  let highWord = highProduct.y + middleProduct.x + middleCarry;
  let highCarry = select(0u, 1u, highWord < highProduct.y);
  return vec4<u32>(lowProduct.y, middleWord, highWord, highProduct.x + highCarry);
}
fn isShareProductLess(left: vec4<u32>, right: vec4<u32>) -> bool {
  if (left.w != right.w) { return left.w < right.w; }
  if (left.z != right.z) { return left.z < right.z; }
  if (left.y != right.y) { return left.y < right.y; }
  return left.x < right.x;
}`
    : ''
}`,
    body: /* wgsl */ `
  ${
    scope === 'global'
      ? `
  let outputStart = resultOffset + 2u * index;
  result[outputStart] = bitcast<u32>(getNaN());
  result[outputStart + 1u] = 0u;
  let own = index / CATEGORIES;
  let other = index % CATEGORIES;
  `
      : `
  result[resultOffset + index] = getNaN();
  let row = index / CATEGORIES;
  let own = categories[categoriesOffset + row];
  let other = index % CATEGORIES;
  `
  }
  if (inputState[inputStateOffset] != 0u || own >= CATEGORIES) { return; }

  var markCount = 0u;
  for (var rowIndex = 0u; rowIndex < ROWS; rowIndex++) {
    markCount += select(0u, 1u, categories[categoriesOffset + rowIndex] == other);
  }
  // The positive chance denominator is constant across these fixed-histogram permutations.
  if (markCount <= select(0u, 1u, own == other)) { return; }
  var greater = 0u;
  var lesser = 0u;
  var validCount = 0u;
  ${
    scope === 'global'
      ? `
  let observedCount = scores[scoresOffset + own];
  if (observedCount == 0u) { return; }
  let observed = readShareSum(scoresOffset, index);
  for (var replicate = 1u; replicate < DRAWS; replicate++) {
    let base = scoresOffset + replicate * GLOBAL_STRIDE;
    let count = scores[base + own];
    if (count == 0u) { continue; }
    let draw = readShareSum(base, index);
    // Compare the integer rational means by full-width cross products.
    let left = multiplyShareByCount(draw, observedCount);
    let right = multiplyShareByCount(observed, count);
    greater += select(0u, 1u, !isShareProductLess(left, right));
    lesser += select(0u, 1u, !isShareProductLess(right, left));
    validCount++;
  }
  `
      : `
  let base = scoresOffset + row * DRAWS * CATEGORIES + other;
  let observed = scores[base];
  if (observed == 0xffffffffu) { return; }
  for (var replicate = 1u; replicate < DRAWS; replicate++) {
    let draw = scores[base + replicate * CATEGORIES];
    greater += select(0u, 1u, draw >= observed);
    lesser += select(0u, 1u, draw <= observed);
    validCount++;
  }
  `
  }
  if (validCount == 0u) { return; }
  let probability = min(1.0, 2.0 * f32(1u + min(greater, lesser)) / f32(1u + validCount));
  ${
    scope === 'global'
      ? `
  result[outputStart] = bitcast<u32>(probability);
  result[outputStart + 1u] = validCount;
  `
      : 'result[resultOffset + index] = probability;'
  }`
  };
}
