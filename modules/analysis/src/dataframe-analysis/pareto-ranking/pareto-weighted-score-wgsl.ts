// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {PARETO_FLOAT32_WORDS_WGSL, PARETO_WORKGROUP_SIZE} from './pareto-ranking-kernels';

// A finite float32 is a signed integer multiple of 2^-149, with at most 277 bits.
// The sum of up to 16 products needs at most 559 signed bits in units of 2^-298.
export const PARETO_SCORE_WORD_COUNT = 18;

const SCORE_WORD_COUNT_WGSL = `const SCORE_WORD_COUNT: u32 = ${PARETO_SCORE_WORD_COUNT}u;`;

export const PARETO_EXACT_SCORE_DECLARATIONS = /* wgsl */ `
${PARETO_FLOAT32_WORDS_WGSL}
${SCORE_WORD_COUNT_WGSL}
const LAST_SCORE_WORD: u32 = ${PARETO_SCORE_WORD_COUNT - 1}u;

fn getProductWords(first: u32, second: u32) -> vec2<u32> {
  let firstLow = first & 0xffffu;
  let secondLow = second & 0xffffu;
  let firstHigh = first >> 16u;
  let secondHigh = second >> 16u;
  let lowProduct = firstLow * secondLow;
  let crossProduct = firstHigh * secondLow + firstLow * secondHigh;
  let crossLow = crossProduct << 16u;
  let lowWord = lowProduct + crossLow;
  let carry = select(0u, 1u, lowProduct > 0xffffffffu - crossLow);
  let highWord = firstHigh * secondHigh + (crossProduct >> 16u) + carry;
  return vec2<u32>(lowWord, highWord);
}

fn accumulateParetoProduct(
  accumulator: ptr<function, array<u32, ${PARETO_SCORE_WORD_COUNT}>>,
  objective: u32,
  weight: u32
) {
  let product = getProductWords(getParetoSignificand(objective), getParetoSignificand(weight));
  if (all(product == vec2<u32>(0u))) { return; }
  let objectiveShift = max((objective >> 23u) & 0xffu, 1u) - 1u;
  let weightShift = max((weight >> 23u) & 0xffu, 1u) - 1u;
  let shift = objectiveShift + weightShift;
  let firstWord = shift / 32u;
  let leftShift = shift % 32u;
  let rightShift = (32u - leftShift) % 32u;
  let digits = vec3<u32>(
    product.x << leftShift,
    (product.y << leftShift) | select(0u, product.x >> rightShift, leftShift != 0u),
    select(0u, product.y >> rightShift, leftShift != 0u)
  );
  // Scoring maximizes the negative of the directed (minimization) objective.
  let subtract = (objective & 0x80000000u) == 0u;
  var carry = 0u;
  for (var word = firstWord; word < SCORE_WORD_COUNT; word++) {
    let digitIndex = word - firstWord;
    var digit = 0u;
    if (digitIndex < 3u) { digit = digits[digitIndex]; }
    else if (carry == 0u) { break; }
    let previous = (*accumulator)[word];
    if (subtract) {
      let borrow = previous < digit || (previous == digit && carry != 0u);
      (*accumulator)[word] = previous - digit - carry;
      carry = select(0u, 1u, borrow);
    } else {
      let headroom = 0xffffffffu - digit;
      let overflow = previous > headroom || (previous == headroom && carry != 0u);
      (*accumulator)[word] = previous + digit + carry;
      carry = select(0u, 1u, overflow);
    }
  }
}
`;

export const PARETO_EXACT_SCORE_BODY = /* wgsl */ `
let vector = index / ROW_COUNT;
let row = index % ROW_COUNT;
let scoreStart = scoresOffset + index * SCORE_WORD_COUNT;
scores[scoreStart + LAST_SCORE_WORD] = 0u;
if (validity[validityOffset + row] == 0u) { return; }
let weightStart = parametersOffset + (vector + 1u) * OBJECTIVE_COUNT;
let objectiveStart = orderKeysOffset + row * OBJECTIVE_COUNT;
var accumulator: array<u32, ${PARETO_SCORE_WORD_COUNT}>;
for (var objective = 0u; objective < OBJECTIVE_COUNT; objective++) {
  let weight = parameters[weightStart + objective];
  let magnitude = weight & 0x7fffffffu;
  if (magnitude >= 0x7f800000u || (magnitude != 0u && (weight >> 31u) != 0u)) { return; }
  accumulateParetoProduct(&accumulator, getParetoFloatWord(orderKeys[objectiveStart + objective]), weight);
}
for (var word = 0u; word < LAST_SCORE_WORD; word++) {
  scores[scoreStart + word] = accumulator[word];
}
// Bias the two's complement key for unsigned lexicographic order. Valid keys
// have a nonzero high word because the accumulator has 17 spare sign bits.
scores[scoreStart + LAST_SCORE_WORD] = accumulator[LAST_SCORE_WORD] ^ 0x80000000u;
`;

export const PARETO_SCORE_TOURNAMENT_DECLARATIONS = /* wgsl */ `
${SCORE_WORD_COUNT_WGSL}
const SCORE_LANES: u32 = ${PARETO_WORKGROUP_SIZE}u;
var<workgroup> winners: array<u32, ${PARETO_WORKGROUP_SIZE}>;

fn getScoreStart(vector: u32, row: u32) -> u32 {
  return scoresOffset + (vector * ROW_COUNT + row) * SCORE_WORD_COUNT;
}

fn getScoreWinner(vector: u32, first: u32, second: u32) -> u32 {
  if (first == MISSING) { return second; }
  if (second == MISSING) { return first; }
  let firstStart = getScoreStart(vector, first);
  let secondStart = getScoreStart(vector, second);
  for (var remaining = SCORE_WORD_COUNT; remaining > 0u; remaining--) {
    let word = remaining - 1u;
    let firstDigit = scores[firstStart + word];
    let secondDigit = scores[secondStart + word];
    if (firstDigit != secondDigit) { return select(second, first, firstDigit > secondDigit); }
  }
  return min(first, second);
}
`;

export const PARETO_SCORE_TOURNAMENT_BODY = /* wgsl */ `
workgroupBarrier();
for (var stride = SCORE_LANES / 2u; stride > 0u; stride /= 2u) {
  if (localInvocationIndex < stride) {
    winners[localInvocationIndex] = getScoreWinner(
      vector, winners[localInvocationIndex], winners[localInvocationIndex + stride]
    );
  }
  workgroupBarrier();
}
`;
