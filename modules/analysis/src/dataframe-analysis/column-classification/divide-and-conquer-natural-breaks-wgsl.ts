// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** A tile workgroup evaluates four stripes of 64 candidate splits. */
export const NATURAL_BREAKS_SPLIT_WORKGROUP_SIZE = 64;
export const NATURAL_BREAKS_SPLIT_TILE_SIZE = 4 * NATURAL_BREAKS_SPLIT_WORKGROUP_SIZE;
export const NATURAL_BREAKS_SPLIT_PARTIAL_WORDS = 4;
export const NATURAL_BREAKS_SUMMARY_WORKGROUP_SIZE = 128;
export const NATURAL_BREAKS_NUMBER_WORDS = 3;
export const NATURAL_BREAKS_SUMMARY_WORDS = 4 * NATURAL_BREAKS_NUMBER_WORDS;

/**
 * Fisher-Jenks moments and scores use double-single mantissas and separate binary exponents.
 * Keeping the exponents separate lets a tiny interval next to a very large outlier retain its
 * variance. Only the mantissas go through the published fp64arithmetic module. @internal
 */
export const NATURAL_BREAKS_NUMBER_WGSL = /* wgsl */ `
struct BreakNumber {
  mantissa: vec2f,
  exponent: i32,
}
const BREAK_ZERO = BreakNumber(vec2f(0.0), 0i);

fn isBreakZero(mantissa: vec2f) -> bool {
  return (bitcast<u32>(mantissa.x) & 0x7fffffffu) == 0u;
}

fn scaleBreakMantissa(mantissa: vec2f, shift: i32) -> vec2f {
  if (shift == 0i) { return mantissa; }
  // The published integer-controlled scaling preserves representable subnormal limbs too.
  return fp64_scale_fp64(mantissa, shift);
}

fn normalizeBreakNumber(mantissa: vec2f, exponent: i32) -> BreakNumber {
  if (isBreakZero(mantissa)) { return BREAK_ZERO; }
  let magnitude = bitcast<u32>(mantissa.x) & 0x7fffffffu;
  let biasedExponent = magnitude >> 23u;
  // A subnormal high limb is significand * 2^-149. Use its leading bit since frexp can flush it.
  let shift = select(i32(biasedExponent) - 126i, i32(firstLeadingBit(magnitude)) - 148i,
    biasedExponent == 0u);
  return BreakNumber(scaleBreakMantissa(mantissa, -shift), exponent + shift);
}

fn readBreakValue(value: f32) -> BreakNumber {
  let bits = bitcast<u32>(value);
  let biasedExponent = (bits >> 23u) & 255u;
  let significand = (bits & 0x007fffffu) | select(0u, 0x00800000u, biasedExponent != 0u);
  let signedSignificand = f32(significand) * select(1.0, -1.0, (bits >> 31u) != 0u);
  return normalizeBreakNumber(vec2f(signedSignificand, 0.0), i32(max(biasedExponent, 1u)) - 150i);
}

fn addBreakNumbers(first: BreakNumber, second: BreakNumber) -> BreakNumber {
  if (isBreakZero(first.mantissa)) { return second; }
  if (isBreakZero(second.mantissa)) { return first; }
  // A distant addend can still occupy the low limb of the aligned result.
  let exponent = max(first.exponent, second.exponent);
  let mantissa = sum_fp64(scaleBreakMantissa(first.mantissa, first.exponent - exponent),
    scaleBreakMantissa(second.mantissa, second.exponent - exponent));
  return normalizeBreakNumber(mantissa, exponent);
}

fn unpackBreakNumber(high: u32, low: u32, exponent: u32) -> BreakNumber {
  return BreakNumber(vec2f(bitcast<f32>(high), bitcast<f32>(low)), bitcast<i32>(exponent));
}

// The nonnegative scores are ordered by normalized exponent and then mantissa. This gives
// every tile and final reduction the same ordering without rounding scores to a shared scale.
fn compareBreakCosts(first: BreakNumber, second: BreakNumber) -> i32 {
  let firstZero = isBreakZero(first.mantissa);
  let secondZero = isBreakZero(second.mantissa);
  if (firstZero || secondZero) {
    return i32(secondZero) - i32(firstZero);
  }
  if (first.exponent != second.exponent) {
    return select(-1i, 1i, first.exponent > second.exponent);
  }
  return compare_fp64(first.mantissa, second.mantissa);
}
`;

/** Read the two anchored moments used by a balanced merge. @internal */
export const NATURAL_BREAKS_SUMMARY_READ_WGSL = /* wgsl */ `
fn readBreakReciprocal(count: u32) -> vec2f {
  let base = reciprocalsOffset + 2u * (count - 1u);
  return vec2f(reciprocals[base], reciprocals[base + 1u]);
}

struct BreakSummary {
  mean: BreakNumber,
  cost: BreakNumber,
}

fn readBreakSummary(level: u32, row: u32, orientation: u32) -> BreakSummary {
  let base = summariesOffset + ${NATURAL_BREAKS_SUMMARY_WORDS}u * (level * ROW_COUNT + row) +
    ${2 * NATURAL_BREAKS_NUMBER_WORDS}u * orientation;
  return BreakSummary(unpackBreakNumber(summaries[base], summaries[base + 1u], summaries[base + 2u]),
    unpackBreakNumber(summaries[base + 3u], summaries[base + 4u], summaries[base + 5u]));
}

fn subtractBreakMeans(first: BreakSummary, second: BreakSummary) -> BreakNumber {
  let negated = bitcast<vec2f>(bitcast<vec2u>(first.mean.mantissa) ^ vec2u(0x80000000u));
  return addBreakNumbers(second.mean, BreakNumber(negated, first.mean.exponent));
}

// Chan's merge: moving two means to their joint mean adds delta^2 * left * right / total.
fn mergeBreakCosts(first: BreakSummary, second: BreakSummary, difference: BreakNumber,
    leftCount: u32, rightFraction: vec2f) -> BreakNumber {
  let combined = addBreakNumbers(first.cost, second.cost);
  if (isBreakZero(difference.mantissa)) { return combined; }
  let weight = mul_fp64(vec2f(f32(leftCount), 0.0), rightFraction);
  let squared = mul_fp64(difference.mantissa, difference.mantissa);
  return addBreakNumbers(combined,
    normalizeBreakNumber(mul_fp64(squared, weight), 2i * difference.exponent));
}

fn getRightFraction(leftCount: u32, rightCount: u32) -> vec2f {
  return mul_fp64(vec2f(f32(rightCount), 0.0), readBreakReciprocal(leftCount + rightCount));
}
`;

/** Summary construction uses two independent anchored intervals per row. @internal */
export const NATURAL_BREAKS_SUMMARY_WRITE_WGSL = /* wgsl */ `
fn writeBreakSummary(level: u32, row: u32, orientation: u32, summary: BreakSummary) {
  let base = summariesOffset + ${NATURAL_BREAKS_SUMMARY_WORDS}u * (level * ROW_COUNT + row) +
    ${2 * NATURAL_BREAKS_NUMBER_WORDS}u * orientation;
  summaries[base] = bitcast<u32>(summary.mean.mantissa.x);
  summaries[base + 1u] = bitcast<u32>(summary.mean.mantissa.y);
  summaries[base + 2u] = bitcast<u32>(summary.mean.exponent);
  summaries[base + 3u] = bitcast<u32>(summary.cost.mantissa.x);
  summaries[base + 4u] = bitcast<u32>(summary.cost.mantissa.y);
  summaries[base + 5u] = bitcast<u32>(summary.cost.exponent);
}

fn mergeBreakSummaries(first: BreakSummary, second: BreakSummary, leftCount: u32,
    rightCount: u32) -> BreakSummary {
  let difference = subtractBreakMeans(first, second);
  let rightFraction = getRightFraction(leftCount, rightCount);
  let shift = normalizeBreakNumber(mul_fp64(difference.mantissa, rightFraction), difference.exponent);
  return BreakSummary(addBreakNumbers(first.mean, shift),
    mergeBreakCosts(first, second, difference, leftCount, rightFraction));
}
`;

/** Score rows alternate between the previous and current class layers. @internal */
export const NATURAL_BREAKS_SCORE_WGSL = /* wgsl */ `
fn readBreakScore(layer: u32, endpoint: u32) -> BreakNumber {
  let base = scoresOffset + ${NATURAL_BREAKS_NUMBER_WORDS}u * ((layer & 1u) * (ROW_COUNT + 1u) + endpoint);
  return unpackBreakNumber(scores[base], scores[base + 1u], scores[base + 2u]);
}

fn writeBreakScore(layer: u32, endpoint: u32, score: BreakNumber) {
  let base = scoresOffset + ${NATURAL_BREAKS_NUMBER_WORDS}u * ((layer & 1u) * (ROW_COUNT + 1u) + endpoint);
  scores[base] = bitcast<u32>(score.mantissa.x);
  scores[base + 1u] = bitcast<u32>(score.mantissa.y);
  scores[base + 2u] = bitcast<u32>(score.exponent);
}
`;

/** Constant-time range cost from the dyadic summary table. @internal */
export const NATURAL_BREAKS_RANGE_COST_WGSL = /* wgsl */ `
fn getBreakRangeCost(start: u32, end: u32) -> BreakNumber {
  // The split endpoints are ranks of distinct values. Summaries still count all source rows.
  if (end == start + 1u) { return BREAK_ZERO; }
  let first = distinctRows[distinctRowsOffset + start];
  var last = frame[frameOffset] - 1u;
  if (end < frame[frameOffset + 1u]) { last = distinctRows[distinctRowsOffset + end] - 1u; }
  // The highest differing bit identifies the halves containing the two endpoints. Query one
  // suffix and one prefix: they meet at the half boundary and never double-count a row.
  let level = firstLeadingBit(first ^ last);
  let boundary = ((first >> level) + 1u) << level;
  let left = readBreakSummary(level, first, 1u);
  let right = readBreakSummary(level, last, 0u);
  let leftCount = boundary - first;
  let rightCount = last + 1u - boundary;
  return mergeBreakCosts(left, right, subtractBreakMeans(left, right), leftCount,
    getRightFraction(leftCount, rightCount));
}
`;

/** Candidate ordering and shared addressing for the two stages of each layer. @internal */
export const NATURAL_BREAKS_SPLIT_TILES_WGSL = /* wgsl */ `
const SPLIT_LANES: u32 = ${NATURAL_BREAKS_SPLIT_WORKGROUP_SIZE}u;
const SPLIT_TILE_SIZE: u32 = ${NATURAL_BREAKS_SPLIT_TILE_SIZE}u;
const MISSING_SPLIT: u32 = 0xffffffffu;

fn getBreakEndpointCount(layer: u32) -> u32 {
  let distinctCount = frame[frameOffset + 1u];
  let classes = frame[frameOffset + 2u];
  return select(distinctCount - classes + 1u, 1u, layer == classes);
}

fn getBreakEndpoint(layer: u32, ordinal: u32) -> u32 {
  return select(layer + ordinal, frame[frameOffset + 1u], layer == frame[frameOffset + 2u]);
}

fn getBreakTileCount(candidateCount: u32) -> u32 {
  return (candidateCount + SPLIT_TILE_SIZE - 1u) / SPLIT_TILE_SIZE;
}

fn getBreakPartialOffset(ordinal: u32, tile: u32) -> u32 {
  return splitPartialsOffset + ${NATURAL_BREAKS_SPLIT_PARTIAL_WORDS}u * (ordinal * MAXIMUM_TILE_COUNT + tile);
}

fn isBetterBreak(candidate: BreakNumber, split: u32, best: BreakNumber, bestSplit: u32) -> bool {
  if (split == MISSING_SPLIT) { return false; }
  if (bestSplit == MISSING_SPLIT) { return true; }
  let order = compareBreakCosts(candidate, best);
  return order < 0i || (order == 0i && split < bestSplit);
}
`;
