// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {
  FIXED_POINT_WGSL,
  getFixedPointAtomicAddWGSL
} from '../../analysis-core/kernels/fixed-point-accumulator';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  HAZE_BAND_COUNT,
  HAZE_DARK_RANK_COUNT,
  HAZE_RADIX_DIGIT_COUNT,
  HAZE_SKY_KEY_BYTE_COUNT
} from './image-haze-fit-parameters';

export const HAZE_GROUP_COUNT = HAZE_BAND_COUNT + 4;
export const HAZE_STATISTIC_WORD_COUNT = 7;
export const HAZE_BAND_WORD_COUNT = 7;
export const HAZE_SKY_KEY_WORD_COUNT = Math.ceil(HAZE_SKY_KEY_BYTE_COUNT / 4);

export const HAZE_GROUPS_WGSL = /* wgsl */ `
const BAND_COUNT: u32 = ${HAZE_BAND_COUNT}u;
const BAND_WORDS: u32 = ${HAZE_BAND_WORD_COUNT}u;
// The table stores three channel distances, their shared weight, then three channel means.
const BAND_WEIGHT: u32 = 3u;
const BAND_INTENSITY: u32 = 4u;
const SKY_GROUP: u32 = ${HAZE_BAND_COUNT}u;
const PREFERRED_SKY_GROUP: u32 = ${HAZE_BAND_COUNT + 1}u;
const INVALID_GROUP: u32 = ${HAZE_BAND_COUNT + 2}u;
const EXCLUDED_GROUP: u32 = ${HAZE_BAND_COUNT + 3}u;
const DARK_RANK_COUNT: u32 = ${HAZE_DARK_RANK_COUNT}u;
const DIGIT_COUNT: u32 = ${HAZE_RADIX_DIGIT_COUNT}u;
const SKY_KEY_WORDS: u32 = ${HAZE_SKY_KEY_WORD_COUNT}u;
const INACTIVE_RANK: u32 = 0xffffffffu;
// Integer percentile arithmetic without multiplying the whole population.
fn rankFloor(population: u32, numerator: u32, denominator: u32) -> u32 {
  return (population / denominator) * numerator + ((population % denominator) * numerator) / denominator;
}
`;

export function getHazeLoadBandBody(
  channel: number,
  scale: number,
  offset: number,
  noDataValue: number | undefined,
  hasValidity: boolean,
  hasCameraRange: boolean
): string {
  return /* wgsl */ `
  let raw = inputValues[inputValuesOffset + index];
  var value = -1.0;
  if (true
      ${hasCameraRange ? '&& cameraRangeComplete[cameraRangeCompleteOffset] == 1u' : ''}
      ${hasValidity ? '&& inputValidity[inputValidityOffset + index] != 0u' : ''}) {
    ${
      hasCameraRange
        ? `if (bitcast<u32>(raw) == 0x7f800000u && skyMask[skyMaskOffset + index] != 0u) {
      value = 0.0;
    } else `
        : ''
    }if (isFiniteValue(raw)
        ${noDataValue === undefined ? '' : `&& raw != ${getWGSLFloatLiteral(noDataValue)}`}) {
      let calibrated = ${scale === 1 && offset === 0 ? 'raw' : `raw * ${getWGSLFloatLiteral(scale)} + ${getWGSLFloatLiteral(offset)}`};
      if (isFiniteValue(calibrated) && calibrated >= 0.0 ${channel < 3 ? '&& calibrated <= 1.0' : ''}) {
        // Canonical positive zero maintains the unsigned float-bit ordering used for ranks.
        value = select(calibrated, 0.0, bitcast<u32>(calibrated) == 0x80000000u);
      }
    }
  }
  samples[samplesOffset + 4u * index + ${channel}u] = value;
`;
}

export const HAZE_DEPTH_EDGE_DECLARATIONS = /* wgsl */ `
override IMAGE_WIDTH: u32;
override IMAGE_HEIGHT: u32;
fn rangeAt(row: u32) -> f32 { return samples[samplesOffset + 4u * row + 3u]; }
fn separates(firstLogRange: f32, secondRange: f32, threshold: f32) -> bool {
  if (secondRange <= 0.0) { return true; }
  return abs(log(secondRange) - firstLogRange) > threshold;
}
`;

export const HAZE_DEPTH_EDGE_BODY = /* wgsl */ `
  let threshold = parameter(MAXIMUM_LOG_RANGE_JUMP);
  var edge = false;
  if (threshold > 0.0 && isFiniteValue(threshold)) {
    let distance = rangeAt(index);
    if (distance <= 0.0) {
      edge = true;
    } else {
      let row = index / IMAGE_WIDTH;
      let column = index % IMAGE_WIDTH;
      let logDistance = log(distance);
      if (column > 0u) { edge = separates(logDistance, rangeAt(index - 1u), threshold); }
      if (column + 1u < IMAGE_WIDTH) {
        edge = edge || separates(logDistance, rangeAt(index + 1u), threshold);
      }
      if (row > 0u) { edge = edge || separates(logDistance, rangeAt(index - IMAGE_WIDTH), threshold); }
      if (row + 1u < IMAGE_HEIGHT) {
        edge = edge || separates(logDistance, rangeAt(index + IMAGE_WIDTH), threshold);
      }
    }
  }
  edges[edgesOffset + index] = select(0u, 1u, edge);
`;

export function getHazeClassifyBody(hasMask: boolean, hasSkyMask: boolean): string {
  return /* wgsl */ `
  let sampleBase = samplesOffset + 4u * index;
  let distance = samples[sampleBase + 3u];
  let minimumRange = parameter(MINIMUM_RANGE);
  let maximumRange = parameter(MAXIMUM_RANGE);
  var group = EXCLUDED_GROUP;
  if (min(min(samples[sampleBase], samples[sampleBase + 1u]), min(samples[sampleBase + 2u], distance)) < 0.0) {
    group = INVALID_GROUP;
  } else if (${hasMask ? 'mask[maskOffset + index] != 0u' : 'true'}) {
    if (distance == 0.0) {
      group = ${hasSkyMask ? 'select(SKY_GROUP, PREFERRED_SKY_GROUP, skyMask[skyMaskOffset + index] != 0u)' : 'SKY_GROUP'};
    } else if (edges[edgesOffset + index] == 0u &&
               minimumRange > 0.0 && isFiniteValue(maximumRange) &&
               distance >= minimumRange && distance < maximumRange) {
      var lower = 0u;
      var upper = BAND_COUNT;
      while (lower + 1u < upper) {
        let middle = (lower + upper) / 2u;
        if (distance >= parameter(BAND_CUTOFF_OFFSET + middle - 1u)) { lower = middle; }
        else { upper = middle; }
      }
      group = lower;
    }
  }
  groups[groupsOffset + index] = group;
`;
}

export const HAZE_SKY_SAMPLE_WGSL = /* wgsl */ `
${UINT64_WGSL}
// The exact integer in units of 2^-149, stored least significant word first.
alias SkyKey = array<u32, SKY_KEY_WORDS>;
fn addWeightedSkyKey(key: SkyKey, value: f32, weight: u32) -> SkyKey {
  let bits = bitcast<u32>(value);
  let exponent = bits >> 23u;
  let significand = (bits & 0x7fffffu) | select(0x800000u, 0u, exponent == 0u);
  let weighted = multiplyUint32Wide(significand, weight);
  let shift = max(exponent, 1u) - 1u;
  let first = shift / 32u;
  let bit = shift % 32u;
  let shifted = shiftLeftUint64(weighted, bit);
  var addends: SkyKey;
  addends[first] = shifted.y;
  addends[first + 1u] = shifted.x;
  addends[first + 2u] = shiftRightUint64(weighted, 64u - bit).y;
  var sum = key;
  var carry = 0u;
  for (var word = first; word < SKY_KEY_WORDS; word++) {
    let partial = sum[word] + addends[word];
    let result = partial + carry;
    carry = select(0u, 1u, partial < sum[word] || result < partial);
    sum[word] = result;
  }
  return sum;
}
fn luminanceKey(sampleBase: u32) -> SkyKey {
  var key: SkyKey;
  key = addWeightedSkyKey(key, samples[sampleBase], 2126u);
  key = addWeightedSkyKey(key, samples[sampleBase + 1u], 7152u);
  return addWeightedSkyKey(key, samples[sampleBase + 2u], 722u);
}
fn belongsToSky(group: u32, selectedSky: u32) -> bool {
  let preferredSky = group == PREFERRED_SKY_GROUP;
  return (selectedSky == PREFERRED_SKY_GROUP && preferredSky) ||
    (selectedSky == SKY_GROUP && (group == SKY_GROUP || preferredSky));
}
`;

export const HAZE_SKY_RANK_BODY = /* wgsl */ `
  var selectedSky = EXCLUDED_GROUP;
  var population = 0u;
  if (validHazeParameters()) {
    let preferred = counts[countsOffset + PREFERRED_SKY_GROUP];
    let total = preferred + counts[countsOffset + SKY_GROUP];
    let minimum = u32(parameter(MINIMUM_SKY_COUNT));
    if (preferred >= minimum) {
      selectedSky = PREFERRED_SKY_GROUP;
      population = preferred;
    } else if (total >= minimum) {
      selectedSky = SKY_GROUP;
      population = total;
    }
  }
  skyChoice[skyChoiceOffset] = selectedSky;
  for (var word = 0u; word < SKY_KEY_WORDS; word++) { ranks[ranksOffset + word] = 0u; }
  ranks[ranksOffset + SKY_KEY_WORDS] = select(rankFloor(population, 2u, 5u), INACTIVE_RANK, population == 0u);
`;

export const HAZE_SKY_CUTOFF_WGSL = /* wgsl */ `
fn passesSkyCutoff(sampleBase: u32) -> bool {
  var key = luminanceKey(sampleBase);
  for (var remaining = SKY_KEY_WORDS; remaining > 0u; remaining--) {
    let word = remaining - 1u;
    let cutoff = skyRanks[skyRanksOffset + word];
    if (key[word] != cutoff) { return key[word] > cutoff; }
  }
  return true;
}
`;

export const HAZE_BRIGHT_SKY_COUNT_BODY = /* wgsl */ `
  let group = groups[groupsOffset + index];
  if (belongsToSky(group, skyChoice[skyChoiceOffset]) &&
      passesSkyCutoff(samplesOffset + 4u * index)) {
    atomicAdd(&brightCount[brightCountOffset], 1u);
  }
`;

export const HAZE_RGB_RANKS_BODY = /* wgsl */ `
  var wanted = INACTIVE_RANK;
  if (index < DARK_RANK_COUNT) {
    let population = counts[countsOffset + index / 6u];
    if (population > 0u) {
      let last = population - 1u;
      // Ceil the lower percentile rank and floor the upper rank. The inclusive value
      // interval admits all ties at the selected boundaries without rounding interpolation.
      let lower = rankFloor(last, 1u, 100u) + select(0u, 1u, last % 100u != 0u);
      let upper = rankFloor(last, 9u, 100u);
      wanted = select(lower, upper, index % 2u == 1u);
    }
  } else {
    let population = brightCount[brightCountOffset];
    wanted = select(population / 2u, INACTIVE_RANK, population == 0u);
  }
  ranks[ranksOffset + 2u * index] = 0u;
  ranks[ranksOffset + 2u * index + 1u] = wanted;
`;

export const HAZE_RADIX_DIGIT_WGSL = /* wgsl */ `
override DIGIT_SHIFT: u32;
fn digitPrefixMask() -> u32 {
  return ~((255u << DIGIT_SHIFT) | ((1u << DIGIT_SHIFT) - 1u));
}
`;

export const HAZE_RGB_RADIX_WGSL = /* wgsl */ `
fn accumulateDigit(selection: u32, value: u32) {
  let state = ranksOffset + 2u * selection;
  let prefix = ranks[state];
  let enabled = ranks[state + 1u] != INACTIVE_RANK;
  if (enabled && ((value & digitPrefixMask()) == prefix)) {
    let digit = (value >> DIGIT_SHIFT) & 255u;
    atomicAdd(&histogram[histogramOffset + selection * DIGIT_COUNT + digit], 1u);
  }
}
`;

export const HAZE_LUMINANCE_RADIX_BODY = /* wgsl */ `
  if (!belongsToSky(groups[groupsOffset + index], skyChoice[skyChoiceOffset]) ||
      ranks[ranksOffset + SKY_KEY_WORDS] == INACTIVE_RANK) { return; }
  var key = luminanceKey(samplesOffset + 4u * index);
  for (var word = SKY_WORD + 1u; word < SKY_KEY_WORDS; word++) {
    if (key[word] != ranks[ranksOffset + word]) { return; }
  }
  let word = key[SKY_WORD];
  if ((word & digitPrefixMask()) == ranks[ranksOffset + SKY_WORD]) {
    atomicAdd(&histogram[histogramOffset + ((word >> DIGIT_SHIFT) & 255u)], 1u);
  }
`;

export const HAZE_RGB_RADIX_BODY = /* wgsl */ `
  let group = groups[groupsOffset + index];
  let sampleBase = samplesOffset + 4u * index;
  if (group < BAND_COUNT) {
    for (var channel = 0u; channel < 3u; channel++) {
      let value = bitcast<u32>(samples[sampleBase + channel]);
      let selection = group * 6u + 2u * channel;
      accumulateDigit(selection, value);
      // Both ranks of a band/channel share the first digit histogram.
      if (DIGIT_SHIFT != 24u) { accumulateDigit(selection + 1u, value); }
    }
  } else if (belongsToSky(group, skyChoice[skyChoiceOffset]) &&
             passesSkyCutoff(sampleBase)) {
    for (var channel = 0u; channel < 3u; channel++) {
      accumulateDigit(DARK_RANK_COUNT + channel, bitcast<u32>(samples[sampleBase + channel]));
    }
  }
`;

export function getHazePickDigitBody(luminance: boolean): string {
  return /* wgsl */ `
  let state = ranksOffset + ${luminance ? '0u' : 'index * 2u'};
  let rankIndex = state + ${luminance ? 'SKY_KEY_WORDS' : '1u'};
  let wordIndex = state${luminance ? ' + SKY_WORD' : ''};
  var remaining = ranks[rankIndex];
  if (remaining == INACTIVE_RANK) { return; }
  let selection = ${luminance ? 'index' : 'select(index, index - index % 2u, DIGIT_SHIFT == 24u && index < DARK_RANK_COUNT)'};
  let first = histogramOffset + selection * DIGIT_COUNT;
  for (var digit = 0u; digit < DIGIT_COUNT; digit++) {
    let population = histogram[first + digit];
    if (remaining < population) {
      ranks[wordIndex] |= digit << DIGIT_SHIFT;
      ranks[rankIndex] = remaining;
      break;
    }
    remaining -= population;
  }
`;
}

function getHazeBandSumDeclarations(unitExponent: number, headroomBits: number): string {
  return /* wgsl */ `
${FIXED_POINT_WGSL}
const LOG_DISTANCE_UNIT_EXPONENT: i32 = ${unitExponent}i;
fn intensityUnitExponent(upperBits: u32) -> i32 {
  return getFixedPointUnitExponent(upperBits >> 23u, ${headroomBits}u);
}
`;
}

export function getHazeAccumulateBandDeclarations(
  unitExponent: number,
  headroomBits: number
): string {
  return /* wgsl */ `
${getHazeBandSumDeclarations(unitExponent, headroomBits)}
${getFixedPointAtomicAddWGSL('statistics')}
`;
}

export const HAZE_ACCUMULATE_BAND_BODY = /* wgsl */ `
  let group = groups[groupsOffset + index];
  if (group >= BAND_COUNT) { return; }
  let sampleBase = samplesOffset + 4u * index;
  let logDistance = log(samples[sampleBase + 3u]);
  for (var channel = 0u; channel < 3u; channel++) {
    let first = ranksOffset + (group * 6u + 2u * channel) * 2u;
    let intensity = samples[sampleBase + channel];
    let intensityKey = bitcast<u32>(intensity);
    if (intensityKey >= ranks[first] && intensityKey <= ranks[first + 2u]) {
      // The first 3 words per group store counts. Each 6-word block after the count array
      // stores two sums. Pass cells, not word indices, to the shared three-word accumulator.
      let cell = group * 3u + channel;
      atomicAdd(&statistics[statisticsOffset + cell], 1u);
      let unit = intensityUnitExponent(ranks[first + 2u]);
      addFixedPointToStatistics(BAND_COUNT + 2u * cell, quantizeFixedPoint(intensity, unit));
      addFixedPointToStatistics(BAND_COUNT + 2u * cell + 1u, quantizeFixedPoint(logDistance, LOG_DISTANCE_UNIT_EXPONENT));
    }
  }
`;

export function getHazeSummarizeDeclarations(unitExponent: number, headroomBits: number): string {
  return /* wgsl */ `
${getHazeBandSumDeclarations(unitExponent, headroomBits)}
fn readSum(cell: u32, unitExponent: i32) -> f32 {
  let base = statisticsOffset + 3u * cell;
  let value = vec3<u32>(statistics[base], statistics[base + 1u], statistics[base + 2u]);
  return getFixedPointFloat(value, unitExponent);
}
`;
}

export const HAZE_SUMMARIZE_BODY = /* wgsl */ `
  let destination = bandsOffset + index * BAND_WORDS;
  if (!validHazeParameters()) {
    bands[destination + BAND_WEIGHT] = 0.0;
    return;
  }
  let population = counts[countsOffset + index];
  var total = 0u;
  for (var band = 0u; band < BAND_COUNT; band++) {
    total += counts[countsOffset + band];
  }
  // round(0.002 * total), expressed as integer division without overflow.
  let minimumBandCount = max(u32(parameter(MINIMUM_BAND_COUNT)), (total + 250u) / 500u);
  var usable = population >= minimumBandCount;
  for (var channel = 0u; channel < 3u; channel++) {
    let cell = index * 3u + channel;
    let selected = statistics[statisticsOffset + cell];
    usable = usable && selected >= u32(parameter(MINIMUM_TAIL_COUNT));
    let divisor = f32(max(1u, selected));
    let first = ranksOffset + 4u * cell;
    let lowerBits = ranks[first];
    let upperBits = ranks[first + 2u];
    let lower = bitcast<f32>(lowerBits);
    let upper = bitcast<f32>(upperBits);
    var mean = upper;
    if (lowerBits != upperBits) {
      // Decode in units of the upper rank's power of two before dividing, so a dim
      // sum need not round in the subnormal range before forming its mean.
      let exponent = i32(max(upperBits >> 23u, 1u)) - 127i;
      let unit = intensityUnitExponent(upperBits);
      let normalized = readSum(BAND_COUNT + 2u * cell, unit - exponent);
      mean = clamp(ldexp(normalized / divisor, exponent), lower, upper);
    }
    bands[destination + BAND_INTENSITY + channel] = mean;
    let distance = exp(readSum(BAND_COUNT + 2u * cell + 1u, LOG_DISTANCE_UNIT_EXPONENT) / divisor);
    bands[destination + channel] = distance;
    usable = usable && isFiniteValue(distance);
  }
  bands[destination + BAND_WEIGHT] = select(0.0, sqrt(f32(population)), usable);
`;
