// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Bounds each serial neighbourhood and weighted-mean block; also divides a 256-row sort run. */
export const FLOW_SMOOTHING_BLOCK_WIDTH = 256;
/** Bounds the cubic weighted evaluation and keeps each dense binding at or below 16 MiB. */
export const FLOW_SMOOTHING_TILED_MAXIMUM_ZONES = 2048;
export const FLOW_SMOOTHING_MAXIMUM_BLOCK_COUNT = Math.ceil(
  FLOW_SMOOTHING_TILED_MAXIMUM_ZONES / FLOW_SMOOTHING_BLOCK_WIDTH
);
/** 320 signed bits hold up to 2,049 finite float32 terms in units of 2^-149. */
const WEIGHT_WORD_COUNT = 10;
/** Ten little-endian limbs followed by the nonfinite input flags. */
export const FLOW_SMOOTHING_SUMMARY_WORD_COUNT = WEIGHT_WORD_COUNT + 1;
/** Exact numerator limbs, nonfinite product flags and the float32 denominator word. */
export const FLOW_SMOOTHING_MEAN_STATE_WORD_COUNT = WEIGHT_WORD_COUNT + 2;

const EXACT_FLOW_SUM_WGSL = /* wgsl */ `
const WORD_COUNT: u32 = ${WEIGHT_WORD_COUNT}u;
alias ExactSum = array<u32, ${WEIGHT_WORD_COUNT}>;

fn addTermLimb(total: ptr<function, ExactSum>, firstWord: u32, value: u32, subtract: bool) {
  var addend = value;
  for (var word = firstWord; word < WORD_COUNT && addend != 0u; word++) {
    let previous = (*total)[word];
    let result = select(previous + addend, previous - addend, subtract);
    (*total)[word] = result;
    addend = u32(select(result < previous, previous < addend, subtract));
  }
}

fn addFiniteTerm(total: ptr<function, ExactSum>, bits: u32) {
  let magnitude = bits & 0x7fffffffu;
  let exponent = magnitude >> 23u;
  let significand = (magnitude & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
  let shift = max(exponent, 1u) - 1u;
  let word = shift / 32u;
  let offset = shift % 32u;
  let subtract = bits >> 31u != 0u;
  addTermLimb(total, word, significand << offset, subtract);
  if (offset != 0u) {
    addTermLimb(total, word + 1u, significand >> (32u - offset), subtract);
  }
}

fn addFlowSmoothingTerm(total: ptr<function, ExactSum>, bits: u32) -> u32 {
  let magnitude = bits & 0x7fffffffu;
  if (magnitude == 0u) { return 0u; }
  if (magnitude > 0x7f800000u) { return 4u; }
  if (magnitude == 0x7f800000u) { return 1u << (bits >> 31u); }
  addFiniteTerm(total, bits);
  return 0u;
}
`;

export const FLOW_SMOOTHING_RADIUS_BLOCK_WGSL = /* wgsl */ `
override ZONE_COUNT: u32;
override BLOCK_COUNT: u32;
const BLOCK_WIDTH: u32 = ${FLOW_SMOOTHING_BLOCK_WIDTH}u;
const MAXIMUM_DISTANCE_KEY: u32 = 0x7f800000u;
const NO_RADIUS: u32 = 0xffffffffu;
const SUMMARY_WORD_COUNT: u32 = ${FLOW_SMOOTHING_SUMMARY_WORD_COUNT}u;
${EXACT_FLOW_SUM_WGSL}

fn meetsNeighborhoodSize(total: ptr<function, ExactSum>, flags: u32, sizeBits: u32) -> bool {
  let sizeMagnitude = sizeBits & 0x7fffffffu;
  if (sizeMagnitude > 0x7f800000u || flags >= 3u) { return false; }
  if (flags == 1u) { return true; }
  if (sizeMagnitude == 0x7f800000u) { return sizeBits >> 31u != 0u; }
  return flags == 0u && ((*total)[WORD_COUNT - 1u] >> 31u) == 0u;
}

fn readLocationWeight(rank: u32) -> u32 {
  let zone = sortedDestinations[sortedDestinationsOffset + rank];
  return locationWeights[locationWeightsOffset + zone];
}
`;

export const FLOW_SMOOTHING_RADIUS_SUMMARY_WGSL = /* wgsl */ `
  let rowStart = (index / BLOCK_COUNT) * ZONE_COUNT;
  let firstRank = rowStart + (index % BLOCK_COUNT) * BLOCK_WIDTH;
  let end = min(firstRank + BLOCK_WIDTH, rowStart + ZONE_COUNT);
  var total: ExactSum;
  var flags = 0u;
  for (var step = 0u; step < BLOCK_WIDTH; step++) {
    let rank = firstRank + step;
    if (rank >= end || sortedDistances[sortedDistancesOffset + rank] > MAXIMUM_DISTANCE_KEY) {
      break;
    }
    flags |= addFlowSmoothingTerm(&total, readLocationWeight(rank));
  }
  let summaryStart = summariesOffset + index * SUMMARY_WORD_COUNT;
  for (var word = 0u; word < WORD_COUNT; word++) {
    summaries[summaryStart + word] = total[word];
  }
  summaries[summaryStart + WORD_COUNT] = flags;
`;

export const FLOW_SMOOTHING_RADIUS_CANDIDATES_WGSL = /* wgsl */ `
  let blockIndex = index % BLOCK_COUNT;
  let firstBlock = index - blockIndex;
  let rowStart = (index / BLOCK_COUNT) * ZONE_COUNT;
  let rowEnd = rowStart + ZONE_COUNT;
  let firstRank = rowStart + blockIndex * BLOCK_WIDTH;
  let end = min(firstRank + BLOCK_WIDTH, rowEnd);
  let sizeBits = parameters[parametersOffset];
  var total: ExactSum;
  var flags = 0u;
  if ((sizeBits & 0x7fffffffu) < 0x7f800000u) {
    addFiniteTerm(&total, sizeBits ^ 0x80000000u);
  }
  // Add the exact totals of earlier blocks, including a partial tie crossing this block's start.
  for (var earlier = 0u; earlier < ${FLOW_SMOOTHING_MAXIMUM_BLOCK_COUNT}u; earlier++) {
    if (earlier >= blockIndex) { break; }
    let summaryStart = summariesOffset + (firstBlock + earlier) * SUMMARY_WORD_COUNT;
    flags |= summaries[summaryStart + WORD_COUNT];
    var carry = 0u;
    for (var word = 0u; word < WORD_COUNT; word++) {
      let previous = total[word];
      let combined = previous + summaries[summaryStart + word];
      let result = combined + carry;
      total[word] = result;
      carry = u32(combined < previous || result < combined);
    }
  }
  var best = NO_RADIUS;
  var farthest = 0u;
  for (var step = 0u; step < BLOCK_WIDTH; step++) {
    let rank = firstRank + step;
    if (rank >= end) { break; }
    let distanceKey = sortedDistances[sortedDistancesOffset + rank];
    if (distanceKey > MAXIMUM_DISTANCE_KEY) { break; }
    farthest = distanceKey;
    flags |= addFlowSmoothingTerm(&total, readLocationWeight(rank));
    // Test only full shells. Looking one key into the next block is safe within the origin row.
    if (best == NO_RADIUS &&
        (rank + 1u == rowEnd || sortedDistances[sortedDistancesOffset + rank + 1u] != distanceKey) &&
        meetsNeighborhoodSize(&total, flags, sizeBits)) {
      best = distanceKey;
    }
  }
  candidates[candidatesOffset + index * 2u] = best;
  candidates[candidatesOffset + index * 2u + 1u] = farthest;
`;

export function getFlowSmoothingMeanConstantsWGSL(scaleExponent: number): string {
  return /* wgsl */ `
  const MAXIMUM_FLOAT: f32 = 0x1.fffffep127;
  // A power of two preserves large significands and leaves room for ${2 ** (scaleExponent - 1)} terms.
  const SCALE_DOWN: f32 = 0x1p-${scaleExponent};
  const SCALE_UP: f32 = 0x1p${scaleExponent};
  const SCALED_LIMIT: f32 = MAXIMUM_FLOAT * SCALE_DOWN;`;
}

export const FLOW_SMOOTHING_MEAN_STEP_WGSL = /* wgsl */ `      // Weights are at most one. Overflow requires a large same-sign weighted addition.
      if (valueScale == 1.0 && max(abs(sum), abs(value)) >= 0x1p127) {
        let weightedValue = weight * value;
        let largerMagnitude = max(abs(sum), abs(weightedValue));
        let sameSign = (sum > 0.0 && weightedValue > 0.0) ||
          (sum < 0.0 && weightedValue < 0.0);
        // Subtracting the larger magnitude from the limit is exact in this range.
        // Include equality to cover rounding if the multiply and add are fused.
        if (sameSign && largerMagnitude >= 0x1p127 && largerMagnitude <= MAXIMUM_FLOAT &&
            min(abs(sum), abs(weightedValue)) >= MAXIMUM_FLOAT - largerMagnitude) {
          valueScale = SCALE_DOWN;
          sum = sum * valueScale;
        }
      }
      if (valueScale == 1.0) {
        sum = sum + weight * value;
      } else {
        sum = sum + weight * (value * valueScale);
        // Once the numerator fits again, keep subsequent small terms at full precision.
        if (abs(sum) <= SCALED_LIMIT) {
          sum = sum * SCALE_UP;
          valueScale = 1.0;
        }
      }`;

export const FLOW_SMOOTHING_MEAN_FINISH_WGSL = /* wgsl */ `  var mean = sum / total;
  if (valueScale != 1.0 && (bitcast<u32>(mean) & 0x7fffffffu) < 0x7f800000u) {
    // Rounding in the quotient can overshoot the largest representable finite mean.
    mean = clamp(mean, -SCALED_LIMIT, SCALED_LIMIT) * SCALE_UP;
  }`;

export const FLOW_SMOOTHING_SUPPORT_WGSL = /* wgsl */ `
  let zone = index / BLOCK_COUNT;
  let blockStart = (index % BLOCK_COUNT) * BLOCK_WIDTH;
  let blockEnd = min(blockStart + BLOCK_WIDTH, ZONE_COUNT);
  let weightRow = kernelWeightsOffset + zone * ZONE_COUNT;
  var first = blockEnd;
  var end = blockEnd;
  for (var step = 0u; step < BLOCK_WIDTH; step++) {
    let neighbour = blockStart + step;
    if (neighbour >= blockEnd) { break; }
    if (kernelWeights[weightRow + neighbour] != 0.0) {
      first = neighbour;
      end = neighbour + 1u;
      break;
    }
  }
  // Search backwards only to the first hit. Empty blocks retain first == end.
  for (var step = 0u; step < BLOCK_WIDTH; step++) {
    let neighbour = blockEnd - 1u - step;
    if (neighbour <= first) { break; }
    if (kernelWeights[weightRow + neighbour] != 0.0) {
      end = neighbour + 1u;
      break;
    }
  }
  support[supportOffset + index * 2u] = first;
  support[supportOffset + index * 2u + 1u] = end;
`;

export const FLOW_SMOOTHING_TILED_MEAN_DECLARATIONS_WGSL = /* wgsl */ `
override FIRST_ORIGIN: u32;
override BLOCK: u32;
const MEAN_STATE_WORD_COUNT: u32 = ${FLOW_SMOOTHING_MEAN_STATE_WORD_COUNT}u;
${EXACT_FLOW_SUM_WGSL}

fn getFlowMeanBits(sum: ptr<function, ExactSum>, denominator: f32, flags: u32) -> u32 {
  let denominatorBits = bitcast<u32>(denominator) & 0x7fffffffu;
  if (denominatorBits == 0u || denominatorBits >= 0x7f800000u || flags >= 3u) {
    return 0x7fc00000u;
  }
  if (flags != 0u) { return select(0x7f800000u, 0xff800000u, flags == 2u); }

  let sign = (*sum)[WORD_COUNT - 1u] & 0x80000000u;
  if (sign != 0u) {
    var carry = 1u;
    for (var word = 0u; word < WORD_COUNT; word++) {
      let inverted = ~(*sum)[word];
      let magnitude = inverted + carry;
      (*sum)[word] = magnitude;
      carry = u32(magnitude < inverted);
    }
  }
  var upperWord = WORD_COUNT;
  for (var remaining = WORD_COUNT; remaining > 0u; remaining--) {
    if ((*sum)[remaining - 1u] != 0u) {
      upperWord = remaining - 1u;
      break;
    }
  }
  if (upperWord == WORD_COUNT) { return 0u; }

  // Normalize before converting so even a numerator outside float32 range can be divided.
  let leading = firstLeadingBit((*sum)[upperWord]);
  let leftShift = 31u - leading;
  var normalized = (*sum)[upperWord] << leftShift;
  var wholeLowerWords = upperWord;
  var sticky = false;
  if (leftShift != 0u && upperWord > 0u) {
    wholeLowerWords = upperWord - 1u;
    let lower = (*sum)[wholeLowerWords];
    normalized |= lower >> (32u - leftShift);
    sticky = (lower << leftShift) != 0u;
  }
  for (var word = 0u; word < WORD_COUNT; word++) {
    if (word >= wholeLowerWords || sticky) { break; }
    sticky = (*sum)[word] != 0u;
  }
  let leadingSignificand = normalized >> 8u;
  let roundingBits = normalized & 255u;
  let roundedSignificand = leadingSignificand +
    u32(roundingBits > 128u || (roundingBits == 128u && (sticky || (leadingSignificand & 1u) != 0u)));
  let quotient = frexp((f32(roundedSignificand) * 0x1p-24) / denominator);
  let exponent = i32(upperWord * 32u + leading) - 148 + quotient.exp;
  let fraction = bitcast<u32>(quotient.fract) & 0x7fffffu;
  // The mathematical mean lies within the finite input range. Clamp a rounded overshoot.
  if (exponent > 128) { return sign | 0x7f7fffffu; }
  if (exponent >= -125) { return sign | (u32(exponent + 126) << 23u) | fraction; }
  if (exponent < -149) { return sign; }
  // Pack subnormals explicitly; ordinary f32 arithmetic can flush their result to zero.
  let significand = fraction | 0x800000u;
  let shift = u32(-125 - exponent);
  let rounded = significand >> shift;
  let halfway = 1u << (shift - 1u);
  let remainder = significand & ((1u << shift) - 1u);
  return sign | (rounded + u32(remainder > halfway || (remainder == halfway && (rounded & 1u) != 0u)));
}
`;

/** One bounded reduction block in a row-major output-origin tile. */
export function getTiledFlowSmoothingMeanWGSL(pass: 'origins' | 'destinations'): string {
  const originPass = pass === 'origins';
  const valueIndex = originPass
    ? 'neighbour * ZONE_COUNT + destination'
    : 'localOrigin * ZONE_COUNT + neighbour';
  const outputIndex = originPass ? 'index' : 'FIRST_ORIGIN * ZONE_COUNT + index';
  return /* wgsl */ `
  let localOrigin = index / ZONE_COUNT;
  let destination = index % ZONE_COUNT;
  let weightZone = ${originPass ? 'FIRST_ORIGIN + localOrigin' : 'destination'};
  let weightRow = kernelWeightsOffset + weightZone * ZONE_COUNT;
  let supportWord = supportOffset + (weightZone * BLOCK_COUNT + BLOCK) * 2u;
  let first = support[supportWord];
  let end = support[supportWord + 1u];
  let stateWord = meanStateOffset + index * MEAN_STATE_WORD_COUNT;
  var sum: ExactSum;
  var denominator = 0.0;
  var flags = 0u;
  if (BLOCK != 0u) {
    for (var word = 0u; word < WORD_COUNT; word++) {
      sum[word] = meanState[stateWord + word];
    }
    flags = meanState[stateWord + WORD_COUNT];
    denominator = bitcast<f32>(meanState[stateWord + WORD_COUNT + 1u]);
  }
  for (var step = 0u; step < BLOCK_WIDTH; step++) {
    let neighbour = first + step;
    if (neighbour >= end) { break; }
    let weight = kernelWeights[weightRow + neighbour];
    denominator += weight;
    if (weight != 0.0) {
      let valueBits = values[valuesOffset + ${valueIndex}];
      // A unit weight preserves the input word. A nonzero Gaussian leaves the class and sign
      // of NaN and infinity unchanged, so no floating-point multiplication is needed for them.
      var termBits = valueBits;
      if (weight != 1.0 && (valueBits & 0x7fffffffu) < 0x7f800000u) {
        termBits = bitcast<u32>(weight * bitcast<f32>(valueBits));
      }
      flags |= addFlowSmoothingTerm(&sum, termBits);
    }
  }
  if (BLOCK + 1u == BLOCK_COUNT) {
    means[meansOffset + ${outputIndex}] = getFlowMeanBits(&sum, denominator, flags);
  } else {
    for (var word = 0u; word < WORD_COUNT; word++) {
      meanState[stateWord + word] = sum[word];
    }
    meanState[stateWord + WORD_COUNT] = flags;
    meanState[stateWord + WORD_COUNT + 1u] = bitcast<u32>(denominator);
  }
`;
}
