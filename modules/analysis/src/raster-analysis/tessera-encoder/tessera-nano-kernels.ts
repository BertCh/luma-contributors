// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {IS_FINITE_VALUE_WGSL, GET_QUIET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  TESSERA_NANO_EMBEDDING_DIMENSIONS,
  TESSERA_NANO_MAXIMUM_OBSERVATIONS,
  TESSERA_NANO_MAXIMUM_SEQUENCE_LENGTH,
  TESSERA_NANO_MODEL
} from './tessera-nano-parameters';

export const TESSERA_NANO_ATTENTION_WORKGROUP_SIZE = 64;

// Squaring and summing up to 576 values of magnitude 2^58 cannot overflow float32.
const SAFE_SQUARE_MAGNITUDE = '288230376151711744.0';

// Input statistics from the Nano inference contract, in model band order.
const SENTINEL2_MEAN = [
  1633.0042, 1341.109, 1539.5536, 3054.8269, 3117.4658, 2004.1648, 2694.7275, 2945.1504, 2266.6079,
  1657.3094
];
const SENTINEL2_DEVIATION = [
  1999.4603, 2014.7549, 1929.2201, 1754.2493, 1649.9807, 1936.8988, 1748.6041, 1708.6991, 1207.525,
  1108.6046
];
const SENTINEL1_ASCENDING_MEAN = [5909.3921, 3405.0322];
const SENTINEL1_ASCENDING_DEVIATION = [1507.175, 1531.2615];
const SENTINEL1_DESCENDING_MEAN = [5816.1382, 3277.7576];
const SENTINEL1_DESCENDING_DEVIATION = [1554.6475, 1546.4733];

function getStandardization(means: number[], deviations: number[], enabled: boolean): string {
  if (!enabled) return 'return value;';
  const literals = (values: readonly number[]) =>
    values.map(value => Math.fround(value)).join(', ');
  return /* wgsl */ `
    let mean = array<f32, ${means.length}>(${literals(means)});
    let deviation = array<f32, ${deviations.length}>(${literals(deviations)});
    return (value - mean[channel]) / deviation[channel];`;
}

export function getTesseraNanoObservationKernel(options: {
  optical: boolean;
  useOpticalMask: boolean;
  useAscendingMask: boolean;
  useDescendingMask: boolean;
  opticalCount: number;
  ascendingCount: number;
  descendingCount: number;
  capacity: number;
  standardize: boolean;
}): {declarations: string; body: string} {
  const {
    optical,
    useOpticalMask,
    useAscendingMask,
    useDescendingMask,
    opticalCount,
    ascendingCount,
    descendingCount,
    capacity,
    standardize
  } = options;
  const width = optical ? 11 : 3;
  const sensorIndex = optical ? 0 : 1;
  const observationCount = optical ? opticalCount : ascendingCount + descendingCount;
  const unmaskedOptical = optical && !useOpticalMask;
  const paddedIndex = 'getPaddedIndex(token, count, length)';
  const opticalRead = /* wgsl */ `
fn readObservation(pixel: u32, observation: u32, channel: u32) -> f32 {
  return opticalFrames[opticalFramesOffset + (pixel * ${opticalCount}u + observation) * 11u + channel];
}
${
  useOpticalMask
    ? /* wgsl */ `
fn isObserved(pixel: u32, observation: u32) -> bool {
  return opticalMask[opticalMaskOffset + pixel * ${opticalCount}u + observation] != 0u;
}`
    : ''
}
fn standardizeBand(observation: u32, channel: u32, value: f32) -> f32 {
  ${getStandardization(SENTINEL2_MEAN, SENTINEL2_DEVIATION, standardize)}
}`;
  const radarRead = /* wgsl */ `
fn readObservation(pixel: u32, observation: u32, channel: u32) -> f32 {
  ${
    ascendingCount
      ? `
  if (observation < ${ascendingCount}u) {
    return ascendingFrames[ascendingFramesOffset + (pixel * ${ascendingCount}u + observation) * 3u + channel];
  }`
      : ''
  }
  ${
    descendingCount
      ? `
  return descendingFrames[descendingFramesOffset + (pixel * ${descendingCount}u + observation - ${ascendingCount}u) * 3u + channel];`
      : 'return 0.0;'
  }
}
fn isObserved(pixel: u32, observation: u32) -> bool {
  ${
    useAscendingMask
      ? /* wgsl */ `
  if (observation < ${ascendingCount}u) {
    return ascendingMask[ascendingMaskOffset + pixel * ${ascendingCount}u + observation] != 0u;
  }`
      : ''
  }
  ${
    useDescendingMask
      ? /* wgsl */ `
  if (observation >= ${ascendingCount}u) {
    return descendingMask[descendingMaskOffset + pixel * ${descendingCount}u + observation - ${ascendingCount}u] != 0u;
  }`
      : ''
  }
  let verticalCoPolarization = readObservation(pixel, observation, 0u);
  let verticalCrossPolarization = readObservation(pixel, observation, 1u);
  return !isFiniteValue(verticalCoPolarization) || !isFiniteValue(verticalCrossPolarization) ||
    verticalCoPolarization != 0.0 || verticalCrossPolarization != 0.0;
}
fn standardizeBand(observation: u32, channel: u32, value: f32) -> f32 {
  if (observation < ${ascendingCount}u) {
    ${getStandardization(SENTINEL1_ASCENDING_MEAN, SENTINEL1_ASCENDING_DEVIATION, standardize)}
  }
  ${getStandardization(SENTINEL1_DESCENDING_MEAN, SENTINEL1_DESCENDING_DEVIATION, standardize)}
}`;

  if (observationCount === 0) {
    return {
      declarations: '',
      body: /* wgsl */ `
  counts[countsOffset + index] = 0u;
  invalidObservations[invalidObservationsOffset + 2u * index + ${sensorIndex}u] = 0u;
  days[daysOffset + index] = 0.0;
  for (var channel = 0u; channel < ${width - 1}u; channel++) {
    bands[bandsOffset + index * ${width - 1}u + channel] = 0.0;
  }`
    };
  }

  return {
    declarations: /* wgsl */ `
${optical ? opticalRead : radarRead}
${IS_FINITE_VALUE_WGSL}
const OBSERVATION_COUNT = ${observationCount}u;
const TOKEN_CAPACITY = ${capacity}u;
const MODEL_SEQUENCE_LIMIT = ${TESSERA_NANO_MAXIMUM_SEQUENCE_LENGTH}u;

// NumPy floors binary64 linspace samples. Only exactly integral rational positions can
// cross an integer due to its rounding. For a step in [1, 2), the division residue is
// numerator * (2^52 mod 255) mod 255. Compare the resulting error with half the gap to
// the previous representable value. The last sample is set explicitly by linspace.
fn getSubsampleIndex(token: u32, count: u32, length: u32) -> u32 {
  let numerator = token * (count - 1u);
  let denominator = length - 1u;
  let position = numerator / denominator;
  if (count > MODEL_SEQUENCE_LIMIT && count <= 510u &&
      token > 0u && token < denominator && numerator % denominator == 0u) {
    let residue = ((count - 1u) * 16u) % 255u;
    if (residue > 0u && residue < 128u) {
      let previousPower = 1u << (31u - countLeadingZeros(position - 1u));
      if (2u * token * residue > 255u * previousPower) { return position - 1u; }
    }
  }
  return position;
}

// Append the middle index of each NumPy array_split group, or repeat cyclically.
fn getPaddedIndex(token: u32, count: u32, length: u32) -> u32 {
  if (count >= length) { return getSubsampleIndex(token, count, length); }
  if (token < count) { return token; }
  let extra = length - count;
  let group = token - count;
  if (extra > count) { return group % count; }
  let base = count / extra;
  let remainder = count % extra;
  let groupSize = base + u32(group < remainder);
  return group * base + min(group, remainder) + groupSize / 2u;
}`,
    body: /* wgsl */ `
  ${
    unmaskedOptical
      ? 'let count = OBSERVATION_COUNT;'
      : /* wgsl */ `
  // A stable walk over one bounded pixel history, never over raster rows.
  var selected: array<u32, ${TESSERA_NANO_MAXIMUM_OBSERVATIONS}>;
  var count = 0u;
  for (var observation = 0u; observation < OBSERVATION_COUNT; observation++) {
    if (isObserved(index, observation)) {
      selected[count] = observation;
      count += 1u;
    }
  }`
  }
  let length = min(MODEL_SEQUENCE_LIMIT, ((count + 7u) / 8u) * 8u);
  counts[countsOffset + index] = length;
  var validObservations = true;
  for (var token = 0u; token < TOKEN_CAPACITY; token++) {
    let row = index * TOKEN_CAPACITY + token;
    var observation = 0u;
    var day = 0.0;
    if (token < length) {
      observation = ${unmaskedOptical ? paddedIndex : `selected[${paddedIndex}]`};
      let observedDay = readObservation(index, observation, ${width - 1}u);
      let validDay = isFiniteValue(observedDay) && observedDay >= 1.0 && observedDay <= 365.0 &&
        observedDay == floor(observedDay);
      validObservations = validDay && validObservations;
      day = select(0.0, observedDay, validDay);
    }
    days[daysOffset + row] = day;
    for (var channel = 0u; channel < ${width - 1}u; channel++) {
      var value = 0.0;
      if (token < length) {
        let raw = readObservation(index, observation, channel);
        let finiteRaw = isFiniteValue(raw);
        validObservations = finiteRaw && validObservations;
        value = standardizeBand(observation, channel, select(0.0, raw, finiteRaw));
      }
      let finiteBand = isFiniteValue(value);
      validObservations = finiteBand && validObservations;
      bands[bandsOffset + row * ${width - 1}u + channel] = select(0.0, value, finiteBand);
    }
  }
  invalidObservations[invalidObservationsOffset + 2u * index + ${sensorIndex}u] = u32(!validObservations);`
  };
}

export function getTesseraNanoPositionBody(biasOffset: number): string {
  const {width} = TESSERA_NANO_MODEL;
  return /* wgsl */ `
  let channel = index % ${width}u;
  let row = index / ${width}u;
  let day = days[daysOffset + row];
  let pairedChannel = channel & 0xfffffffeu;
  let phase = day * exp(f32(pairedChannel) * (-9.210340371976184 / ${width}.0));
  let position = select(sin(phase), cos(phase), channel % 2u == 1u);
  values[valuesOffset + index] = (values[valuesOffset + index] + weights[weightsOffset + ${biasOffset}u + channel]) + position;`;
}

export function getTesseraNanoBiasBody(width: number, biasOffset: number, relu: boolean): string {
  return /* wgsl */ `
  let value = values[valuesOffset + index] + weights[weightsOffset + ${biasOffset}u + index % ${width}u];
  values[valuesOffset + index] = ${relu ? 'select(value, 0.0, value < 0.0)' : 'value'};`;
}

export function getTesseraNanoQueryKeyBody(
  biasOffset: number,
  queryGainOffset: number,
  keyGainOffset: number
): string {
  const {width, headWidth, headCount} = TESSERA_NANO_MODEL;
  return /* wgsl */ `
  let token = index / ${headCount}u;
  let headBase = (index % ${headCount}u) * ${headWidth}u;
  let base = valuesOffset + token * ${3 * width}u + headBase;
  let bias = weightsOffset + ${biasOffset}u + headBase;
  var queryMagnitude = 0.0;
  var keyMagnitude = 0.0;
  for (var channel = 0u; channel < ${headWidth}u; channel++) {
    queryMagnitude = max(queryMagnitude, abs(values[base + channel] + weights[bias + channel]));
    keyMagnitude = max(keyMagnitude, abs(values[base + ${width}u + channel] + weights[bias + ${width}u + channel]));
  }
  let queryDivisor = ${getSquareDivisor('queryMagnitude')};
  let keyDivisor = ${getSquareDivisor('keyMagnitude')};
  var querySquares = 0.0;
  var keySquares = 0.0;
  for (var channel = 0u; channel < ${headWidth}u; channel++) {
    let query = (values[base + channel] + weights[bias + channel]) / queryDivisor;
    let key = (values[base + ${width}u + channel] + weights[bias + ${width}u + channel]) / keyDivisor;
    querySquares += query * query;
    keySquares += key * key;
  }
  // PyTorch RMSNorm defaults to float32 machine epsilon for float32 inference.
  let epsilon = 1.1920928955078125e-7;
  let queryScale = inverseSqrt(querySquares / ${headWidth}.0 + epsilon / queryDivisor / queryDivisor);
  let keyScale = inverseSqrt(keySquares / ${headWidth}.0 + epsilon / keyDivisor / keyDivisor);
  for (var channel = 0u; channel < ${headWidth}u; channel++) {
    let query = (values[base + channel] + weights[bias + channel]) / queryDivisor;
    let key = (values[base + ${width}u + channel] + weights[bias + ${width}u + channel]) / keyDivisor;
    values[base + channel] = query * queryScale * weights[weightsOffset + ${queryGainOffset}u + channel];
    values[base + ${width}u + channel] = key * keyScale * weights[weightsOffset + ${keyGainOffset}u + channel];
    values[base + ${2 * width}u + channel] += weights[bias + ${2 * width}u + channel];
  }`;
}

export function getTesseraNanoSoftmaxDeclarations(capacity: number): string {
  const workgroupSize = TESSERA_NANO_ATTENTION_WORKGROUP_SIZE;
  return /* wgsl */ `
const TOKEN_CAPACITY = ${capacity}u;
const ATTENTION_LANES = ${workgroupSize}u;
const NEGATIVE_FLOAT_LIMIT = -3.4028234663852886e38;
var<workgroup> scores: array<f32, TOKEN_CAPACITY>;
var<workgroup> maxima: array<f32, ATTENTION_LANES>;
var<workgroup> totals: array<f32, ATTENTION_LANES>;

fn softmax(lane: u32, tokenCount: u32, laneMaximum: f32) -> f32 {
  maxima[lane] = laneMaximum;
  workgroupBarrier();
  for (var width = ATTENTION_LANES / 2u; width > 0u; width /= 2u) {
    if (lane < width) { maxima[lane] = max(maxima[lane], maxima[lane + width]); }
    workgroupBarrier();
  }
  var laneTotal = 0.0;
  for (var token = lane; token < tokenCount; token += ATTENTION_LANES) {
    let weight = exp(scores[token] - maxima[0]);
    scores[token] = weight;
    laneTotal += weight;
  }
  totals[lane] = laneTotal;
  workgroupBarrier();
  for (var width = ATTENTION_LANES / 2u; width > 0u; width /= 2u) {
    if (lane < width) { totals[lane] += totals[lane + width]; }
    workgroupBarrier();
  }
  return totals[0];
}`;
}

export function getTesseraNanoAttentionBody(): string {
  const {width, headWidth, headCount} = TESSERA_NANO_MODEL;
  return /* wgsl */ `
  if (workgroupIndex >= INVOCATION_COUNT / ATTENTION_LANES) { return; }
  let lane = localInvocationIndex;
  let pixel = workgroupIndex / (TOKEN_CAPACITY * ${headCount}u);
  let head = workgroupIndex % ${headCount}u;
  let query = (workgroupIndex / ${headCount}u) % TOKEN_CAPACITY;
  let tokenCount = max(counts[countsOffset + pixel], 1u);
  let pixelRow = pixel * TOKEN_CAPACITY;
  let headBase = head * ${headWidth}u;
  let queryBase = projectionsOffset + (pixelRow + query) * ${3 * width}u + headBase;
  var laneMaximum = NEGATIVE_FLOAT_LIMIT;
  if (query < tokenCount) {
    for (var key = lane; key < tokenCount; key += ATTENTION_LANES) {
      let keyBase = projectionsOffset + (pixelRow + key) * ${3 * width}u + ${width}u + headBase;
      var dotProduct = 0.0;
      for (var channel = 0u; channel < ${headWidth}u; channel++) {
        dotProduct += projections[queryBase + channel] * projections[keyBase + channel];
      }
      let score = dotProduct * inverseSqrt(${headWidth}.0);
      scores[key] = score;
      laneMaximum = max(laneMaximum, score);
    }
  }
  let activeKeys = select(0u, tokenCount, query < tokenCount);
  let total = softmax(lane, activeKeys, laneMaximum);
  if (lane < ${headWidth}u) {
    var weighted = 0.0;
    for (var key = 0u; key < activeKeys; key++) {
      let valueBase = projectionsOffset + (pixelRow + key) * ${3 * width}u + ${2 * width}u + headBase;
      weighted += (scores[key] / total) * projections[valueBase + lane];
    }
    attention[attentionOffset + (pixelRow + query) * ${width}u + headBase + lane] = weighted;
  }`;
}

function getSquareDivisor(magnitude: string): string {
  // One eighth keeps the reciprocal normal even at the largest finite float32 magnitude.
  return `select(1.0, ${magnitude} * 0.125, ${magnitude} > ${SAFE_SQUARE_MAGNITUDE})`;
}

/** Center in anchor-relative coordinates and scale large centered values before squaring. */
function getTesseraNanoLayerNormReduction(width: string): string {
  return /* wgsl */ `
  let relativeMean = sum / f32(${width});
  var magnitude = 0.0;
  for (var channel = 0u; channel < ${width}; channel++) {
    row[channel] -= relativeMean;
    magnitude = max(magnitude, abs(row[channel]));
  }
  let divisor = ${getSquareDivisor('magnitude')};
  var squares = 0.0;
  for (var channel = 0u; channel < ${width}; channel++) {
    row[channel] /= divisor;
    squares += row[channel] * row[channel];
  }
  let multiplier = inverseSqrt(squares / f32(${width}) + 1e-5 / divisor / divisor);`;
}

export function getTesseraNanoLayerNormBody(options: {
  width: number;
  bias: number;
  gain: number;
  shift: number;
  residual?: boolean;
  relu?: boolean;
}): string {
  const {width, bias, gain, shift, residual, relu} = options;
  return /* wgsl */ `
  let base = valuesOffset + index * ${width}u;
  var anchor = 0.0;
  var sum = 0.0;
  var row: array<f32, ${width}>;
  for (var channel = 0u; channel < ${width}u; channel++) {
    let projected = values[base + channel] + weights[weightsOffset + ${bias}u + channel];
    let value = projected ${residual ? `+ residual[residualOffset + index * ${width}u + channel]` : ''};
    if (channel == 0u) { anchor = value; }
    row[channel] = value - anchor;
    sum += row[channel];
  }
  ${getTesseraNanoLayerNormReduction(`${width}u`)}
  for (var channel = 0u; channel < ${width}u; channel++) {
    let normalized = row[channel] * multiplier * weights[weightsOffset + ${gain}u + channel];
    let value = normalized + weights[weightsOffset + ${shift}u + channel];
    values[base + channel] = ${relu ? 'select(value, 0.0, value < 0.0)' : 'value'};
  }`;
}

export function getTesseraNanoPoolBody(sensorOffset: number, biasOffset: number): string {
  const {width, fusionInputWidth} = TESSERA_NANO_MODEL;
  return /* wgsl */ `
  if (workgroupIndex >= INVOCATION_COUNT / ATTENTION_LANES) { return; }
  let lane = localInvocationIndex;
  let pixel = workgroupIndex;
  let tokenCount = max(1u, counts[countsOffset + pixel]);
  let pixelRow = pixel * TOKEN_CAPACITY;
  var laneMaximum = NEGATIVE_FLOAT_LIMIT;
  for (var token = lane; token < tokenCount; token += ATTENTION_LANES) {
    let score = poolLogits[poolLogitsOffset + pixelRow + token] + weights[weightsOffset + ${biasOffset}u];
    scores[token] = score;
    laneMaximum = max(laneMaximum, score);
  }
  let total = softmax(lane, tokenCount, laneMaximum);
  for (var channel = lane; channel < ${width}u; channel += ATTENTION_LANES) {
    var pooled = 0.0;
    for (var token = 0u; token < tokenCount; token++) {
      pooled += (scores[token] / total) * values[valuesOffset + (pixelRow + token) * ${width}u + channel];
    }
    fused[fusedOffset + pixel * ${fusionInputWidth}u + ${sensorOffset}u + channel] =
      select(pooled, values[valuesOffset + pixelRow * ${width}u + channel], tokenCount == 1u);
  }`;
}

export function getTesseraNanoPublishKernel(biasOffset: number) {
  return {
    declarations: /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${GET_QUIET_NAN_WGSL}
const EMBEDDING_WIDTH = ${TESSERA_NANO_EMBEDDING_DIMENSIONS}u;`,
    body: /* wgsl */ `
  let base = index * EMBEDDING_WIDTH;
  let observed = opticalCounts[opticalCountsOffset + index] + radarCounts[radarCountsOffset + index] > 0u;
  let flagBase = invalidObservationsOffset + 2u * index;
  var usable = observed && (invalidObservations[flagBase] | invalidObservations[flagBase + 1u]) == 0u;
  var row: array<f32, EMBEDDING_WIDTH>;
  var anchor = 0.0;
  var sum = 0.0;
  for (var channel = 0u; channel < EMBEDDING_WIDTH; channel++) {
    let value = values[valuesOffset + base + channel] + weights[weightsOffset + ${biasOffset}u + channel];
    if (channel == 0u) { anchor = value; }
    row[channel] = value - anchor;
    usable = isFiniteValue(value) && usable;
    sum += row[channel];
  }
  ${getTesseraNanoLayerNormReduction('EMBEDDING_WIDTH')}
  usable = usable && isFiniteValue(squares);
  for (var channel = 0u; channel < EMBEDDING_WIDTH; channel++) {
    vectors[vectorsOffset + base + channel] = select(getQuietNaN(), row[channel] * multiplier, usable);
  }
  validity[validityOffset + index] = u32(usable);
  invalid[invalidOffset + index] = u32(!usable);`
  };
}

export function getTesseraNanoQuantizeKernel() {
  const dimensions = TESSERA_NANO_EMBEDDING_DIMENSIONS;
  const wordCount = dimensions / 4;
  return {
    declarations: /* wgsl */ `
const EMBEDDING_WIDTH = ${dimensions}u;
const WORD_COUNT = ${wordCount}u;

// NumPy rounds halfway cases to the nearest even signed code.
fn encodeByte(value: f32) -> u32 {
  let magnitude = min(abs(value), 127.0);
  let whole = floor(magnitude);
  let fraction = magnitude - whole;
  let increment = fraction > 0.5 || (fraction == 0.5 && u32(whole) % 2u == 1u);
  let code = i32(whole + f32(u32(increment))) * select(1, -1, value < 0.0);
  return bitcast<u32>(code) & 255u;
}`,
    body: /* wgsl */ `
  let usable = validity[validityOffset + index] != 0u;
  let base = vectorsOffset + index * EMBEDDING_WIDTH;
  var scale = 0.0;
  if (usable) {
    var maximum = 1e-12;
    for (var channel = 0u; channel < EMBEDDING_WIDTH; channel++) {
      maximum = max(maximum, abs(vectors[base + channel]));
    }
    scale = maximum / 127.0;
  }
  scales[scalesOffset + index] = scale;
  for (var word = 0u; word < WORD_COUNT; word++) {
    var packed = 0x80808080u;
    if (usable) {
      packed = 0u;
      for (var lane = 0u; lane < 4u; lane++) {
        packed |= encodeByte(vectors[base + word * 4u + lane] / scale) << (lane * 8u);
      }
    }
    words[wordsOffset + index * WORD_COUNT + word] = packed;
  }`
  };
}
