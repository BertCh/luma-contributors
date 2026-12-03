// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {
  DECODE_ORDERED_KEY_WGSL,
  GET_ORDERED_KEY_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {ANCHOR_NUMERICS, PARAMETER_ACCESS, RANGES} from './depth-terrain-anchor-kernels';
import {
  ANCHOR_PARAMETER,
  HISTOGRAM_SUBBINS,
  LOG_FIT_KEY_SCALE,
  METRIC_NEAR_RANGE
} from './depth-terrain-anchor-parameters';

const FIT_SHAPE = /* wgsl */ `
override BIN_COUNT: u32;
const SUBBINS = ${HISTOGRAM_SUBBINS}u;
`;

const FIT_SAMPLE = /* wgsl */ `
${ANCHOR_NUMERICS}
${PARAMETER_ACCESS}
${RANGES}

fn fitCoordinate(predicted: f32) -> f32 {
  let rounded = floor(predicted * ${LOG_FIT_KEY_SCALE}.0 + 0.5) / ${LOG_FIT_KEY_SCALE}.0;
  return select(rounded, 0.0, rounded == 0.0);
}

fn inFit(value: f32, bounds: vec2f) -> bool {
  return isFiniteValue(value) && value >= bounds.x && value <= bounds.y;
}

fn isFitSample(predicted: f32, terrain: f32, flags: u32) -> bool {
  // PREPARE_PIXELS only records a DEM logarithm for a hit inside the metric fit bounds.
  return flags == 0u && inFit(predicted, predictedLogBounds()) && isFiniteValue(terrain);
}
`;

export const PREDICTED_KEY_DECLARATIONS = FIT_SAMPLE + GET_ORDERED_KEY_WGSL;

export const BUILD_PREDICTED_KEYS = /* wgsl */ `
let base = preparedOffset + 4u * index;
let predicted = prepared[base];
eligibleKeys[eligibleKeysOffset + index] = MISSING;
if (isFitSample(predicted, prepared[base + 1u], u32(prepared[base + 2u]))) {
  eligibleKeys[eligibleKeysOffset + index] = getOrderedKey(fitCoordinate(predicted));
}
`;

const SEARCH_SORTED = getBinarySearchWGSL('sortedKeys');
const SEARCH_EDGES = getBinarySearchWGSL('edges', 'f32');

export const COUNT_FIT_DECLARATIONS =
  ANCHOR_NUMERICS + SEARCH_SORTED + 'override PIXEL_COUNT: u32;';
export const COUNT_FIT_SAMPLES = /* wgsl */ `
eligibleCount[eligibleCountOffset] = lowerBoundSortedKeys(0u, PIXEL_COUNT, MISSING);
`;

export const QUANTILE_DECLARATIONS =
  ANCHOR_NUMERICS + DECODE_ORDERED_KEY_WGSL + UINT64_WGSL + FIT_SHAPE;

/** Linearly interpolated empirical quantiles with exact integer order-statistic indices. */
export const GET_QUANTILE_EDGES = /* wgsl */ `
let count = eligibleCount[eligibleCountOffset];
if (count == 0u) {
  edges[edgesOffset + index] = getNaN();
  return;
}
let rankProduct = multiplyUint32Wide(index, count - 1u);
var lower = rankProduct.y / BIN_COUNT;
var remainder = rankProduct.y % BIN_COUNT;
if (rankProduct.x != 0u) {
  let rank = divideUint64ByUint32(rankProduct, BIN_COUNT);
  lower = rank.quotient.y;
  remainder = rank.remainder;
}
let left = decodeOrderedKey(sortedKeys[sortedKeysOffset + lower]);
let right = decodeOrderedKey(sortedKeys[sortedKeysOffset + min(lower + 1u, count - 1u)]);
edges[edgesOffset + index] = left + (right - left) * (f32(remainder) / f32(BIN_COUNT));
`;

const BIN_LOOKUP = /* wgsl */ `
${FIT_SAMPLE}
${FIT_SHAPE}
${SEARCH_EDGES}

fn quantileBin(coordinate: f32) -> u32 {
  // Internal boundaries belong to the bin on the right. Identical cuts create empty bins.
  return upperBoundEdges(1u, BIN_COUNT, coordinate) - 1u;
}
`;

export const TERRAIN_KEY_DECLARATIONS = BIN_LOOKUP;
export const BUILD_TERRAIN_KEYS = /* wgsl */ `
let base = preparedOffset + 4u * index;
let predicted = prepared[base];
let terrain = prepared[base + 1u];
terrainKeys[terrainKeysOffset + index] = MISSING;
if (!isFitSample(predicted, terrain, u32(prepared[base + 2u]))) { return; }
let bounds = terrainLogBounds();
let position = clamp((terrain - bounds.x) / (bounds.y - bounds.x), 0.0, 1.0);
let subbin = min(u32(position * f32(SUBBINS)), SUBBINS - 1u);
terrainKeys[terrainKeysOffset + index] = quantileBin(fitCoordinate(predicted)) * SUBBINS + subbin;
`;

export const MEDIAN_DECLARATIONS = /* wgsl */ `
${FIT_SAMPLE}
${FIT_SHAPE}
${SEARCH_SORTED}
${GET_ORDERED_KEY_WGSL}
${DECODE_ORDERED_KEY_WGSL}
`;

/** One invocation per quantile bin, with a fixed-size DEM histogram walk. */
export const GET_BIN_MEDIANS = /* wgsl */ `
let rawBase = rawKnotsOffset + 2u * index;
rawKnots[rawBase] = getNaN();
rawKnots[rawBase + 1u] = getNaN();
let count = eligibleCount[eligibleCountOffset];
if (count == 0u) { return; }
var begin = 0u;
var end = count;
if (index > 0u) {
  begin = lowerBoundSortedKeys(0u, count, getOrderedKey(edges[edgesOffset + index]));
}
if (index + 1u < BIN_COUNT) {
  end = lowerBoundSortedKeys(begin, count, getOrderedKey(edges[edgesOffset + index + 1u]));
}
let population = end - begin;
let minimum = u32(parameter(${ANCHOR_PARAMETER.minimumBinSamplesLow}u)) |
  (u32(parameter(${ANCHOR_PARAMETER.minimumBinSamplesHigh}u)) << 16u);
if (population < minimum) { return; }
let lower = (population - 1u) / 2u;
let upper = population / 2u;
let left = decodeOrderedKey(sortedKeys[sortedKeysOffset + begin + lower]);
let right = decodeOrderedKey(sortedKeys[sortedKeysOffset + begin + upper]);
var cumulative = 0u;
var terrainMedian = 0.0;
for (var subbin = 0u; subbin < SUBBINS; subbin++) {
  let next = cumulative + terrainHistogram[terrainHistogramOffset + index * SUBBINS + subbin];
  terrainMedian += f32(subbin) * (f32(cumulative <= lower && lower < next) +
                                  f32(cumulative <= upper && upper < next));
  cumulative = next;
}
let terrainBounds = terrainLogBounds();
rawKnots[rawBase] = left + 0.5 * (right - left);
rawKnots[rawBase + 1u] = terrainBounds.x + (terrainBounds.y - terrainBounds.x) *
  ((0.5 * terrainMedian + 0.5) / f32(SUBBINS));
`;

// The packed state stores one-based previous bin, next bin (MISSING when absent), and ordered log max.
export const INITIAL_KNOT_DECLARATIONS = ANCHOR_NUMERICS + GET_ORDERED_KEY_WGSL;
export const INITIAL_KNOT_SCAN = /* wgsl */ `
let knot = rawKnotsOffset + 2u * index;
let valid = isFiniteValue(rawKnots[knot]);
let destination = scanOutputOffset + 3u * index;
scanOutput[destination] = select(0u, index + 1u, valid);
scanOutput[destination + 1u] = select(MISSING, index, valid);
scanOutput[destination + 2u] = select(0u, getOrderedKey(rawKnots[knot + 1u]), valid);
`;

export const KNOT_SCAN_DECLARATIONS = FIT_SHAPE + 'override DISTANCE: u32;';
export const SCAN_KNOTS = /* wgsl */ `
let source = scanInputOffset + 3u * index;
var previous = scanInput[source];
var next = scanInput[source + 1u];
var maximum = scanInput[source + 2u];
if (index >= DISTANCE) {
  let left = source - 3u * DISTANCE;
  previous = max(previous, scanInput[left]);
  maximum = max(maximum, scanInput[left + 2u]);
}
if (DISTANCE < BIN_COUNT - index) {
  let right = source + 3u * DISTANCE;
  next = min(next, scanInput[right + 1u]);
}
let destination = scanOutputOffset + 3u * index;
scanOutput[destination] = previous;
scanOutput[destination + 1u] = next;
scanOutput[destination + 2u] = maximum;
`;

export const CURVE_DECLARATIONS = ANCHOR_NUMERICS + DECODE_ORDERED_KEY_WGSL;
export const PUBLISH_CURVE = /* wgsl */ `
let predicted = rawKnots[rawKnotsOffset + 2u * index];
curve[curveOffset + 2u * index] = predicted;
curve[curveOffset + 2u * index + 1u] = select(
  getNaN(), decodeOrderedKey(scanInput[scanInputOffset + 3u * index + 2u]), isFiniteValue(predicted)
);
`;

export const KNOT_STATUS_DECLARATIONS = FIT_SHAPE;
export const PUBLISH_FIT_STATUS = /* wgsl */ `
let usable = u32(scanInput[scanInputOffset + 3u * (BIN_COUNT - 1u)] != 0u);
complete[completeOffset] = usable;
approximation[approximationOffset] = usable;
`;

export const SEED_DECLARATIONS = /* wgsl */ `
${BIN_LOOKUP}

fn getKnot(bin: u32) -> vec2f {
  let base = curveOffset + 2u * bin;
  return vec2f(curve[base], curve[base + 1u]);
}

fn evaluateLogCurve(predicted: f32) -> f32 {
  if (!isFiniteValue(predicted)) { return getNaN(); }
  let bin = quantileBin(predicted);
  let knot = getKnot(bin);
  var previousWord = scanInput[scanInputOffset + 3u * bin];
  var next = scanInput[scanInputOffset + 3u * bin + 1u];
  if (isFiniteValue(knot.x)) {
    if (predicted == knot.x) { return knot.y; }
    if (predicted >= knot.x) {
      next = MISSING;
      if (bin + 1u < BIN_COUNT) { next = scanInput[scanInputOffset + 3u * (bin + 1u) + 1u]; }
    } else {
      previousWord = 0u;
      if (bin > 0u) { previousWord = scanInput[scanInputOffset + 3u * (bin - 1u)]; }
    }
  }
  if (previousWord == 0u && next == MISSING) { return getNaN(); }
  if (previousWord == 0u) {
    let first = getKnot(next);
    let endRatio = first.y - first.x;
    let metricNear = ${getWGSLFloatLiteral(Math.log(METRIC_NEAR_RANGE))};
    if (first.x > metricNear && endRatio > 0.0) {
      let weight = clamp((predicted - metricNear) / (first.x - metricNear), 0.0, 1.0);
      return predicted + weight * endRatio;
    }
    return predicted + endRatio;
  }
  let left = getKnot(previousWord - 1u);
  if (next == MISSING) { return predicted + (left.y - left.x); }
  let right = getKnot(next);
  return left.y + (right.y - left.y) * clamp((predicted - left.x) / (right.x - left.x), 0.0, 1.0);
}
`;

export const SEED_CORRECTION = /* wgsl */ `
let base = preparedOffset + 4u * index;
let predicted = prepared[base];
let terrain = prepared[base + 1u];
let correctedFromCurve = evaluateLogCurve(predicted);
let residual = terrain - correctedFromCurve;
let cutoff = parameter(${ANCHOR_PARAMETER.maximumCorrectionLogResidual}u);
let seed = isFitSample(predicted, terrain, u32(prepared[base + 2u])) &&
  isFiniteValue(residual) && (cutoff < 0.0 || abs(residual) <= cutoff);
curveByPixel[curveByPixelOffset + index] = correctedFromCurve;
numerator[numeratorOffset + index] = select(0.0, residual, seed);
denominator[denominatorOffset + index] = f32(seed);
`;
