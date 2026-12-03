// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  MAXIMUM_CHANGE_DISTANCE,
  SHAPE_THRESHOLD_INDEX,
  SHIFT_THRESHOLD_INDEX
} from './prediction-reconciliation-parameters';
import {
  GPU_PREDICTION_RECONCILIATION_CHANGE,
  GPU_PREDICTION_RECONCILIATION_NO_ROW
} from './prediction-reconciliation-types';

export const RECONCILIATION_FEATURE_WORDS = 8;
export const RECONCILIATION_COUNT_WORDS = 5;
export const PREDICTION_LIVE_COUNT_WORD = 3;

export const RECONCILIATION_COMMON_WGSL = /* wgsl */ `
const NO_ROW: u32 = ${GPU_PREDICTION_RECONCILIATION_NO_ROW}u;
const MISSING: u32 = ${GPU_PREDICTION_RECONCILIATION_CHANGE.missing}u;
const EXTRA: u32 = ${GPU_PREDICTION_RECONCILIATION_CHANGE.extra}u;
const SHIFTED: u32 = ${GPU_PREDICTION_RECONCILIATION_CHANGE.shifted}u;
const RESHAPED: u32 = ${GPU_PREDICTION_RECONCILIATION_CHANGE.reshaped}u;
const RECORD_WORDS: u32 = ${RECONCILIATION_FEATURE_WORDS}u;
const COUNT_WORDS: u32 = ${RECONCILIATION_COUNT_WORDS}u;
const GLOBAL_VALID: u32 = 0u;
const ZONES_VALID: u32 = 1u;
const INPUT_INCOMPLETE: u32 = 2u;
const NAN_BITS: u32 = 0x7fc00000u;
`;

export function getReconciliationLivePredictionWGSL(predictionCapacity: number): string {
  return /* wgsl */ `
const PREDICTION_LIVE_COUNT: u32 = ${PREDICTION_LIVE_COUNT_WORD}u;
fn isInactivePrediction(row: u32) -> bool {
  return row < ${predictionCapacity}u && row >= control[controlOffset + PREDICTION_LIVE_COUNT];
}
`;
}

export const RECONCILIATION_THRESHOLDS_WGSL = /* wgsl */ `
fn shiftThreshold() -> f32 { return parameters[parametersOffset + ${SHIFT_THRESHOLD_INDEX}u]; }
fn shapeThreshold() -> f32 { return parameters[parametersOffset + ${SHAPE_THRESHOLD_INDEX}u]; }
`;

export const RECONCILIATION_PARAMETER_CHECK_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${RECONCILIATION_THRESHOLDS_WGSL}
fn validChangeThreshold(value: f32) -> bool {
  return isFiniteValue(value) && value >= 0.0 &&
    value <= ${getWGSLFloatLiteral(Math.fround(MAXIMUM_CHANGE_DISTANCE))};
}
`;

export const RECONCILIATION_CLASSIFICATION_WGSL = /* wgsl */ `
fn writeResultWords(row: u32, opposite: u32, flags: u32, zone: u32, metrics: vec3u, deviation: vec2u) {
  let address = recordsOffset + row * RECORD_WORDS;
  records[address] = opposite;
  records[address + 1u] = flags;
  records[address + 2u] = zone;
  records[address + 3u] = metrics.x;
  records[address + 4u] = metrics.y;
  records[address + 5u] = metrics.z;
  records[address + 6u] = deviation.x;
  records[address + 7u] = deviation.y;
}
fn writeResult(row: u32, opposite: u32, flags: u32, zone: u32, metrics: vec3f, deviation: vec2f) {
  writeResultWords(row, opposite, flags, zone, bitcast<vec3u>(metrics), bitcast<vec2u>(deviation));
}
fn footprintMetrics(pair: u32, predictionRow: u32, referenceRow: u32, nan: f32) -> vec3f {
  let address = scoresOffset + pair * 3u;
  let quality = clamp(scores[address], 0.0, 1.0);
  let relativeArea = scores[address + 1u];
  // With r = smaller/larger and J = intersection/union, solve
  // intersection/larger = J * (1 + r) / (1 + J). Divide J by r first for the smaller footprint.
  let scale = (1.0 + relativeArea) / (1.0 + quality);
  let larger = clamp(quality * scale, 0.0, 1.0);
  var smaller = nan;
  if (bitcast<u32>(relativeArea) >= 0x00800000u) {
    smaller = clamp((quality / relativeArea) * scale, 0.0, 1.0);
  }
  let referenceIsLarger = areas[areasOffset + referenceRow] >= areas[areasOffset + predictionRow];
  return vec3f(select(smaller, larger, referenceIsLarger), select(larger, smaller, referenceIsLarger), quality);
}
`;

export function getReconciliationClassifyWGSL(residentCount: boolean): string {
  return /* wgsl */ `
  ${
    residentCount
      ? `if (isInactivePrediction(index)) {
    writeResultWords(index, NO_ROW, NO_ROW, NO_ROW, vec3u(NAN_BITS), vec2u(NAN_BITS));
    return;
  }
  `
      : ''
  }let nan = bitcast<f32>(NAN_BITS | (index & 0u));
  if (control[controlOffset + GLOBAL_VALID] == 0u) {
    writeResult(index, NO_ROW, NO_ROW, NO_ROW, vec3f(nan), vec2f(nan));
    return;
  }
  let isPrediction = index < PREDICTION_COUNT;
  let pair = pairRows[pairRowsOffset + index * 2u];
  let opposite = pairRows[pairRowsOffset + index * 2u + 1u];
  if (pair == NO_ROW) {
    let metrics = select(vec3f(0.0, nan, 0.0), vec3f(nan, 0.0, 0.0), isPrediction);
    writeResult(index, NO_ROW, select(MISSING, EXTRA, isPrediction), zoneForRow(index), metrics, vec2f(nan));
    return;
  }
  let address = pairDistancesOffset + pair * 4u;
  let deviation = vec2f(pairDistances[address + 1u], pairDistances[address + 3u]);
  let flags = select(0u, SHIFTED, deviation.x > shiftThreshold()) |
    select(0u, RESHAPED, deviation.y > shapeThreshold());
  let predictionRow = select(opposite, index, isPrediction);
  let referenceRow = select(index, PREDICTION_COUNT + opposite, isPrediction);
  writeResult(index, opposite, flags, zoneForRow(referenceRow),
    footprintMetrics(pair, predictionRow, referenceRow, nan), deviation);
`;
}

export const RECONCILIATION_KEYS_WGSL = /* wgsl */ `
fn writeKeys(address: u32, bucket: u32, event: u32, flags: u32) {
  let firstKey = bucket * COUNT_WORDS;
  keys[address] = firstKey + event;
  keys[address + 1u] = select(NO_ROW, firstKey + 3u, (flags & SHIFTED) != 0u);
  keys[address + 2u] = select(NO_ROW, firstKey + 4u, (flags & RESHAPED) != 0u);
}
fn clearKeys(address: u32) {
  keys[address] = NO_ROW;
  keys[address + 1u] = NO_ROW;
  keys[address + 2u] = NO_ROW;
}
`;

export const RECONCILIATION_SUMMARY_WGSL = /* wgsl */ `
fn ratio(numerator: u32, denominator: u32, nan: f32) -> f32 {
  if (denominator == 0u) { return nan; }
  return f32(numerator) / f32(denominator);
}
`;

export function getReconciliationPublishFeatureWGSL(residentCount: boolean): string {
  const globalValidity = 'control[controlOffset + GLOBAL_VALID]';
  const validity = residentCount
    ? `select(${globalValidity}, 0u, isInactivePrediction(index))`
    : globalValidity;
  const resultWord = (word: number) => {
    const value = `records[address + ${word}u]`;
    return residentCount ? value : `bitcast<f32>(${value})`;
  };
  return /* wgsl */ `
  let address = recordsOffset + (ROW_BASE + index) * RECORD_WORDS;
  matchRows[matchRowsOffset + index] = records[address];
  changeFlags[changeFlagsOffset + index] = records[address + 1u];
  zoneRows[zoneRowsOffset + index] = records[address + 2u];
  metrics[metricsOffset + index * 3u] = ${resultWord(3)};
  metrics[metricsOffset + index * 3u + 1u] = ${resultWord(4)};
  metrics[metricsOffset + index * 3u + 2u] = ${resultWord(5)};
  distances[distancesOffset + index * 2u] = ${resultWord(6)};
  distances[distancesOffset + index * 2u + 1u] = ${resultWord(7)};
  validity[validityOffset + index] = ${validity};
`;
}

export function getReconciliationPublishSummaryWGSL(zoned: boolean): string {
  return /* wgsl */ `
  let address = countTableOffset + (BUCKET_BASE + index) * COUNT_WORDS;
  let matched = countTable[address];
  let missing = countTable[address + 1u];
  let extra = countTable[address + 2u];
  counts[countsOffset + index * 3u] = matched;
  counts[countsOffset + index * 3u + 1u] = missing;
  counts[countsOffset + index * 3u + 2u] = extra;
  changeCounts[changeCountsOffset + index * 2u] = countTable[address + 3u];
  changeCounts[changeCountsOffset + index * 2u + 1u] = countTable[address + 4u];
  let nan = bitcast<f32>(NAN_BITS | (index & 0u));
  metrics[metricsOffset + index * 3u] = ratio(matched, matched + missing, nan);
  metrics[metricsOffset + index * 3u + 1u] = ratio(matched, matched + extra, nan);
  metrics[metricsOffset + index * 3u + 2u] = ratio(matched, matched + missing + extra, nan);
  validity[validityOffset + index] = control[controlOffset + ${zoned ? 'ZONES_VALID' : 'GLOBAL_VALID'}];
`;
}
