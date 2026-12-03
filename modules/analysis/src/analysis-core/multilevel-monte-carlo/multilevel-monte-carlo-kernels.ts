// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {COUNTER_RANDOM_STREAM_WGSL} from '../counter-random-stream/counter-random-stream-kernels';
import {ADDITION_ROUNDING_ERROR_WGSL} from '../kernels/addition-rounding-error-wgsl';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../kernels/wgsl-common';
import {getWGSLFloatLiteral} from '../kernels/wgsl-kernel-nodes';
import {
  MAXIMUM_MULTILEVEL_MONTE_CARLO_COST,
  MAXIMUM_MULTILEVEL_MONTE_CARLO_MSE,
  MAXIMUM_MULTILEVEL_MONTE_CARLO_SCENARIO_OFFSET,
  MINIMUM_MULTILEVEL_MONTE_CARLO_COST,
  MINIMUM_MULTILEVEL_MONTE_CARLO_MSE,
  MONTE_CARLO_PARAMETER_WORD,
  MULTILEVEL_MONTE_CARLO_WORKGROUP_SIZE
} from './multilevel-monte-carlo-parameters';

// Two counts, two mean components, and four centered moment fields. The workgroup struct
// places the vec2 at byte 8, giving the same 32-byte stride as the packed storage rows.
export const MOMENT_WORD_COUNT = 8;
export const SUMMARY_WORD_COUNT = 7;
const WORKGROUP_SIZE = MULTILEVEL_MONTE_CARLO_WORKGROUP_SIZE;

export const MONTE_CARLO_FLOAT_WGSL = GET_NAN_WGSL + IS_FINITE_VALUE_WGSL;

export const MONTE_CARLO_SETTINGS_WGSL = /* wgsl */ `
override CONTROL_VARIATE: u32;

fn readSetting(word: u32) -> f32 {
  return bitcast<f32>(settings[settingsOffset + word]);
}

fn termCost(term: u32) -> f32 {
  if (CONTROL_VARIATE == 1u) {
    return readSetting(${MONTE_CARLO_PARAMETER_WORD.costs}u) +
      readSetting(${MONTE_CARLO_PARAMETER_WORD.costs + 1}u);
  }
  var result = readSetting(${MONTE_CARLO_PARAMETER_WORD.costs}u + term);
  if (term > 0u) {
    result += readSetting(${MONTE_CARLO_PARAMETER_WORD.costs - 1}u + term);
  }
  return result;
}
`;

export const PREPARE_PILOT_WGSL = /* wgsl */ `
  let goal = readSetting(${MONTE_CARLO_PARAMETER_WORD.targetMSE}u);
  var valid = isFiniteValue(goal) &&
    goal >= ${getWGSLFloatLiteral(MINIMUM_MULTILEVEL_MONTE_CARLO_MSE)} &&
    goal <= ${getWGSLFloatLiteral(MAXIMUM_MULTILEVEL_MONTE_CARLO_MSE)} &&
    settings[settingsOffset + ${MONTE_CARLO_PARAMETER_WORD.scenarioOffset}u] <= ${MAXIMUM_MULTILEVEL_MONTE_CARLO_SCENARIO_OFFSET}u;
  if (CONTROL_VARIATE == 1u) {
    valid = valid && isFiniteValue(readSetting(${MONTE_CARLO_PARAMETER_WORD.coarseMean}u));
  }
  // This walks the small (at most eight) fidelity hierarchy, once per submission.
  for (var level = 0u; level < LEVEL_COUNT; level++) {
    let cost = readSetting(${MONTE_CARLO_PARAMETER_WORD.costs}u + level);
    valid = valid && isFiniteValue(cost) &&
      cost >= ${getWGSLFloatLiteral(MINIMUM_MULTILEVEL_MONTE_CARLO_COST)} &&
      cost <= ${getWGSLFloatLiteral(MAXIMUM_MULTILEVEL_MONTE_CARLO_COST)};
  }
  activeCounts[activeCountsOffset + index] = select(0u, PILOT_SAMPLE_COUNT, valid);
  if (index == 0u) {
    coefficientValue[coefficientValueOffset] = 0.0;
  }
`;

const MONTE_CARLO_MEAN_WGSL =
  ADDITION_ROUNDING_ERROR_WGSL +
  /* wgsl */ `
// The two components retain the subtraction's low bits through the parallel mean tree.
// Use the integer-significand rounding error so reassociation cannot erase that component.
fn addMonteCarloMeans(first: vec2<f32>, second: vec2<f32>) -> vec2<f32> {
  let leading = first.x + second.x;
  let remainder = getAdditionRoundingError(first.x, second.x, leading) + (first.y + second.y);
  let normalized = leading + remainder;
  return vec2<f32>(normalized, getAdditionRoundingError(leading, remainder, normalized));
}
`;

const MOMENT_WGSL = /* wgsl */ `
const MOMENT_WORD_COUNT: u32 = ${MOMENT_WORD_COUNT}u;

struct MonteCarloMoments {
  count: u32,
  invalidCount: u32,
  mean: vec2<f32>,
  variance: f32,
  controlMean: f32,
  controlVariance: f32,
  covariance: f32,
}

fn emptyMoments() -> MonteCarloMoments {
  return MonteCarloMoments(0u, 0u, vec2<f32>(0.0), 0.0, 0.0, 0.0, 0.0);
}

fn sampleVariance(moment: MonteCarloMoments) -> f32 {
  return moment.variance * (f32(moment.count) / f32(moment.count - 1u));
}

fn hasUsableMoments(moment: MonteCarloMoments, expectedCount: u32) -> bool {
  return expectedCount >= 2u && moment.count == expectedCount &&
    moment.invalidCount == 0u && isFiniteValue(moment.mean.x) &&
    isFiniteValue(moment.mean.y) && isFiniteValue(moment.variance);
}
`;

function getMomentReadWGSL(binding: string, functionName: string): string {
  return /* wgsl */ `
fn ${functionName}(row: u32) -> MonteCarloMoments {
  let word = ${binding}Offset + row * MOMENT_WORD_COUNT;
  return MonteCarloMoments(
    u32(${binding}[word]), u32(${binding}[word + 1u]),
    vec2<f32>(${binding}[word + 2u], ${binding}[word + 3u]),
    ${binding}[word + 4u], ${binding}[word + 5u],
    ${binding}[word + 6u], ${binding}[word + 7u]
  );
}
`;
}

const WORKGROUP_MOMENT_WGSL = /* wgsl */ `
var<workgroup> monteCarloTree: array<MonteCarloMoments, ${WORKGROUP_SIZE}>;

// Parallel centered moments, normalized by count to avoid the range of a raw second moment sum.
fn mergeMoments(left: MonteCarloMoments, right: MonteCarloMoments) -> MonteCarloMoments {
  let invalidCount = left.invalidCount + right.invalidCount;
  if (left.count == 0u) {
    var result = right;
    result.invalidCount = invalidCount;
    return result;
  }
  if (right.count == 0u) {
    var result = left;
    result.invalidCount = invalidCount;
    return result;
  }
  let count = left.count + right.count;
  let leftWeight = f32(left.count) / f32(count);
  let rightWeight = f32(right.count) / f32(count);
  let meanDifference = addMonteCarloMeans(right.mean, -left.mean);
  let difference = meanDifference.x + meanDifference.y;
  let controlDifference = right.controlMean - left.controlMean;
  let leftShift = difference * leftWeight;
  let rightShift = difference * rightWeight;
  let leftControlShift = controlDifference * leftWeight;
  let rightControlShift = controlDifference * rightWeight;
  return MonteCarloMoments(
    count,
    invalidCount,
    addMonteCarloMeans(left.mean, meanDifference * rightWeight),
    left.variance * leftWeight + right.variance * rightWeight + leftShift * rightShift,
    left.controlMean + rightControlShift,
    left.controlVariance * leftWeight + right.controlVariance * rightWeight +
      leftControlShift * rightControlShift,
    left.covariance * leftWeight + right.covariance * rightWeight +
      leftShift * rightControlShift
  );
}

fn reduceWorkgroup(lane: u32, value: MonteCarloMoments) {
  monteCarloTree[lane] = value;
  workgroupBarrier();
  // Exactly six fixed strides. Inactive lanes contribute the empty moment and reach every barrier.
  for (var stride = ${WORKGROUP_SIZE / 2}u; stride > 0u; stride >>= 1u) {
    if (lane < stride) {
      monteCarloTree[lane] = mergeMoments(monteCarloTree[lane], monteCarloTree[lane + stride]);
    }
    workgroupBarrier();
  }
}

fn writePartial(row: u32, moment: MonteCarloMoments) {
  let word = partialsOffset + row * MOMENT_WORD_COUNT;
  partials[word] = f32(moment.count);
  partials[word + 1u] = f32(moment.invalidCount);
  partials[word + 2u] = moment.mean.x;
  partials[word + 3u] = moment.mean.y;
  partials[word + 4u] = moment.variance;
  partials[word + 5u] = moment.controlMean;
  partials[word + 6u] = moment.controlVariance;
  partials[word + 7u] = moment.covariance;
}
`;

export const PILOT_MOMENT_READ_WGSL =
  MOMENT_WGSL + getMomentReadWGSL('pilotMoments', 'readPilotMoment');
export const FINAL_MOMENT_READ_WGSL =
  MOMENT_WGSL + getMomentReadWGSL('finalMoments', 'readFinalMoment');
export const SUMMARY_MOMENT_READS_WGSL =
  MONTE_CARLO_MEAN_WGSL +
  PILOT_MOMENT_READ_WGSL +
  getMomentReadWGSL('finalMoments', 'readFinalMoment');
export const CONTROL_FIT_READ_WGSL = getMomentReadWGSL('fitMoments', 'readControlFitMoment');
export const CONTROL_FIT_MOMENT_READ_WGSL = MOMENT_WGSL + CONTROL_FIT_READ_WGSL;

export const FIT_CONTROL_WGSL = /* wgsl */ `
  let moments = readControlFitMoment(0u);
  var coefficient = getNaN();
  if (hasUsableMoments(moments, FIT_SAMPLE_COUNT) &&
      isFiniteValue(moments.controlVariance) && isFiniteValue(moments.covariance)) {
    coefficient = 0.0;
    if (moments.controlVariance > 0.0) {
      coefficient = moments.covariance / moments.controlVariance;
    }
  }
  coefficientValue[coefficientValueOffset] = coefficient;
`;

export function getSampleDeclarationsWGSL(
  modelWGSL: string,
  modelParameterCount: number,
  adjustControl: boolean
): string {
  return (
    MONTE_CARLO_FLOAT_WGSL +
    MOMENT_WGSL +
    MONTE_CARLO_MEAN_WGSL +
    WORKGROUP_MOMENT_WGSL +
    COUNTER_RANDOM_STREAM_WGSL +
    /* wgsl */ `
override TERM: u32;
override PHASE: u32;
override FIRST_PATH: u32;
override CONTROL_VARIATE: u32;
override DESTINATION_ROW: u32;

struct MultilevelMonteCarloKey {
  seed: u32,
  scenario: u32,
  sampleIndex: u32,
}

// A matching (step, draw) denotes the same random source in both members of a pair.
fn multilevelMonteCarloRandomKey(key: MultilevelMonteCarloKey, step: u32, draw: u32) -> CounterRandomKey {
  return CounterRandomKey(key.seed, key.scenario, key.sampleIndex, step, draw);
}

fn readMultilevelMonteCarloModelParameter(parameterIndex: u32) -> f32 {
  ${
    modelParameterCount > 0
      ? `if (parameterIndex < ${modelParameterCount}u) {
    return modelParameters[modelParametersOffset + parameterIndex];
  }`
      : ''
  }
  return getNaN();
}

${modelWGSL}

fn evaluatePath(sampleIndex: u32) -> MonteCarloMoments {
  let key = MultilevelMonteCarloKey(
    settings[settingsOffset + ${MONTE_CARLO_PARAMETER_WORD.seed}u],
    settings[settingsOffset + ${MONTE_CARLO_PARAMETER_WORD.scenarioOffset}u] + TERM * 2u + PHASE,
    sampleIndex
  );
  var value = 0.0;
  var coarse = 0.0;
  if (CONTROL_VARIATE == 1u) {
    value = evaluateMonteCarloModel(1u, key);
    coarse = evaluateMonteCarloModel(0u, key);
  } else {
    // Keep the predecessor calculation at runtime, including when TERM specializes to zero.
    var level = TERM;
    value = evaluateMonteCarloModel(level, key);
    if (level > 0u) {
      coarse = evaluateMonteCarloModel(level - 1u, key);
    }
  }
  if (!isFiniteValue(value) || !isFiniteValue(coarse)) {
    var rejected = emptyMoments();
    rejected.invalidCount = 1u;
    return rejected;
  }
  var mean = vec2<f32>(value, 0.0);
  if (CONTROL_VARIATE == 0u) {
    mean = addMonteCarloMeans(mean, vec2<f32>(-coarse, 0.0));
    coarse = 0.0;
  }${
    adjustControl
      ? ` else {
    let coefficient = coefficientValue[coefficientValueOffset];
    // Still evaluate the full pilot when fitting failed, so attempted cost and bad paths are counted.
    if (isFiniteValue(coefficient) && coefficient != 0.0) {
      let coarseMean = bitcast<f32>(settings[settingsOffset + ${MONTE_CARLO_PARAMETER_WORD.coarseMean}u]);
      let adjustment = coefficient * (coarse - coarseMean);
      mean = addMonteCarloMeans(mean, vec2<f32>(-adjustment, 0.0));
    }
    coarse = 0.0;
  }`
      : ''
  }
  if (!isFiniteValue(mean.x) || !isFiniteValue(mean.y)) {
    var rejected = emptyMoments();
    rejected.invalidCount = 1u;
    return rejected;
  }
  return MonteCarloMoments(1u, 0u, mean, 0.0, coarse, 0.0, 0.0);
}
`
  );
}

export function getSampleBodyWGSL(pilot: boolean): string {
  return /* wgsl */ `
  let pathCount = min(activeCounts[activeCountsOffset + TERM], INVOCATION_COUNT);
  var moment = emptyMoments();
  if (index < pathCount) {
    moment = evaluatePath(FIRST_PATH + index);
  }
  reduceWorkgroup(localInvocationIndex, moment);
  // The fixed pilot pass publishes an empty row even when settings fail validation.
  let groupCount = (${pilot ? 'INVOCATION_COUNT' : 'pathCount'} + ${WORKGROUP_SIZE - 1}u) / ${WORKGROUP_SIZE}u;
  if (localInvocationIndex == 0u && workgroupIndex < groupCount) {
    writePartial(DESTINATION_ROW + workgroupIndex, monteCarloTree[0]);
  }
`;
}

export const FOLD_DECLARATIONS_WGSL =
  MONTE_CARLO_FLOAT_WGSL +
  MOMENT_WGSL +
  MONTE_CARLO_MEAN_WGSL +
  getMomentReadWGSL('previousPartials', 'readPartial') +
  WORKGROUP_MOMENT_WGSL +
  /* wgsl */ `
override TERM: u32;
override PATH_CAPACITY: u32;
override PATHS_PER_PARTIAL: u32;
override DESTINATION_ROW: u32;
`;

export const FOLD_BODY_WGSL = /* wgsl */ `
  let pathCount = min(activeCounts[activeCountsOffset + TERM], PATH_CAPACITY);
  let writtenPartials = (pathCount + PATHS_PER_PARTIAL - 1u) / PATHS_PER_PARTIAL;
  var moment = emptyMoments();
  if (index < min(writtenPartials, INVOCATION_COUNT)) {
    moment = readPartial(index);
  }
  reduceWorkgroup(localInvocationIndex, moment);
  let groupCount = (INVOCATION_COUNT + ${WORKGROUP_SIZE - 1}u) / ${WORKGROUP_SIZE}u;
  if (localInvocationIndex == 0u && workgroupIndex < groupCount) {
    writePartial(DESTINATION_ROW + workgroupIndex, monteCarloTree[0]);
  }
`;

export const ALLOCATION_WGSL = /* wgsl */ `
  let pilotCount = min(pilotCounts[pilotCountsOffset], VALIDATION_SAMPLE_COUNT);
  let coefficient = coefficientValue[coefficientValueOffset];
  var valid = pilotCount > 0u;
  for (var term = 0u; term < TERM_COUNT; term++) {
    let moments = readPilotMoment(term);
    var variance = getNaN();
    if (hasUsableMoments(moments, pilotCount) && isFiniteValue(coefficient)) {
      variance = sampleVariance(moments);
      if (!isFiniteValue(variance)) { variance = getNaN(); }
    }
    valid = valid && isFiniteValue(variance);
    allocation[allocationOffset + 1u + term] = variance;
    productionCounts[productionCountsOffset + term] = 0u;
  }
  allocation[allocationOffset] = coefficient;
  if (!valid) {
    if (CONTROL_VARIATE == 1u) {
      allocation[allocationOffset] = getNaN();
    }
    return;
  }

  // Walk the breakpoints of clamp(scale * sqrt(V / C), 2, cap). Between breakpoints
  // each bounded term contributes a constant and each interior term contributes sqrt(V*C)/scale.
  // There are at most two breakpoints per term. Solve the continuous budget before rounding up.
  let goal = readSetting(${MONTE_CARLO_PARAMETER_WORD.targetMSE}u);
  let cap = f32(MAXIMUM_SAMPLE_COUNT);
  var scale = 0.0;
  for (var interval = 0u; interval <= 2u * TERM_COUNT; interval++) {
    var fixedMSE = 0.0;
    var freeWeight = 0.0;
    var nextScale = 0.0;
    for (var term = 0u; term < TERM_COUNT; term++) {
      let variance = allocation[allocationOffset + 1u + term];
      if (variance == 0.0) { continue; }
      let cost = termCost(term);
      let ratio = sqrt(variance) / sqrt(cost);
      let minimumScale = 2.0 / ratio;
      let maximumScale = cap / ratio;
      var breakpoint = 0.0;
      if (scale < minimumScale) {
        fixedMSE += variance * 0.5;
        breakpoint = minimumScale;
      } else if (scale < maximumScale) {
        freeWeight += sqrt(variance) * sqrt(cost);
        breakpoint = maximumScale;
      } else {
        fixedMSE += variance / cap;
      }
      if (breakpoint > 0.0 && (nextScale == 0.0 || breakpoint < nextScale)) {
        nextScale = breakpoint;
      }
    }
    if (nextScale == 0.0 || (freeWeight == 0.0 && fixedMSE <= goal)) { break; }
    if (goal > fixedMSE && freeWeight > 0.0) {
      let candidate = freeWeight / (goal - fixedMSE);
      if (candidate <= nextScale) {
        scale = max(scale, candidate);
        break;
      }
    }
    scale = nextScale;
  }

  for (var term = 0u; term < TERM_COUNT; term++) {
    let variance = allocation[allocationOffset + 1u + term];
    var count = 2u;
    if (variance > 0.0) {
      let ratio = sqrt(variance) / sqrt(termCost(term));
      if (scale >= cap / ratio) {
        count = MAXIMUM_SAMPLE_COUNT;
      } else if (scale > 2.0 / ratio) {
        count = u32(clamp(ceil(scale * ratio), 2.0, cap));
      }
    }
    productionCounts[productionCountsOffset + term] = count;
  }
`;

export const PUBLISH_TERMS_WGSL = /* wgsl */ `
  let count = productionCounts[productionCountsOffset + index];
  var mean = getNaN();
  var variance = getNaN();
  if (count > 0u) {
    let moments = readFinalMoment(index);
    if (hasUsableMoments(moments, count)) {
      let estimate = sampleVariance(moments);
      if (isFiniteValue(estimate)) {
        mean = moments.mean.x + moments.mean.y;
        variance = estimate;
      }
    }
  }
  meanOutput[meanOutputOffset + index] = mean;
  varianceOutput[varianceOutputOffset + index] = variance;
  pilotVarianceOutput[pilotVarianceOutputOffset + index] = allocation[allocationOffset + 1u + index];
  countOutput[countOutputOffset + index] = count;
`;

export function getSummarizeWGSL(hasControlFit: boolean): string {
  return /* wgsl */ `
  let pilotCount = pilotCounts[pilotCountsOffset];
  var valid = pilotCount > 0u;
  var invalidCount = ${hasControlFit ? 'readControlFitMoment(0u).invalidCount' : '0u'};
  var totalMean = vec2<f32>(0.0);
  var estimatedMSE = 0.0;
  var estimatedCost = 0.0;
  for (var term = 0u; term < TERM_COUNT; term++) {
    let count = productionCounts[productionCountsOffset + term];
    invalidCount += readPilotMoment(term).invalidCount;
    if (pilotCount > 0u) {
      estimatedCost += f32(pilotCount + count) * termCost(term);
    }
    if (count == 0u) {
      valid = false;
      continue;
    }
    let moment = readFinalMoment(term);
    invalidCount += moment.invalidCount;
    if (hasUsableMoments(moment, count)) {
      let variance = sampleVariance(moment);
      valid = valid && isFiniteValue(variance);
      totalMean = addMonteCarloMeans(totalMean, moment.mean);
      estimatedMSE += variance / f32(count);
    } else {
      valid = false;
    }
  }
  let estimate = totalMean.x + totalMean.y;
  valid = valid && isFiniteValue(estimate) && isFiniteValue(estimatedMSE);
  summary[summaryOffset] = bitcast<u32>(select(getNaN(), estimate, valid));
  summary[summaryOffset + 1u] = bitcast<u32>(select(getNaN(), estimatedMSE, valid));
  summary[summaryOffset + 2u] = bitcast<u32>(select(getNaN(), estimatedCost, pilotCount > 0u));
  summary[summaryOffset + 3u] = bitcast<u32>(allocation[allocationOffset]);
  summary[summaryOffset + 4u] = select(0u, 1u, valid);
  summary[summaryOffset + 5u] = invalidCount;
  summary[summaryOffset + 6u] = select(0u, 1u, valid);
`;
}

export const PUBLISH_SUMMARY_WGSL = /* wgsl */ `
  estimateOutput[estimateOutputOffset] = bitcast<f32>(summary[summaryOffset]);
  mseOutput[mseOutputOffset] = bitcast<f32>(summary[summaryOffset + 1u]);
  costOutput[costOutputOffset] = bitcast<f32>(summary[summaryOffset + 2u]);
  coefficientOutput[coefficientOutputOffset] = bitcast<f32>(summary[summaryOffset + 3u]);
  validityOutput[validityOutputOffset] = summary[summaryOffset + 4u];
  invalidCountOutput[invalidCountOutputOffset] = summary[summaryOffset + 5u];
  approximationOutput[approximationOutputOffset] = summary[summaryOffset + 6u];
`;
