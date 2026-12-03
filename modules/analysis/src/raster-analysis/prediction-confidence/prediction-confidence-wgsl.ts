// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import {RASTER_FINITE_WGSL} from '../remote-sensing/raster-kernel-utils';
import {PROBABILITY_SUM_TOLERANCE} from './prediction-confidence-parameters';

const CONFIDENCE_COMPENSATION_WGSL = `${ADDITION_ROUNDING_ERROR_WGSL}
fn addConfidenceTerm(total: vec2f, term: f32) -> vec2f {
  let rounded = total.x + term;
  let correction = total.y + getAdditionRoundingError(total.x, term, rounded);
  let normalized = rounded + correction;
  return vec2f(normalized, getAdditionRoundingError(rounded, correction, normalized));
}`;

/**
 * Shared surface and temperature model with one contiguous raster plane per (member, class).
 * The mask decoder opts into retaining logit tail residuals for confidence thresholding.
 */
export function getConfidenceModelWGSL(
  cellCount: number,
  classCount: number,
  memberCount: number,
  logits: boolean,
  {compensateLogitTail = false}: {compensateLogitTail?: boolean} = {}
): string {
  const probabilityToleranceHigh = Math.fround(PROBABILITY_SUM_TOLERANCE);
  const probabilityToleranceLow = PROBABILITY_SUM_TOLERANCE - probabilityToleranceHigh;
  return `${RASTER_FINITE_WGSL}
${CONFIDENCE_COMPENSATION_WGSL}
const CELL_COUNT = ${cellCount}u;
const CLASS_COUNT = ${classCount}u;
const MEMBER_COUNT = ${memberCount}u;
alias ClassValues = array<f32, CLASS_COUNT>;
struct MemberPrediction {
  values: ClassValues,
  winner: u32,
  ${logits ? 'exponentialTail' : 'massResidual'}: f32,
  valid: bool,
}
${
  logits
    ? `
fn scaleLogitForLoss(value: f32) -> f32 {
  // Decrease the biased exponent by six to divide by 64. Use integer arithmetic
  // so a shader compiler cannot move the scaling after an overflowing subtraction.
  let bits = bitcast<u32>(value);
  if ((bits & 0x7f800000u) >= (7u << 23u)) {
    return bitcast<f32>(bits - (6u << 23u));
  }
  // For tiny inputs the multiplication handles rounding into the subnormal range.
  return value * (1.0 / 64.0);
}`
    : ''
}
fn greaterConfidence(first: vec2f, second: vec2f) -> bool {
  return first.x > second.x || (first.x == second.x && first.y > second.y);
}
fn loadMember(cell: u32, member: u32, temperature: f32) -> MemberPrediction {
  var result: MemberPrediction;
  var largest = -3.402823466e38;
  ${logits ? '' : 'var residual = vec2f(-1.0, 0.0);'}
  for (var classIndex = 0u; classIndex < CLASS_COUNT; classIndex++) {
    let value = predictions[predictionsOffset + (member * CLASS_COUNT + classIndex) * CELL_COUNT + cell];
    if (!finite(value)${logits ? '' : ' || value < 0.0 || value > 1.0'}) { return result; }
    result.values[classIndex] = value;
    if (value > largest) {
      largest = value;
      result.winner = classIndex;
    }
    ${logits ? '' : 'residual = addConfidenceTerm(residual, value);'}
  }
  ${
    logits
      ? `let scaledLargest = scaleLogitForLoss(largest);
  ${compensateLogitTail ? 'var tail = vec2f(0.0);\n  ' : ''}for (var classIndex = 0u; classIndex < CLASS_COUNT; classIndex++) {
    let centered = (scaleLogitForLoss(result.values[classIndex]) - scaledLargest) / temperature;
    result.values[classIndex] = centered;
    if (classIndex != result.winner) {
      ${
        compensateLogitTail
          ? `// A tied winner contributes one, which can otherwise round away many small terms.
      tail = addConfidenceTerm(tail, exponentiateLogWeight(centered));`
          : 'result.exponentialTail += exponentiateLogWeight(centered);'
      }
    }
  }${compensateLogitTail ? '\n  result.exponentialTail = tail.x + tail.y;' : ''}`
      : `// The bounded sum already includes -1, so the acceptance test never rounds through one.
  let magnitude = select(residual, -residual, residual.x < 0.0);
  if (greaterConfidence(magnitude, vec2f(${probabilityToleranceHigh}, ${probabilityToleranceLow}))) {
    return result;
  }
  result.massResidual = residual.x + residual.y;`
  }
  result.valid = true;
  return result;
}
fn exponentiateLogWeight(scaledLogWeight: f32) -> f32 {
  // Below -128 the exact exponential rounds to zero in float32.
  return exp(max(scaledLogWeight, -2.0) * 64.0);
}
// Preserve small arguments without rounding through one.
fn logOnePlus(value: f32) -> f32 {
  if (abs(value) > 0.015625) { return log(1.0 + value); }
  return value * (1.0 + value * (-0.5 + value * ((1.0 / 3.0) - 0.25 * value)));
}
fn exponentialDeficit(scaledLogWeight: f32, weight: f32) -> f32 {
  if (scaledLogWeight < -(0.015625 / 64.0)) { return 1.0 - weight; }
  let value = scaledLogWeight * 64.0;
  return -value * (1.0 + value * (0.5 + value * ((1.0 / 6.0) + value * (1.0 / 24.0))));
}
fn memberProbability(value: f32, ${logits ? 'exponentialTail' : 'massResidual'}: f32) -> vec2f {
  ${
    logits
      ? `let weight = exponentiateLogWeight(value);
  // Preserve the normalization deficit when the denominator rounds to one.
  // In this branch the omitted quadratic term is below float32 precision.
  if (exponentialTail <= 1.0 / 16777216.0) {
    return addConfidenceTerm(vec2f(weight, 0.0), -weight * exponentialTail);
  }
  // Near a tie, keep the loss of weight relative to the winner as a separate term.
  if (value >= -(0.0000152587890625 / 64.0)) {
    let peak = 1.0 / (1.0 + exponentialTail);
    return addConfidenceTerm(vec2f(peak, 0.0), -peak * exponentialDeficit(value, weight));
  }
  return vec2f(weight / (1.0 + exponentialTail), 0.0);`
      : `
  // Apply the near-one normalization as a correction to the original probability.
  let correction = -value * (massResidual / (1.0 + massResidual));
  let probability = value + correction;
  return vec2f(probability, getAdditionRoundingError(value, correction, probability));`
  }
}
fn entropyTerm(probability: vec2f) -> f32 {
  // The low term carries the entire logarithm when the high term rounds to one.
  if (probability.x == 1.0) { return -logOnePlus(probability.y); }
  let rounded = probability.x + probability.y;
  if (rounded == 0.0) { return 0.0; }
  if (probability.x >= 0.984375) {
    return -rounded * logOnePlus((probability.x - 1.0) + probability.y);
  }
  return -rounded * log(rounded);
}`;
}

export function getConfidenceSurfaceWGSL(
  hasMean: boolean,
  ensemble: boolean,
  fitted: boolean,
  logits: boolean,
  memberCount: number
): string {
  const normalization = logits ? 'exponentialTail' : 'massResidual';
  const multipleMembers = memberCount > 1;
  const entropyTreeSize = 2 ** Math.ceil(Math.log2(memberCount));
  return `
  var temperature = 1.0;
  ${
    fitted
      ? `let fittedTemperature = temperatureValues[temperatureValuesOffset];
  if (finite(fittedTemperature)) { temperature = fittedTemperature; }`
      : ''
  }
  var totals: array<vec2f, CLASS_COUNT>;
  var valid = true;
  ${multipleMembers ? '' : 'var singleWinner = 0u;'}
  ${ensemble ? `var votes: array<u32, CLASS_COUNT>; var memberEntropies: array<f32, ${entropyTreeSize}>;` : ''}
  for (var member = 0u; member < MEMBER_COUNT; member++) {
    let prediction = loadMember(index, member, temperature);
    if (!prediction.valid) { valid = false; break; }
    ${multipleMembers ? '' : 'singleWinner = prediction.winner;'}
    ${ensemble ? 'votes[prediction.winner] += 1u; var memberEntropy = 0.0;' : ''}
    for (var classIndex = 0u; classIndex < CLASS_COUNT; classIndex++) {
      let probability = memberProbability(prediction.values[classIndex], prediction.${normalization});
      ${
        multipleMembers
          ? 'totals[classIndex] = addConfidenceTerm(addConfidenceTerm(totals[classIndex], probability.x), probability.y);'
          : 'totals[classIndex] = probability;'
      }
      ${ensemble ? 'memberEntropy += entropyTerm(probability);' : ''}
    }
    ${ensemble ? 'memberEntropies[member] = memberEntropy;' : ''}
  }
  let nan = missing();
  var winner = ${multipleMembers ? '0u' : 'singleWinner'};
  var best = ${multipleMembers ? 'vec2f(-1.0, 0.0)' : 'totals[singleWinner]'};
  var second = vec2f(-1.0, 0.0);
  var entropy = 0.0;
  ${ensemble ? 'var modalVoteCount = 0u;' : ''}
  for (var classIndex = 0u; classIndex < CLASS_COUNT; classIndex++) {
    let total = totals[classIndex];
    let probability = total / f32(MEMBER_COUNT);
    ${
      multipleMembers
        ? `if (greaterConfidence(total, best)) {
      second = best;
      best = total;
      winner = classIndex;
    } else if (greaterConfidence(total, second)) {
      second = total;
    }`
        : `if (classIndex != singleWinner && greaterConfidence(total, second)) {
      second = total;
    }`
    }
    entropy += entropyTerm(probability);
    ${ensemble ? 'modalVoteCount = max(modalVoteCount, votes[classIndex]);' : ''}
    ${hasMean ? 'meanProbability[meanProbabilityOffset + classIndex * CELL_COUNT + index] = select(nan, probability.x + probability.y, valid);' : ''}
  }
  let maximum = best.x / f32(MEMBER_COUNT) + best.y / f32(MEMBER_COUNT);
  var difference = best.y - second.y;
  if (best.x != second.x) { difference += best.x - second.x; }
  let margin = max(0.0, difference / f32(MEMBER_COUNT));
  argmaxClass[argmaxClassOffset + index] = select(0xffffffffu, winner, valid);
  validity[validityOffset + index] = u32(valid);
  metrics[metricsOffset + index] = select(nan, maximum, valid);
  metrics[metricsOffset + CELL_COUNT + index] = select(nan, margin, valid);
  metrics[metricsOffset + 2u * CELL_COUNT + index] = select(nan, entropy, valid);
  ${
    ensemble
      ? `for (var stride = ${Math.floor(entropyTreeSize / 2)}u; stride > 0u; stride >>= 1u) {
    for (var member = 0u; member < stride; member++) {
      memberEntropies[member] += memberEntropies[member + stride];
    }
  }
  let expected = memberEntropies[0] / f32(MEMBER_COUNT);
  metrics[metricsOffset + 3u * CELL_COUNT + index] = select(nan, expected, valid);
  metrics[metricsOffset + 4u * CELL_COUNT + index] = select(nan, max(0.0, entropy - expected), valid);
  metrics[metricsOffset + 5u * CELL_COUNT + index] = select(nan, 1.0 - f32(modalVoteCount) / f32(MEMBER_COUNT), valid);`
      : ''
  }
`;
}
