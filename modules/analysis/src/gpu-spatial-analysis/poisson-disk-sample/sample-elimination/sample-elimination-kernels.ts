// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {PHILOX_PURPOSES, PHILOX_WGSL} from '../../../analysis-core/kernels/philox-random';
import {IS_FINITE_VALUE_BITS_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {
  POISSON_DISK_SAMPLE_ELIMINATION_MAXIMUM_CANDIDATE_COUNT,
  SAMPLE_ELIMINATION_COUNTER
} from './sample-elimination-parameters';

export const SAMPLE_ELIMINATION_WORKGROUP_SIZE =
  POISSON_DISK_SAMPLE_ELIMINATION_MAXIMUM_CANDIDATE_COUNT;
export const SAMPLE_ELIMINATION_STATE_LENGTH = 6;
// Each weight is in [0, 1]. In units of 2^-149, fewer than 128 weights fit in 156 bits.
export const SAMPLE_ELIMINATION_SCORE_WORD_COUNT = 5;

export const ELIMINATION_STATE_DECLARATIONS = /* wgsl */ `
const RETAINED_COUNT_WORD: u32 = 0u;
const ITERATION_COUNT_WORD: u32 = 1u;
const PARAMETERS_VALID_WORD: u32 = 2u;
const HALF_CUTOFF_WORD: u32 = 3u;
const LOWER_FRACTION_WORD: u32 = 4u;
const SEED_WORD: u32 = 5u;
`;

const READ_CANDIDATE_DECLARATION = /* wgsl */ `
fn readCandidate(row: u32) -> vec2<f32> {
  let base = candidatePositionsOffset + 2u * row;
  return vec2<f32>(
    bitcast<f32>(candidatePositions[base]),
    bitcast<f32>(candidatePositions[base + 1u]));
}
`;

export const ELIGIBILITY_DECLARATIONS = IS_FINITE_VALUE_BITS_WGSL;

export const ELIGIBILITY_BODY = /* wgsl */ `
  let base = candidatePositionsOffset + 2u * index;
  let finite = isFiniteValueBits(candidatePositions[base]) &&
    isFiniteValueBits(candidatePositions[base + 1u]);
  liveRows[liveRowsOffset + index] = select(0u, 1u, finite);`;

export function getSampleEliminationOpenKernel(
  hasParameters: boolean,
  gate?: {armWGSL: string; disarmWGSL: string}
) {
  const areaBits = hasParameters
    ? 'parameters[parametersOffset + 1u]'
    : 'bitcast<u32>(DOMAIN_AREA)';
  const seed = hasParameters ? 'parameters[parametersOffset]' : 'SEED';
  return {
    declarations: /* wgsl */ `
${ELIMINATION_STATE_DECLARATIONS}
${IS_FINITE_VALUE_BITS_WGSL}
override SAMPLE_COUNT: u32;
override MINIMUM_AREA: f32;
override MAXIMUM_AREA: f32;
${hasParameters ? '' : 'override DOMAIN_AREA: f32; override SEED: u32;'}`,
    body: /* wgsl */ `
  let areaBits = ${areaBits};
  // Positive binary32 values are ordered by their unsigned encodings.
  let valid = isFiniteValueBits(areaBits) &&
    areaBits >= bitcast<u32>(MINIMUM_AREA) && areaBits <= bitcast<u32>(MAXIMUM_AREA);
  let total = select(0u, eligibleCount[eligibleCountOffset], valid);
  state[stateOffset + RETAINED_COUNT_WORD] = total;
  state[stateOffset + ITERATION_COUNT_WORD] = 0u;
  state[stateOffset + PARAMETERS_VALID_WORD] = select(0u, 1u, valid);
  state[stateOffset + HALF_CUTOFF_WORD] = 0u;
  state[stateOffset + LOWER_FRACTION_WORD] = 0u;
  state[stateOffset + SEED_WORD] = ${seed};
  if (SAMPLE_COUNT > 0u && total > SAMPLE_COUNT) {
    let area = bitcast<f32>(areaBits);
    let halfCutoff = sqrt(area / (2.0 * sqrt(3.0) * f32(SAMPLE_COUNT)));
    let ratio = f32(SAMPLE_COUNT) / f32(total);
    let lowerFraction = 0.65 * (1.0 - ratio * sqrt(ratio));
    state[stateOffset + HALF_CUTOFF_WORD] = bitcast<u32>(halfCutoff);
    state[stateOffset + LOWER_FRACTION_WORD] = bitcast<u32>(lowerFraction);
  }
  ${
    gate
      ? `${gate.armWGSL}
  if (total <= SAMPLE_COUNT) { ${gate.disarmWGSL} }`
      : ''
  }`
  };
}

export const PAIR_WEIGHT_DECLARATIONS = /* wgsl */ `
${ELIMINATION_STATE_DECLARATIONS}
${READ_CANDIDATE_DECLARATION}
override CANDIDATE_COUNT: u32;
`;

export const PAIR_WEIGHT_BODY = /* wgsl */ `
  let firstRow = index / CANDIDATE_COUNT;
  let secondRow = index % CANDIDATE_COUNT;
  if (firstRow > secondRow) { return; }
  var weight = 0u;
  if (firstRow != secondRow &&
      liveRows[liveRowsOffset + firstRow] != 0u &&
      liveRows[liveRowsOffset + secondRow] != 0u) {
    let halfCutoff = bitcast<f32>(state[stateOffset + HALF_CUTOFF_WORD]);
    let lowerFraction = bitcast<f32>(state[stateOffset + LOWER_FRACTION_WORD]);
    // Half-scale before subtraction keeps even the largest finite coordinate differences finite.
    let halfDelta = abs(0.5 * readCandidate(firstRow) - 0.5 * readCandidate(secondRow));
    let boundedDelta = min(halfDelta, vec2<f32>(halfCutoff)) / vec2<f32>(halfCutoff);
    let distanceFraction = clamp(length(boundedDelta), lowerFraction, 1.0);
    let complement = 1.0 - distanceFraction;
    let square = complement * complement;
    let fourthPower = square * square;
    weight = bitcast<u32>(fourthPower * fourthPower);
  }
  pairWeights[pairWeightsOffset + index] = weight;
  if (firstRow != secondRow) {
    pairWeights[pairWeightsOffset + secondRow * CANDIDATE_COUNT + firstRow] = weight;
  }`;

const ELIMINATION_SCORE_DECLARATIONS = /* wgsl */ `
const SCORE_WORD_COUNT: u32 = ${SAMPLE_ELIMINATION_SCORE_WORD_COUNT}u;
alias EliminationScore = array<u32, ${SAMPLE_ELIMINATION_SCORE_WORD_COUNT}>;

// The pair table stores nonnegative binary32 weight bits. Accumulate in units of 2^-149
// so addition, comparison and removal retain every bit produced by the weight kernel.
fn changeEliminationScore(score: EliminationScore, weightBits: u32, subtract: bool) -> EliminationScore {
  if (weightBits == 0u) { return score; }
  let exponent = weightBits >> 23u;
  let significand = (weightBits & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
  let shift = max(exponent, 1u) - 1u;
  let firstWord = shift / 32u;
  let firstBit = shift % 32u;
  var term: EliminationScore;
  term[firstWord] = significand << firstBit;
  term[firstWord + 1u] = (significand >> 1u) >> (31u - firstBit);

  var result = score;
  var carry = select(0u, 1u, subtract);
  for (var word = 0u; word < SCORE_WORD_COUNT; word += 1u) {
    let operand = select(term[word], ~term[word], subtract);
    let partial = result[word] + operand;
    let sum = partial + carry;
    carry = select(0u, 1u, partial < result[word] || sum < partial);
    result[word] = sum;
  }
  return result;
}
`;

export const SCORE_INITIALIZATION_DECLARATIONS = /* wgsl */ `
${ELIMINATION_STATE_DECLARATIONS}
${ELIMINATION_SCORE_DECLARATIONS}
${PHILOX_WGSL}
override CANDIDATE_COUNT: u32;
`;

export const SCORE_INITIALIZATION_BODY = /* wgsl */ `
  var total: EliminationScore;
  for (var otherRow = 0u; otherRow < CANDIDATE_COUNT; otherRow += 1u) {
    total = changeEliminationScore(
      total, pairWeights[pairWeightsOffset + index * CANDIDATE_COUNT + otherRow], false);
  }
  for (var word = 0u; word < SCORE_WORD_COUNT; word += 1u) {
    scores[scoresOffset + index * SCORE_WORD_COUNT + word] = total[word];
  }
  let key = vec2<u32>(state[stateOffset + SEED_WORD], ${PHILOX_PURPOSES.poissonDiskSampling.id}u);
  priorities[prioritiesOffset + index] =
    philox4x32(vec4<u32>(index, 0u, 0u, ${SAMPLE_ELIMINATION_COUNTER}u), key).x;`;

export const ELIMINATION_ROUND_DECLARATIONS = /* wgsl */ `
${ELIMINATION_STATE_DECLARATIONS}
${ELIMINATION_SCORE_DECLARATIONS}
override CANDIDATE_COUNT: u32;
struct EliminationCandidate {
  score: EliminationScore,
  priority: u32,
  rowPlusOne: u32,
}
var<workgroup> winners: array<EliminationCandidate, ${SAMPLE_ELIMINATION_WORKGROUP_SIZE}>;
fn eliminationComesFirst(first: EliminationCandidate, second: EliminationCandidate) -> bool {
  if (first.rowPlusOne == 0u || second.rowPlusOne == 0u) {
    return first.rowPlusOne > second.rowPlusOne;
  }
  var firstScore = first.score;
  var secondScore = second.score;
  for (var wordCount = SCORE_WORD_COUNT; wordCount > 0u; wordCount -= 1u) {
    let word = wordCount - 1u;
    if (firstScore[word] != secondScore[word]) { return firstScore[word] > secondScore[word]; }
  }
  return first.priority > second.priority ||
    (first.priority == second.priority && first.rowPlusOne > second.rowPlusOne);
}`;

export const ELIMINATION_ROUND_BODY = /* wgsl */ `
  let lane = localInvocationIndex;
  var candidate: EliminationCandidate;
  let scoreBase = scoresOffset + lane * SCORE_WORD_COUNT;
  if (lane < CANDIDATE_COUNT && liveRows[liveRowsOffset + lane] != 0u) {
    for (var word = 0u; word < SCORE_WORD_COUNT; word += 1u) {
      candidate.score[word] = scores[scoreBase + word];
    }
    candidate.priority = priorities[prioritiesOffset + lane];
    candidate.rowPlusOne = lane + 1u;
  }
  winners[lane] = candidate;
  workgroupBarrier();
  for (var stride = ${SAMPLE_ELIMINATION_WORKGROUP_SIZE / 2}u; stride > 0u; stride >>= 1u) {
    if (lane < stride) {
      let other = winners[lane + stride];
      if (eliminationComesFirst(other, winners[lane])) { winners[lane] = other; }
    }
    workgroupBarrier();
  }
  // The indirect gate guarantees a surplus and hence a live winner.
  let removedRow = winners[0].rowPlusOne - 1u;
  if (candidate.rowPlusOne != 0u) {
    if (lane == removedRow) {
      liveRows[liveRowsOffset + lane] = 0u;
    } else {
      let weight = pairWeights[pairWeightsOffset + lane * CANDIDATE_COUNT + removedRow];
      var remainingScore = changeEliminationScore(candidate.score, weight, true);
      for (var word = 0u; word < SCORE_WORD_COUNT; word += 1u) {
        scores[scoreBase + word] = remainingScore[word];
      }
    }
  }
  if (lane == 0u) {
    state[stateOffset + RETAINED_COUNT_WORD] -= 1u;
    state[stateOffset + ITERATION_COUNT_WORD] += 1u;
  }`;

export const ELIMINATION_SCATTER_BODY = /* wgsl */ `
  if (state[stateOffset + PARAMETERS_VALID_WORD] == 0u || liveRows[liveRowsOffset + index] == 0u) { return; }
  let destination = prefix[prefixOffset + index] - 1u;
  if (destination >= CAPACITY) { return; }
  ids[idsOffset + destination] = index;
  positions[positionsOffset + 2u * destination] = candidatePositions[candidatePositionsOffset + 2u * index];
  positions[positionsOffset + 2u * destination + 1u] = candidatePositions[candidatePositionsOffset + 2u * index + 1u];`;

export const ELIMINATION_CARDINALITY_BODY = /* wgsl */ `
  let retained = state[stateOffset + RETAINED_COUNT_WORD];
  let valid = state[stateOffset + PARAMETERS_VALID_WORD] != 0u;
  count[countOffset] = min(retained, CAPACITY);
  requiredCount[requiredCountOffset] = retained;
  overflow[overflowOffset] = select(0u, 1u, retained > CAPACITY);
  complete[completeOffset] = select(0u, 1u, valid && retained == SAMPLE_COUNT && retained <= CAPACITY);`;

export const ELIMINATION_PROGRESS_BODY = /* wgsl */ `
  let retained = state[stateOffset + RETAINED_COUNT_WORD];
  let valid = state[stateOffset + PARAMETERS_VALID_WORD] != 0u;
  unresolvedCount[unresolvedCountOffset] = max(retained, SAMPLE_COUNT) - min(retained, SAMPLE_COUNT);
  iterationCount[iterationCountOffset] = state[stateOffset + ITERATION_COUNT_WORD];
  converged[convergedOffset] = select(0u, 1u, valid && retained == SAMPLE_COUNT);
  iterationLimitReached[iterationLimitReachedOffset] = select(0u, 1u, valid && retained > SAMPLE_COUNT);
  approximation[approximationOffset] = 1u;`;
