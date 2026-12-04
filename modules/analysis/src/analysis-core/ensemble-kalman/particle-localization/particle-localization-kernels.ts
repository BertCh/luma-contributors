// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {COUNTER_RANDOM_STREAM_WGSL} from '../../counter-random-stream/index';
import {getBinarySearchWGSL} from '../../kernels/binary-search-wgsl';
import {ROUNDED_DIFFERENCE_WGSL} from '../../kernels/rounded-difference-wgsl';
import {
  getSegmentTreeSumWGSL,
  SEGMENT_PARTIAL_SUMS_WGSL,
  SEGMENT_WORKGROUP_SIZE
} from '../../kernels/sorted-segment-sums';
import {
  DECODE_ORDERED_KEY_WGSL,
  GET_NAN_WGSL,
  GET_ORDERED_KEY_WGSL,
  GUARDED_ATAN2_WGSL,
  IS_FINITE_VALUE_WGSL,
  IS_NAN_VALUE_WGSL
} from '../../kernels/wgsl-common';
import {getWGSLFloatLiteral} from '../../kernels/wgsl-kernel-nodes';
import type {ParticleLocalizationObservation} from './particle-localization-observation';
import {
  MAXIMUM_PARTICLE_HEADING_MAGNITUDE,
  MAXIMUM_PARTICLE_LOCALIZATION_LENGTH,
  MINIMUM_PARTICLE_LOCALIZATION_RANGE_STANDARD_DEVIATION
} from './particle-localization-parameters';

// Positive input priors below the smallest normal float32 are inactive on every device.
const MINIMUM_NORMAL_WEIGHT = '1.1754943508222875e-38';

export const PARTICLE_DIAGNOSTICS_WGSL = /* wgsl */ `
const POSTERIOR_PEAK_WORD = 0u;
const INVALID_COUNT_WORD = 1u;
const OBSERVATION_PEAK_WORD = 2u;
const RANGE_REFERENCE_LOW_WORD = 3u;
const RANGE_VALIDITY_WORD = 4u;
const ROUNDED_DIFFERENCE_ZERO_WORD = 5u;
`;
const PARTICLE_BOUNDS_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
const LENGTH_LIMIT = ${getWGSLFloatLiteral(MAXIMUM_PARTICLE_LOCALIZATION_LENGTH)};
const HEADING_LIMIT = ${getWGSLFloatLiteral(MAXIMUM_PARTICLE_HEADING_MAGNITUDE)};
const MINIMUM_RANGE_DEVIATION = ${getWGSLFloatLiteral(MINIMUM_PARTICLE_LOCALIZATION_RANGE_STANDARD_DEVIATION)};

fn isBounded(value: f32, minimum: f32, maximum: f32) -> bool {
  return isFiniteValue(value) && value >= minimum && value <= maximum;
}
`;

const RANDOM_KEY_WGSL = /* wgsl */ `
${COUNTER_RANDOM_STREAM_WGSL}
fn getParticleRandomKey(particleRow: u32, draw: u32) -> CounterRandomKey {
  return CounterRandomKey(randomKey[randomKeyOffset], randomKey[randomKeyOffset + 1u],
    particleRow, randomKey[randomKeyOffset + 2u], draw);
}
`;

export const PROPAGATION_DECLARATIONS_WGSL = /* wgsl */ `
${PARTICLE_BOUNDS_WGSL}
${GET_NAN_WGSL}
${RANDOM_KEY_WGSL}

fn wrapHeading(heading: f32) -> f32 {
  let halfTurn = 0.5 * HEADING_LIMIT;
  let wrapped = heading - HEADING_LIMIT * floor((heading + halfTurn) / HEADING_LIMIT);
  if (wrapped >= halfTurn) { return wrapped - HEADING_LIMIT; }
  if (wrapped < -halfTurn) { return wrapped + HEADING_LIMIT; }
  return wrapped;
}
`;

export const PROPAGATE_PARTICLES_WGSL = /* wgsl */ `
  let candidateOffset = candidatesOffset + 4u * index;
  candidates[candidateOffset] = getNaN();
  candidates[candidateOffset + 1u] = getNaN();
  candidates[candidateOffset + 2u] = getNaN();
  candidates[candidateOffset + 3u] = getNaN();

  let forward = parameters[parametersOffset];
  let lateral = parameters[parametersOffset + 1u];
  let headingDelta = parameters[parametersOffset + 2u];
  let forwardDeviation = parameters[parametersOffset + 3u];
  let lateralDeviation = parameters[parametersOffset + 4u];
  let headingDeviation = parameters[parametersOffset + 5u];
  let resampleThreshold = parameters[parametersOffset + 6u];
  if (!isBounded(forward, -LENGTH_LIMIT, LENGTH_LIMIT) ||
      !isBounded(lateral, -LENGTH_LIMIT, LENGTH_LIMIT) ||
      !isBounded(headingDelta, -HEADING_LIMIT, HEADING_LIMIT) ||
      !isBounded(forwardDeviation, 0.0, LENGTH_LIMIT) ||
      !isBounded(lateralDeviation, 0.0, LENGTH_LIMIT) ||
      !isBounded(headingDeviation, 0.0, HEADING_LIMIT) ||
      !isBounded(resampleThreshold, 0.0, 1.0)) { return; }

  let priorWeight = priorWeights[priorWeightsOffset + index];
  let priorBits = bitcast<u32>(priorWeight);
  if (!isFiniteValue(priorWeight) || priorBits > 0x80000000u) {
    atomicAdd(&diagnostics[diagnosticsOffset + INVALID_COUNT_WORD], 1u);
    return;
  }
  if (priorWeight < ${MINIMUM_NORMAL_WEIGHT}) { return; }

  let poseOffset = priorPosesOffset + 3u * index;
  let priorX = priorPoses[poseOffset];
  let priorY = priorPoses[poseOffset + 1u];
  let priorHeading = priorPoses[poseOffset + 2u];
  if (!isBounded(priorX, -LENGTH_LIMIT, LENGTH_LIMIT) ||
      !isBounded(priorY, -LENGTH_LIMIT, LENGTH_LIMIT) ||
      !isBounded(priorHeading, -HEADING_LIMIT, HEADING_LIMIT)) {
    atomicAdd(&diagnostics[diagnosticsOffset + INVALID_COUNT_WORD], 1u);
    return;
  }

  var bodyForward = forward;
  var bodyLateral = lateral;
  var turn = headingDelta;
  if (forwardDeviation > 0.0) { bodyForward += forwardDeviation * counterRandomNormal(getParticleRandomKey(index, 0u)); }
  if (lateralDeviation > 0.0) { bodyLateral += lateralDeviation * counterRandomNormal(getParticleRandomKey(index, 1u)); }
  if (headingDeviation > 0.0) { turn += headingDeviation * counterRandomNormal(getParticleRandomKey(index, 2u)); }
  let headingCosine = cos(priorHeading);
  let headingSine = sin(priorHeading);
  let positionX = priorX + (headingCosine * bodyForward - headingSine * bodyLateral);
  let positionY = priorY + (headingSine * bodyForward + headingCosine * bodyLateral);
  if (!isBounded(positionX, -LENGTH_LIMIT, LENGTH_LIMIT) ||
      !isBounded(positionY, -LENGTH_LIMIT, LENGTH_LIMIT)) {
    atomicAdd(&diagnostics[diagnosticsOffset + INVALID_COUNT_WORD], 1u);
    return;
  }
  candidates[candidateOffset] = positionX;
  candidates[candidateOffset + 1u] = positionY;
  candidates[candidateOffset + 2u] = wrapHeading(priorHeading + turn);
  candidates[candidateOffset + 3u] = log(priorWeight);
`;

export const RANGE_VALIDATION_DECLARATIONS_WGSL = PARTICLE_BOUNDS_WGSL;
export const VALIDATE_RANGE_OBSERVATION_WGSL = /* wgsl */ `
  let landmarkX = observationValues[observationValuesOffset];
  let landmarkY = observationValues[observationValuesOffset + 1u];
  let observedRange = observationValues[observationValuesOffset + 2u];
  let deviation = observationValues[observationValuesOffset + 3u];
  let usable = isBounded(landmarkX, -LENGTH_LIMIT, LENGTH_LIMIT) &&
    isBounded(landmarkY, -LENGTH_LIMIT, LENGTH_LIMIT) &&
    isBounded(observedRange, 0.0, LENGTH_LIMIT) &&
    isBounded(deviation, MINIMUM_RANGE_DEVIATION, LENGTH_LIMIT);
  atomicStore(&diagnostics[diagnosticsOffset + RANGE_VALIDITY_WORD], u32(usable));
  if (!usable) { atomicAdd(&diagnostics[diagnosticsOffset + INVALID_COUNT_WORD], 1u); }
`;

const SCORE_RANGE_WGSL = /* wgsl */ `
fn getRangeResidualMagnitude(position: vec2f) -> vec2f {
  let differenceX = sub_fp64(vec2f(position.x, 0.0),
    vec2f(observationValues[observationValuesOffset], 0.0));
  let differenceY = sub_fp64(vec2f(position.y, 0.0),
    vec2f(observationValues[observationValuesOffset + 1u], 0.0));
  let squaredDistance = sum_fp64(mul_fp64(differenceX, differenceX),
    mul_fp64(differenceY, differenceY));
  let observedRange = vec2f(observationValues[observationValuesOffset + 2u], 0.0);
  let residual = sub_fp64(sqrt_fp64(squaredDistance), observedRange);
  return select(residual, -residual, residual.x < 0.0);
}
`;

/** @internal The packed affine is [inverse axes, high origin, low origin, point bias, no-data]. */
export function getParticleScoreDeclarations(observation: ParticleLocalizationObservation): string {
  const common = PARTICLE_BOUNDS_WGSL + GET_NAN_WGSL + GET_ORDERED_KEY_WGSL;
  if (observation.kind === 'range') return common + SCORE_RANGE_WGSL;
  return (
    common +
    IS_NAN_VALUE_WGSL +
    ROUNDED_DIFFERENCE_WGSL +
    /* wgsl */ `
fn getObservationScore(position: vec2f) -> f32 {
  let runtimeZero = atomicLoad(&diagnostics[diagnosticsOffset + ROUNDED_DIFFERENCE_ZERO_WORD]);
  let relativeHigh = vec2f(
    getRoundedDifference(position.x, affineParameters[affineParametersOffset + 4u], runtimeZero),
    getRoundedDifference(position.y, affineParameters[affineParametersOffset + 5u], runtimeZero)
  );
  let relative = relativeHigh - vec2f(affineParameters[affineParametersOffset + 6u],
    affineParameters[affineParametersOffset + 7u]);
  let pixel = vec2f(
    dot(relative, vec2f(affineParameters[affineParametersOffset], affineParameters[affineParametersOffset + 1u])),
    dot(relative, vec2f(affineParameters[affineParametersOffset + 2u], affineParameters[affineParametersOffset + 3u]))
  );
  var cell = floor(pixel);
  if (affineParameters[affineParametersOffset + 8u] != 0.0) {
    // Compare the fractional part, avoiding pixel + 0.5 rounding up a large integer center.
    cell += step(vec2f(0.5), pixel - cell);
  }
  if (any(cell < vec2f(0.0)) || any(cell >= vec2f(${observation.width}.0, ${observation.height}.0))) {
    return getNaN();
  }
  let cellRow = u32(cell.y) * ${observation.width}u + u32(cell.x);
  ${observation.validity ? 'if (observationValidity[observationValidityOffset + cellRow] == 0u) { return getNaN(); }' : ''}
  let occupancy = observationValues[observationValuesOffset + cellRow];
  ${observation.hasFiniteNoData ? 'if (occupancy == affineParameters[affineParametersOffset + 9u]) { return getNaN(); }' : ''}
  if (isNanValue(occupancy)) { return getNaN(); }
  if (!isBounded(occupancy, 0.0, 1.0)) {
    atomicAdd(&diagnostics[diagnosticsOffset + INVALID_COUNT_WORD], 1u);
    return getNaN();
  }
  if (occupancy == 1.0) { return getNaN(); }
  return log(1.0 - occupancy);
}
`
  );
}

export function getScoreParticlesWGSL(kind: ParticleLocalizationObservation['kind']): string {
  const candidate = /* wgsl */ `
  let candidateOffset = candidatesOffset + 4u * index;
  let priorLogWeight = candidates[candidateOffset + 3u];
  let position = vec2f(candidates[candidateOffset], candidates[candidateOffset + 1u]);
`;
  if (kind === 'range')
    return (
      candidate +
      /* wgsl */ `
  let scoreOffset = scoresOffset + 2u * index;
  scores[scoreOffset] = getNaN();
  scores[scoreOffset + 1u] = 0.0;
  if (!isFiniteValue(priorLogWeight)) { return; }
  if (atomicLoad(&diagnostics[diagnosticsOffset + RANGE_VALIDITY_WORD]) == 0u) { return; }
  let residual = getRangeResidualMagnitude(position);
  if (!isFiniteValue(residual.x) || !isFiniteValue(residual.y)) { return; }
  scores[scoreOffset] = residual.x;
  scores[scoreOffset + 1u] = residual.y;
  atomicMax(&diagnostics[diagnosticsOffset + OBSERVATION_PEAK_WORD], getOrderedKey(-residual.x));
`
    );
  return (
    candidate +
    /* wgsl */ `
  scores[scoresOffset + index] = getNaN();
  if (!isFiniteValue(priorLogWeight)) { return; }
  let score = getObservationScore(position);
  if (isFiniteValue(score)) {
    scores[scoresOffset + index] = score;
    atomicMax(&diagnostics[diagnosticsOffset + OBSERVATION_PEAK_WORD], getOrderedKey(score));
  }
`
  );
}

export const RANGE_REFERENCE_DECLARATIONS_WGSL = IS_FINITE_VALUE_WGSL + GET_ORDERED_KEY_WGSL;
export const SELECT_RANGE_REFERENCE_WGSL = /* wgsl */ `
  let scoreOffset = scoresOffset + 2u * index;
  let residualHigh = scores[scoreOffset];
  if (!isFiniteValue(residualHigh)) { return; }
  let referenceHighKey = atomicLoad(&diagnostics[diagnosticsOffset + OBSERVATION_PEAK_WORD]);
  // Among the rows with the smallest high limb, take the smallest low limb from that set.
  if (getOrderedKey(-residualHigh) == referenceHighKey) {
    let residualLow = scores[scoreOffset + 1u];
    atomicMax(&diagnostics[diagnosticsOffset + RANGE_REFERENCE_LOW_WORD], getOrderedKey(-residualLow));
  }
`;

const COMBINE_RANGE_WGSL = /* wgsl */ `
  let deviation = observationValues[observationValuesOffset + 3u];
  let residual = vec2f(score, scores[scoreOffset + 1u]);
  let reference = vec2f(
    -decodeOrderedKey(atomicLoad(&diagnostics[diagnosticsOffset + OBSERVATION_PEAK_WORD])),
    -decodeOrderedKey(atomicLoad(&diagnostics[diagnosticsOffset + RANGE_REFERENCE_LOW_WORD]))
  );
  // Difference the squares in factored form. Round each factor only after the cancellation.
  let residualDifference = sub_fp64(residual, reference).x;
  let residualSum = sum_fp64(residual, reference).x;
  let relativeLogLikelihood = -0.5 * (residualDifference / deviation) * (residualSum / deviation);
`;

export function getCombineParticleWeightsWGSL(
  kind: ParticleLocalizationObservation['kind']
): string {
  const centerLikelihood =
    kind === 'range'
      ? COMBINE_RANGE_WGSL
      : /* wgsl */ `
  let peakScore = decodeOrderedKey(atomicLoad(&diagnostics[diagnosticsOffset + OBSERVATION_PEAK_WORD]));
  let relativeLogLikelihood = score - peakScore;`;
  return /* wgsl */ `
  let candidateOffset = candidatesOffset + 4u * index;
  let scoreOffset = scoresOffset + ${kind === 'range' ? '2u * index' : 'index'};
  let score = scores[scoreOffset];
  if (!isFiniteValue(score)) {
    candidates[candidateOffset + 3u] = getNaN();
    return;
  }
  ${centerLikelihood}
  // Centering before adding the prior preserves prior ratios when all likelihoods are tiny.
  let logWeight = candidates[candidateOffset + 3u] + relativeLogLikelihood;
  candidates[candidateOffset + 3u] = logWeight;
  atomicMax(&diagnostics[diagnosticsOffset + POSTERIOR_PEAK_WORD], getOrderedKey(logWeight));
`;
}

export const COMBINE_DECLARATIONS_WGSL =
  IS_FINITE_VALUE_WGSL + GET_NAN_WGSL + GET_ORDERED_KEY_WGSL + DECODE_ORDERED_KEY_WGSL;
export const MASS_DECLARATIONS_WGSL = IS_FINITE_VALUE_WGSL + DECODE_ORDERED_KEY_WGSL;
export const PREPARE_MASSES_WGSL = /* wgsl */ `
  let weightOffset = candidatesOffset + 4u * index + 3u;
  let logWeight = candidates[weightOffset];
  var mass = 0.0;
  if (isFiniteValue(logWeight)) {
    let peak = decodeOrderedKey(atomicLoad(&diagnostics[diagnosticsOffset + POSTERIOR_PEAK_WORD]));
    if (logWeight == peak) {
      mass = 1.0;
    } else {
      mass = min(1.0, exp(min(0.0, logWeight - peak)));
    }
  }
  candidates[weightOffset] = mass;
  resampleMasses[resampleMassesOffset + index] = u32(round(f32(MASS_SCALE) * mass));
`;

// Six fixed-order trees share one packed partial array, metric-major, then tile row.
export const PARTICLE_LOCALIZATION_MOMENT_COUNT = 6;
export const MOMENT_DECLARATIONS_WGSL = SEGMENT_PARTIAL_SUMS_WGSL;

export const REDUCE_PARTICLE_MOMENTS_WGSL = /* wgsl */ `
  if (workgroupIndex >= ${PARTICLE_LOCALIZATION_MOMENT_COUNT}u * MOMENT_TILE_COUNT) { return; }
  let moment = workgroupIndex / MOMENT_TILE_COUNT;
  let tileRow = workgroupIndex % MOMENT_TILE_COUNT;
  let particleRow = tileRow * ${SEGMENT_WORKGROUP_SIZE}u + localInvocationIndex;
  var partialSum = 0.0;
  if (particleRow < PARTICLE_COUNT) {
    let candidateOffset = candidatesOffset + 4u * particleRow;
    let mass = candidates[candidateOffset + 3u];
    // Never multiply zero by a NaN candidate from propagation or observation rejection.
    if (mass > 0.0) {
      switch (moment) {
        case 0u: { partialSum = mass; }
        case 1u: { partialSum = mass * mass; }
        case 2u: { partialSum = mass * candidates[candidateOffset]; }
        case 3u: { partialSum = mass * candidates[candidateOffset + 1u]; }
        case 4u: { partialSum = mass * cos(candidates[candidateOffset + 2u]); }
        default: { partialSum = mass * sin(candidates[candidateOffset + 2u]); }
      }
    }
  }
  ${getSegmentTreeSumWGSL()}
  if (localInvocationIndex == 0u) {
    momentPartials[momentPartialsOffset + workgroupIndex] = partialSums[0];
  }
`;

export const REDUCE_MOMENT_PARTIALS_WGSL = /* wgsl */ `
  if (workgroupIndex >= ${PARTICLE_LOCALIZATION_MOMENT_COUNT}u) { return; }
  var partialSum = 0.0;
  if (localInvocationIndex < MOMENT_TILE_COUNT) {
    partialSum = momentPartials[momentPartialsOffset + workgroupIndex * MOMENT_TILE_COUNT + localInvocationIndex];
  }
  ${getSegmentTreeSumWGSL()}
  if (localInvocationIndex == 0u) { moments[momentsOffset + workgroupIndex] = partialSums[0]; }
`;

const POSTERIOR_WEIGHT_WGSL = /* wgsl */ `
fn getPosteriorWeight(particleRow: u32, total: f32) -> f32 {
  return candidates[candidatesOffset + 4u * particleRow + 3u] / max(total, 1.0);
}
`;

export const SUMMARY_DECLARATIONS_WGSL = GET_NAN_WGSL + GUARDED_ATAN2_WGSL;
export const PUBLISH_SUMMARY_WGSL = /* wgsl */ `
  let total = moments[momentsOffset];
  var position = vec2f(getNaN());
  var heading = getNaN();
  var effectiveCount = 0.0;
  var didResample = 0u;
  if (total > 0.0) {
    let squaredMassSum = moments[momentsOffset + 1u];
    effectiveCount = clamp(total * total / squaredMassSum, 1.0, f32(PARTICLE_COUNT));
    position = vec2f(moments[momentsOffset + 2u], moments[momentsOffset + 3u]) / total;
    let direction = vec2f(moments[momentsOffset + 4u], moments[momentsOffset + 5u]) / total;
    if (dot(direction, direction) > 1e-12) { heading = guardedAtan2(direction.y, direction.x); }
    didResample = u32(effectiveCount < parameters[parametersOffset + 6u] * f32(PARTICLE_COUNT));
  }
  estimate[estimateOffset] = position.x;
  estimate[estimateOffset + 1u] = position.y;
  estimate[estimateOffset + 2u] = heading;
  effectiveSampleSize[effectiveSampleSizeOffset] = effectiveCount;
  resampled[resampledOffset] = didResample;
  stateSummary[stateSummaryOffset] = total;
  stateSummary[stateSummaryOffset + 1u] = f32(didResample);
`;

export const PUBLISH_STATUS_WGSL = /* wgsl */ `
  let hasPosterior = stateSummary[stateSummaryOffset] > 0.0;
  let rejected = atomicLoad(&diagnostics[diagnosticsOffset + INVALID_COUNT_WORD]);
  statusApproximation[statusApproximationOffset] = u32(stateSummary[stateSummaryOffset + 1u]);
  statusComplete[statusCompleteOffset] = u32(hasPosterior && rejected == 0u);
  statusInvalidCount[statusInvalidCountOffset] = rejected;
  statusUnresolvedCount[statusUnresolvedCountOffset] = select(PARTICLE_COUNT, 0u, hasPosterior);
`;

export const POSTERIOR_DECLARATIONS_WGSL = POSTERIOR_WEIGHT_WGSL;
export const PUBLISH_POSTERIOR_WGSL = /* wgsl */ `
  posteriorWeights[posteriorWeightsOffset + index] = getPosteriorWeight(index, stateSummary[stateSummaryOffset]);
`;

export const STATE_DECLARATIONS_WGSL =
  POSTERIOR_WEIGHT_WGSL + GET_NAN_WGSL + RANDOM_KEY_WGSL + getBinarySearchWGSL('prefixes');
export const PUBLISH_STATE_WGSL = /* wgsl */ `
  let total = stateSummary[stateSummaryOffset];
  var ancestor = 0xffffffffu;
  var weight = 0.0;
  var pose = vec3f(getNaN());
  if (total > 0.0) {
    if (stateSummary[stateSummaryOffset + 1u] != 0.0) {
      let resampleTotal = prefixes[prefixesOffset + PARTICLE_COUNT - 1u];
      // For U in [0, 1), floor(resampleTotal * (index + U) / count) in integer arithmetic.
      // floor(resampleTotal * U) fits in 31 bits; index * remainder is less than count squared.
      // Removing the fractional remainder before division does not change the floor.
      let randomFraction = counterRandomUint32(getParticleRandomKey(0u, 3u)) & 0xffffff00u;
      let offset = philoxMulHiLo(resampleTotal, randomFraction).x;
      let quotient = resampleTotal / PARTICLE_COUNT;
      let remainder = resampleTotal % PARTICLE_COUNT;
      let threshold = index * quotient + (index * remainder + offset) / PARTICLE_COUNT;
      ancestor = upperBoundPrefixes(0u, PARTICLE_COUNT, threshold);
      weight = 1.0 / f32(PARTICLE_COUNT);
    } else {
      weight = getPosteriorWeight(index, total);
      if (weight > 0.0) {
        ancestor = index;
      }
    }
    if (ancestor != 0xffffffffu) {
      let candidateOffset = candidatesOffset + 4u * ancestor;
      pose = vec3f(candidates[candidateOffset], candidates[candidateOffset + 1u], candidates[candidateOffset + 2u]);
    }
  }
  let destinationOffset = nextPosesOffset + 3u * index;
  nextPoses[destinationOffset] = pose.x;
  nextPoses[destinationOffset + 1u] = pose.y;
  nextPoses[destinationOffset + 2u] = pose.z;
  nextWeights[nextWeightsOffset + index] = weight;
  ancestorIds[ancestorIdsOffset + index] = ancestor;
  validity[validityOffset + index] = u32(ancestor != 0xffffffffu);
`;
