// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUCameraRecordLoadWGSL,
  GPU_CAMERA_GEOMETRY_WGSL,
  GPU_POSE_RECORD_LAYOUT
} from '../../analysis-core/contracts/camera-geometry';
import {VALID_MATRIX_POSE_BASIS_WGSL} from '../../analysis-core/contracts/pose-record-convert-kernels';
import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {
  DECODE_ORDERED_KEY_WGSL,
  GET_NAN_WGSL,
  GET_ORDERED_KEY_FROM_BITS_WGSL,
  GET_ZERO_NORMALIZED_ORDERED_KEY_FROM_BITS_WGSL,
  GUARDED_ATAN2_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {
  DEPTH_SCALE_SAMPLE_WORD_COUNT,
  MAXIMUM_DEPTH_SCALE_SAMPLE_COUNT,
  MAXIMUM_DEPTH_SCALE_FRAME_GAP,
  MAXIMUM_DEPTH_SCALE_WEIGHT,
  MAXIMUM_INPUT_DEPTH,
  MAXIMUM_DEPTH_SCALE_RATIO,
  MAXIMUM_LOG_SCALE,
  MAXIMUM_LOG_SCALE_VARIANCE,
  MINIMUM_INLIER_LOG_THRESHOLD,
  MINIMUM_MEASUREMENT_NOISE,
  MINIMUM_POSITIVE_DEPTH,
  MINIMUM_RELATIVE_AFFINE_RESULT,
  MINIMUM_RELATIVE_DEPTH_DIFFERENCE
} from './depth-scale-consistency-parameters';

export const DEPTH_SCALE_FLOAT_DECLARATIONS = GET_NAN_WGSL + IS_FINITE_VALUE_WGSL;

export function getDepthScaleDepthDeclarations(estimateShift: boolean): string {
  return /* wgsl */ `
${DEPTH_SCALE_FLOAT_DECLARATIONS}
fn usableMetricDepth(value: f32) -> bool {
  return isFiniteValue(value) && value >= ${MINIMUM_POSITIVE_DEPTH} &&
    value <= ${MAXIMUM_INPUT_DEPTH}.0;
}

fn usableModelDepth(value: f32) -> bool {
  ${
    estimateShift
      ? `return isFiniteValue(value) && abs(value) <= ${MAXIMUM_INPUT_DEPTH}.0;`
      : 'return usableMetricDepth(value);'
  }
}
`;
}

export function getDepthScaleGatherBody(options: {
  cellCount: number;
  hasPixelRows: boolean;
  packedLandmarks: boolean;
  hasModelValidity: boolean;
  hasReferenceValidity: boolean;
  hasWeights: boolean;
  inverseDepth: boolean;
}): string {
  return /* wgsl */ `
let outputBase = recordsOffset + index * ${DEPTH_SCALE_SAMPLE_WORD_COUNT}u;
records[outputBase] = 0.0;
records[outputBase + 1u] = 0.0;
records[outputBase + 2u] = 0.0;
records[outputBase + 3u] = 0.0;
let pixelRow = ${options.hasPixelRows ? 'pixelRows[pixelRowsOffset + index]' : 'index'};
if (pixelRow >= ${options.cellCount}u) { return; }
let referenceRow = ${options.packedLandmarks ? 'index' : 'pixelRow'};
${options.hasModelValidity ? 'if (modelValidity[modelValidityOffset + pixelRow] == 0u) { return; }' : ''}
${options.hasReferenceValidity ? 'if (referenceValidity[referenceValidityOffset + referenceRow] == 0u) { return; }' : ''}
let weight = ${options.hasWeights ? 'sampleWeights[sampleWeightsOffset + index]' : '1u'};
if (weight == 0u || weight > ${MAXIMUM_DEPTH_SCALE_WEIGHT}u) { return; }
let modelValue = modelDepth[modelDepthOffset + pixelRow];
let metricZ = referenceDepth[referenceDepthOffset + referenceRow];
if (!usableModelDepth(modelValue) || !usableMetricDepth(metricZ)) { return; }
records[outputBase] = modelValue;
records[outputBase + 1u] = ${options.inverseDepth ? '1.0 / metricZ' : 'metricZ'};
records[outputBase + 2u] = f32(weight);
// Raster pixel indices stay below 2^24. Packed landmarks have their own row identity.
records[outputBase + 3u] = f32(referenceRow);
`;
}

const LINEAR_SCALE_WGSL = /* wgsl */ `
fn linearScaleFromLog(logScale: f32) -> f32 {
  // Use the advertised inclusive limits even if exp(log(limit)) overshoots.
  if (logScale == ${MAXIMUM_LOG_SCALE}) { return ${MAXIMUM_DEPTH_SCALE_RATIO}.0; }
  if (logScale == -${MAXIMUM_LOG_SCALE}) { return 1.0 / ${MAXIMUM_DEPTH_SCALE_RATIO}.0; }
  return exp(logScale);
}
`;

const READ_RECORDS =
  LINEAR_SCALE_WGSL +
  /* wgsl */ `
struct DepthSample {
  modelValue: f32,
  referenceValue: f32,
  weight: u32,
  sourceRow: u32,
}

fn readDepthSample(row: u32) -> DepthSample {
  let base = recordsOffset + row * ${DEPTH_SCALE_SAMPLE_WORD_COUNT}u;
  return DepthSample(
    records[base], records[base + 1u], u32(records[base + 2u]), u32(records[base + 3u])
  );
}

fn withinScaleRange(metric: f32, model: f32) -> bool {
  return fma(-${MAXIMUM_DEPTH_SCALE_RATIO}.0, model, metric) <= 0.0 &&
    fma(-${MAXIMUM_DEPTH_SCALE_RATIO}.0, metric, model) <= 0.0;
}

fn observationLogRatio(metric: f32, model: f32) -> f32 {
  let logarithm = log(metric) - log(model);
  // An exact ceiling can round to either side when the logs are subtracted.
  // Anchor it to the encoded limit before using the result in votes or residuals.
  if (abs(logarithm) >= ${MAXIMUM_LOG_SCALE} - 0.000030517578125) {
    if (fma(-${MAXIMUM_DEPTH_SCALE_RATIO}.0, model, metric) == 0.0) {
      return ${MAXIMUM_LOG_SCALE};
    }
    if (fma(-${MAXIMUM_DEPTH_SCALE_RATIO}.0, metric, model) == 0.0) {
      return -${MAXIMUM_LOG_SCALE};
    }
    if (abs(logarithm) > ${MAXIMUM_LOG_SCALE} && withinScaleRange(metric, model)) {
      return clamp(logarithm, -${MAXIMUM_LOG_SCALE}, ${MAXIMUM_LOG_SCALE});
    }
  }
  return logarithm;
}

fn scaleOnlyLogRatio(metric: f32, model: f32, inlierThreshold: f32) -> f32 {
  let logarithm = observationLogRatio(metric, model);
  // At the largest input logarithms, rounding log(metric) and log(model)
  // separately can consume several ulps at 32. Only revisit narrow cutoffs.
  if (inlierThreshold <= 0.000030517578125) {
    let stableLogarithm = clamp(log(metric / model), -${MAXIMUM_LOG_SCALE}, ${MAXIMUM_LOG_SCALE});
    // Spend at most a quarter of the cutoff on each observation's rounding.
    if (abs(stableLogarithm - logarithm) > 0.25 * inlierThreshold &&
        withinScaleRange(metric, model)) {
      return stableLogarithm;
    }
  }
  return logarithm;
}

fn usableLogScale(value: f32) -> bool {
  return isFiniteValue(value) && abs(value) <= ${MAXIMUM_LOG_SCALE};
}
`;

export const DEPTH_SCALE_VOTE_DECLARATIONS =
  DEPTH_SCALE_FLOAT_DECLARATIONS +
  READ_RECORDS +
  GET_ORDERED_KEY_FROM_BITS_WGSL +
  GET_ZERO_NORMALIZED_ORDERED_KEY_FROM_BITS_WGSL;

const WRITE_VOTE = /* wgsl */ `
if (isFiniteValue(voteValue)) {
  // Canonicalize signed zero so equal scores retain input order.
  keys[keysOffset + index] = getZeroNormalizedOrderedKeyFromBits(bitcast<u32>(voteValue));
  voteWeights[voteWeightsOffset + index] = voteWeight;
}
`;

const AFFINE_PAIR_LOG_SLOPE = /* wgsl */ `
fn getAffinePairLogSlope(first: DepthSample, second: DepthSample) -> f32 {
  let modelDifference = second.modelValue - first.modelValue;
  let metricDifference = second.referenceValue - first.referenceValue;
  let modelFloor = max(${MINIMUM_POSITIVE_DEPTH}, ${MINIMUM_RELATIVE_DEPTH_DIFFERENCE} *
    max(abs(first.modelValue), abs(second.modelValue)));
  let metricFloor = max(${MINIMUM_POSITIVE_DEPTH}, ${MINIMUM_RELATIVE_DEPTH_DIFFERENCE} *
    max(first.referenceValue, second.referenceValue));
  if (abs(modelDifference) < modelFloor || abs(metricDifference) < metricFloor ||
      (modelDifference > 0.0) != (metricDifference > 0.0)) { return getNaN(); }
  let metricSpan = abs(metricDifference);
  let modelSpan = abs(modelDifference);
  if (!withinScaleRange(metricSpan, modelSpan)) { return getNaN(); }
  return observationLogRatio(metricSpan, modelSpan);
}
`;

function getAffinePairIndices(sampleCount: number): string {
  return /* wgsl */ `
let firstRow = index / ${sampleCount}u;
let secondRow = index % ${sampleCount}u;
if (firstRow >= secondRow) { return; }
`;
}

export const DEPTH_SCALE_AFFINE_VOTE_DECLARATIONS =
  DEPTH_SCALE_VOTE_DECLARATIONS + AFFINE_PAIR_LOG_SLOPE;

export function getDepthScaleLogVoteBody(sampleCount: number, estimateShift: boolean): string {
  const vote = estimateShift
    ? /* wgsl */ `
${getAffinePairIndices(sampleCount)}
let first = readDepthSample(firstRow);
let second = readDepthSample(secondRow);
let voteWeight = min(first.weight, second.weight);
if (voteWeight == 0u) { return; }
let voteValue = getAffinePairLogSlope(first, second);
`
    : /* wgsl */ `
let observation = readDepthSample(index);
let voteWeight = observation.weight;
if (voteWeight == 0u || !withinScaleRange(observation.referenceValue, observation.modelValue)) {
  return;
}
let voteValue = scaleOnlyLogRatio(observation.referenceValue, observation.modelValue,
                                  parameters[parametersOffset + 2u]);
`;
  return /* wgsl */ `
keys[keysOffset + index] = 0xffffffffu;
voteWeights[voteWeightsOffset + index] = 0u;
${vote}
if (!usableLogScale(voteValue)) { return; }
${WRITE_VOTE}
`;
}

export function getDepthScaleShiftVoteBody(refine: boolean): string {
  return /* wgsl */ `
keys[keysOffset + index] = 0xffffffffu;
voteWeights[voteWeightsOffset + index] = 0u;
${refine ? 'if (filtered[filteredOffset + 4u] != 1.0 || inliers[inliersOffset + index] == 0u) { return; }' : ''}
let observation = readDepthSample(index);
let voteWeight = observation.weight;
if (voteWeight == 0u) { return; }
let logScale = ${refine ? 'filtered[filteredOffset]' : 'rawLogScale[rawLogScaleOffset]'};
if (!usableLogScale(logScale)) { return; }
let voteValue = observation.referenceValue - linearScaleFromLog(logScale) * observation.modelValue;
${WRITE_VOTE}
`;
}

export const DEPTH_SCALE_MEDIAN_DECLARATIONS =
  GET_NAN_WGSL + DECODE_ORDERED_KEY_WGSL + getBinarySearchWGSL('prefixWeights');

export function getDepthScaleMedianBody(sampleCount: number): string {
  return /* wgsl */ `
let last = ${sampleCount}u;
let total = prefixWeights[prefixWeightsOffset + last - 1u];
var value = getNaN();
if (total != 0u) {
  // First inclusive prefix that reaches half. Integer ceil(total/2) cannot overflow.
  let middle = lowerBoundPrefixWeights(0u, last, total / 2u + total % 2u);
  value = decodeOrderedKey(sortedKeys[sortedKeysOffset + middle]);
}
medianValue[medianValueOffset] = value;
`;
}

const PARAMETERS_VALID = /* wgsl */ `
fn validDepthScaleParameters() -> bool {
  let processNoise = parameters[parametersOffset];
  let measurementNoise = parameters[parametersOffset + 1u];
  let threshold = parameters[parametersOffset + 2u];
  let support = parameters[parametersOffset + 3u];
  let frameGap = parameters[parametersOffset + 4u];
  return isFiniteValue(processNoise) && processNoise >= 0.0 && processNoise <= 1.0 &&
    isFiniteValue(measurementNoise) && measurementNoise >= ${MINIMUM_MEASUREMENT_NOISE} &&
    measurementNoise <= 1.0 && isFiniteValue(threshold) &&
    threshold >= ${MINIMUM_INLIER_LOG_THRESHOLD} && threshold <= 4.0 &&
    isFiniteValue(support) && support >= 1.0 &&
    support <= ${MAXIMUM_DEPTH_SCALE_SAMPLE_COUNT}.0 && floor(support) == support &&
    isFiniteValue(frameGap) && frameGap >= 1.0 &&
    frameGap <= ${MAXIMUM_DEPTH_SCALE_FRAME_GAP}.0 && floor(frameGap) == frameGap;
}
`;

// exp(maximum log scale) times the maximum model depth, plus the reference depth, is < 2e18.
const SHIFT_VALID = /* wgsl */ `
fn usableShift(value: f32) -> bool {
  return isFiniteValue(value) && abs(value) <= 2e18;
}
`;

export const DEPTH_SCALE_AFFINE_CONDITIONING = /* wgsl */ `
fn usableAffineResult(corrected: f32, scaledModel: f32, shift: f32) -> bool {
  return corrected >= ${MINIMUM_POSITIVE_DEPTH} &&
    corrected >= ${MINIMUM_RELATIVE_AFFINE_RESULT} * max(abs(scaledModel), abs(shift)) &&
    isFiniteValue(corrected);
}
`;

export const DEPTH_SCALE_CLASSIFY_DECLARATIONS =
  DEPTH_SCALE_FLOAT_DECLARATIONS +
  READ_RECORDS +
  PARAMETERS_VALID +
  DEPTH_SCALE_AFFINE_CONDITIONING;

export function getDepthScaleClassifyBody(estimateShift: boolean, hasComplete: boolean): string {
  return /* wgsl */ `
let observation = readDepthSample(index);
invalid[invalidOffset + index] = u32(observation.weight == 0u);
inliers[inliersOffset + index] = 0u;
if (observation.weight == 0u || !validDepthScaleParameters()) { return; }
${hasComplete ? 'if (referenceComplete[referenceCompleteOffset] != 1u) { return; }' : ''}
let logScale = rawLogScale[rawLogScaleOffset];
if (!usableLogScale(logScale)) { return; }
${
  estimateShift
    ? `let shift = rawShift[rawShiftOffset];
if (!isFiniteValue(shift)) { return; }
let scaledModel = linearScaleFromLog(logScale) * observation.modelValue;
let corrected = scaledModel + shift;
if (!usableAffineResult(corrected, scaledModel, shift)) { return; }
let residual = abs(log(corrected) - log(observation.referenceValue));`
    : `let residual = abs(scaleOnlyLogRatio(observation.referenceValue, observation.modelValue,
  parameters[parametersOffset + 2u]) - logScale);`
}
inliers[inliersOffset + index] = u32(residual <= parameters[parametersOffset + 2u]);
`;
}

export const DEPTH_SCALE_SUPPORT_DECLARATIONS =
  DEPTH_SCALE_FLOAT_DECLARATIONS + READ_RECORDS + AFFINE_PAIR_LOG_SLOPE;

export const DEPTH_SCALE_DISTINCT_INLIER_DECLARATIONS =
  DEPTH_SCALE_FLOAT_DECLARATIONS + READ_RECORDS;

export const DEPTH_SCALE_DISTINCT_INLIER_BODY = /* wgsl */ `
var count = 0u;
if (inliers[inliersOffset + index] != 0u) {
  let pixel = readDepthSample(index).sourceRow;
  let bit = 1u << (pixel % 32u);
  let previous = atomicOr(&seenPixels[seenPixelsOffset + pixel / 32u], bit);
  // The winning row is used only for the sum, which is independent of GPU execution order.
  count = u32((previous & bit) == 0u);
}
distinctInliers[distinctInliersOffset + index] = count;
`;

export function getDepthScaleSupportBody(sampleCount: number, selectFirstPair: boolean): string {
  return /* wgsl */ `
${getAffinePairIndices(sampleCount)}
if (inliers[inliersOffset + firstRow] == 0u || inliers[inliersOffset + secondRow] == 0u) {
  return;
}
let first = readDepthSample(firstRow);
let second = readDepthSample(secondRow);
if (first.sourceRow == second.sourceRow) { return; }
let logSlope = getAffinePairLogSlope(first, second);
let threshold = parameters[parametersOffset + 2u];
if (!usableLogScale(logSlope) || abs(logSlope - rawLogScale[rawLogScaleOffset]) > 2.0 * threshold) {
  return;
}
${
  selectFirstPair
    ? 'atomicMin(&pairSupport[pairSupportOffset], index);'
    : /* wgsl */ `
let firstPair = atomicLoad(&pairSupport[pairSupportOffset]);
if (firstPair == 0xffffffffu || index == firstPair) { return; }
let firstEndpoint = readDepthSample(firstPair / ${sampleCount}u).sourceRow;
let secondEndpoint = readDepthSample(firstPair % ${sampleCount}u).sourceRow;
// Only the two endpoints of the first pair could be shared by every supporting pair.
let withoutFirst = u32(first.sourceRow != firstEndpoint && second.sourceRow != firstEndpoint);
let withoutSecond = u32(first.sourceRow != secondEndpoint && second.sourceRow != secondEndpoint);
atomicOr(&pairSupport[pairSupportOffset + 1u], withoutFirst | (withoutSecond << 1u));
`
}
`;
}

export const DEPTH_SCALE_FILTER_DECLARATIONS =
  DEPTH_SCALE_FLOAT_DECLARATIONS + PARAMETERS_VALID + SHIFT_VALID;

export const DEPTH_SCALE_COMMIT_DECLARATIONS =
  DEPTH_SCALE_FLOAT_DECLARATIONS + SHIFT_VALID + LINEAR_SCALE_WGSL;

export function getDepthScaleFilterBody(estimateShift: boolean, hasPropagated: boolean): string {
  return /* wgsl */ `
var posteriorLogScale = getNaN();
var posteriorVariance = getNaN();
var previousShift = getNaN();
${estimateShift ? 'var shiftGain = 1.0; var shiftPriorWeight = 0.0;' : ''}
var usable = false;
var measured = false;
if (validDepthScaleParameters()) {
  let priorLogScale = state[stateOffset];
  let priorVariance = state[stateOffset + 1u];
  let priorShift = state[stateOffset + 2u];
  let initialized = state[stateOffset + 3u] == 1.0;
  let priorUsable = initialized && isFiniteValue(priorLogScale) &&
    abs(priorLogScale) <= ${MAXIMUM_LOG_SCALE} && isFiniteValue(priorVariance) &&
    priorVariance >= 0.0 && priorVariance <= ${MAXIMUM_LOG_SCALE_VARIANCE}.0 &&
    ${estimateShift ? 'usableShift(priorShift)' : 'priorShift == 0.0'};
  let processNoise = parameters[parametersOffset];
  let measurementNoise = parameters[parametersOffset + 1u];
  let frameGap = parameters[parametersOffset + 4u];
  let independent = ${hasPropagated ? 'propagated[propagatedOffset] == 0u' : 'true'};
  measured = f32(inlierCount[inlierCountOffset]) >= parameters[parametersOffset + 3u] &&
    (independent || priorUsable)${estimateShift ? ' && pairSupport[pairSupportOffset + 1u] == 3u' : ''};
  if (priorUsable) {
    posteriorLogScale = priorLogScale;
    posteriorVariance = min(priorVariance + frameGap * processNoise, ${MAXIMUM_LOG_SCALE_VARIANCE}.0);
    previousShift = priorShift;
  }
  if (measured) {
    let observation = rawLogScale[rawLogScaleOffset];
    if (priorUsable) {
      let denominator = posteriorVariance + measurementNoise;
      let gain = posteriorVariance / denominator;
      ${estimateShift ? 'if (!independent) { shiftGain = gain; shiftPriorWeight = measurementNoise / denominator; }' : ''}
      posteriorLogScale = clamp(priorLogScale + gain * (observation - priorLogScale),
        -${MAXIMUM_LOG_SCALE}, ${MAXIMUM_LOG_SCALE});
      // Equivalent to (1 - gain) * predicted variance without cancellation near gain = 1.
      if (independent) {
        posteriorVariance = posteriorVariance * (measurementNoise / denominator);
      }
    } else {
      posteriorLogScale = observation;
      posteriorVariance = measurementNoise;
    }
  }
  usable = priorUsable || measured;
}
// [posterior log scale, log variance, previous shift, usable, had measurement]
filtered[filteredOffset] = posteriorLogScale;
filtered[filteredOffset + 1u] = posteriorVariance;
filtered[filteredOffset + 2u] = previousShift;
filtered[filteredOffset + 3u] = f32(u32(usable));
filtered[filteredOffset + 4u] = f32(u32(measured));
${estimateShift ? 'filtered[filteredOffset + 5u] = shiftGain; filtered[filteredOffset + 6u] = shiftPriorWeight;' : ''}
`;
}

export function getDepthScaleCommitBody(estimateShift: boolean): string {
  return /* wgsl */ `
let logScale = filtered[filteredOffset];
let variance = filtered[filteredOffset + 1u];
var usable = filtered[filteredOffset + 3u] == 1.0;
let measured = filtered[filteredOffset + 4u] == 1.0;
var linearScale = getNaN();
var shift = 0.0;
${
  estimateShift
    ? `shift = filtered[filteredOffset + 2u];
if (measured) {
  let shiftGain = filtered[filteredOffset + 5u];
  let observation = refinedShift[refinedShiftOffset];
  let priorWeight = filtered[filteredOffset + 6u];
  if (priorWeight == 0.0) {
    shift = observation;
  } else if (shiftGain > 0.0) {
    let adjustment = shiftGain * (observation - shift);
    let blended = shift + adjustment;
    // Near cancellation, use separately normalized weights. Computing the
    // prior weight as 1 - gain can lose it altogether when gain rounds to one.
    if (abs(blended) < 0.0009765625 * max(abs(shift), abs(adjustment))) {
      shift = fma(observation, shiftGain, shift * priorWeight);
    } else {
      shift = select(blended, observation, shiftGain == 1.0);
    }
  }
}
usable = usable && usableShift(shift);
`
    : ''
}
if (usable) {
  linearScale = linearScaleFromLog(logScale);
  state[stateOffset] = logScale;
  state[stateOffset + 1u] = variance;
  state[stateOffset + 2u] = shift;
  state[stateOffset + 3u] = 1.0;
}
// [linear scale, log variance, shift, usable, fresh]
result[resultOffset] = linearScale;
result[resultOffset + 1u] = select(getNaN(), variance, usable);
result[resultOffset + 2u] = select(getNaN(), shift, usable);
result[resultOffset + 3u] = f32(u32(usable));
result[resultOffset + 4u] = f32(u32(usable && measured));
`;
}

export function getDepthScaleApplyBody(
  hasModelValidity: boolean,
  estimateShift: boolean,
  inverseDepth: boolean
): string {
  return /* wgsl */ `
let modelValue = modelDepth[modelDepthOffset + index];
var corrected = getNaN();
var usable = false;
if (result[resultOffset + 3u] == 1.0 && usableModelDepth(modelValue)
    ${hasModelValidity ? '&& modelValidity[modelValidityOffset + index] != 0u' : ''}) {
  let scaledModel = result[resultOffset] * modelValue;
  let shift = result[resultOffset + 2u];
  let fitted = scaledModel + shift;
  if (${
    estimateShift
      ? 'usableAffineResult(fitted, scaledModel, shift)'
      : `isFiniteValue(fitted) && fitted >= ${MINIMUM_POSITIVE_DEPTH}`
  }) {
    corrected = ${inverseDepth ? '1.0 / fitted' : 'fitted'};
    usable = isFiniteValue(corrected) && corrected >= ${MINIMUM_POSITIVE_DEPTH};
  }
}
correctedDepth[correctedDepthOffset + index] = select(getNaN(), corrected, usable);
correctedValidity[correctedValidityOffset + index] = u32(usable);
`;
}

export const DEPTH_SCALE_DRIFT_BODY = /* wgsl */ `
var usable = false;
var distance = getNaN();
var angle = getNaN();
if (estimatedValidity[estimatedValidityOffset] != 0u) {
  let estimated = loadEstimatedWorldToCamera(estimatedWorldToCameraOffset);
  let known = loadKnownWorldToCamera(knownWorldToCameraOffset);
  usable = usableDriftPose(estimated) && usableDriftPose(known);
  if (usable) {
    let estimatedRotation = quaternionToRotation(rotationToQuaternion(poseRecordRotation(estimated)));
    let knownRotation = quaternionToRotation(rotationToQuaternion(poseRecordRotation(known)));
    let estimatedTranslation = poseRecordTranslation(estimated);
    let knownTranslation = poseRecordTranslation(known);
    let translationDelta = estimatedTranslation - knownTranslation;
    let translationDistance = length(translationDelta);
    let originMagnitude = max(length(estimatedTranslation), length(knownTranslation));
    // Below 2^-10 of the absolute translation, subtracting camera centres can
    // shed ten or more significand bits. Preserve the usual path elsewhere.
    if (translationDistance < 0.0009765625 * originMagnitude &&
        all(estimatedRotation[0] == knownRotation[0]) &&
        all(estimatedRotation[1] == knownRotation[1]) &&
        all(estimatedRotation[2] == knownRotation[2])) {
      // Equal rotations preserve the norm. Difference the input words before
      // transforming a potentially large common origin.
      distance = translationDistance;
    } else {
      let estimatedCenter = poseRecordTranslation(invertPoseRecord(
        makePoseRecord(estimatedRotation, estimatedTranslation)
      ));
      let knownCenter = poseRecordTranslation(invertPoseRecord(
        makePoseRecord(knownRotation, knownTranslation)
      ));
      distance = length(estimatedCenter - knownCenter);
      if (distance < 0.0009765625 * originMagnitude) {
        // Expand R_est^T t_est - R_known^T t_known into differences before
        // multiplying by the common translation. The omitted minus sign
        // cancels in the norm.
        let rotatedDelta = transpose(knownRotation) * translationDelta;
        let rotationDelta = vec3f(
          dot(estimatedRotation[0] - knownRotation[0], estimatedTranslation),
          dot(estimatedRotation[1] - knownRotation[1], estimatedTranslation),
          dot(estimatedRotation[2] - knownRotation[2], estimatedTranslation)
        );
        distance = length(rotatedDelta + rotationDelta);
      }
    }
    let difference = transpose(knownRotation) * estimatedRotation;
    let cosine = clamp(0.5 * (difference[0][0] + difference[1][1] + difference[2][2] - 1.0), -1.0, 1.0);
    let sine = clamp(0.5 * length(vec3f(
      difference[1][2] - difference[2][1],
      difference[2][0] - difference[0][2],
      difference[0][1] - difference[1][0]
    )), 0.0, 1.0);
    angle = guardedAtan2(sine, cosine);
  }
}
driftValues[driftValuesOffset] = distance;
driftValues[driftValuesOffset + 1u] = angle;
driftValidity[driftValidityOffset] = u32(usable);
complete[completeOffset] = u32(usable);
`;

// Retain the odometry drift bound so squared camera-centre distances stay well inside float32.
const MAXIMUM_DEPTH_SCALE_DRIFT_TRANSLATION = 1e12;

export const DEPTH_SCALE_DRIFT_DECLARATIONS =
  DEPTH_SCALE_FLOAT_DECLARATIONS +
  GUARDED_ATAN2_WGSL +
  GPU_CAMERA_GEOMETRY_WGSL +
  getGPUCameraRecordLoadWGSL('estimatedWorldToCamera', 'pose', 'loadEstimatedWorldToCamera') +
  getGPUCameraRecordLoadWGSL('knownWorldToCamera', 'pose', 'loadKnownWorldToCamera') +
  VALID_MATRIX_POSE_BASIS_WGSL +
  /* wgsl */ `
fn boundedDriftVector(value: vec3f, limit: f32) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y) && isFiniteValue(value.z) &&
    all(abs(value) <= vec3f(limit));
}

fn usableDriftPose(pose: array<f32, ${GPU_POSE_RECORD_LAYOUT.wordCount}>) -> bool {
  let rotation = poseRecordRotation(pose);
  let translation = poseRecordTranslation(pose);
  if (!boundedDriftVector(translation, ${MAXIMUM_DEPTH_SCALE_DRIFT_TRANSLATION}.0) ||
      !boundedDriftVector(rotation[0], 2.0) || !boundedDriftVector(rotation[1], 2.0) ||
      !boundedDriftVector(rotation[2], 2.0)) { return false; }
  return poseConvertIsRigid(rotation);
}
`;
