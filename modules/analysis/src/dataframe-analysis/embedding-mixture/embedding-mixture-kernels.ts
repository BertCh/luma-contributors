// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import {COMPENSATED_SUM_WGSL} from '../../analysis-core/kernels/compensated-sum-wgsl';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  EMBEDDING_MIXTURE_MAXIMUM_ABSOLUTE_VALUE,
  EMBEDDING_MIXTURE_MAXIMUM_INITIAL_VARIANCE,
  EMBEDDING_MIXTURE_MAXIMUM_REGULARIZATION,
  EMBEDDING_MIXTURE_MINIMUM_MASS,
  EMBEDDING_MIXTURE_MINIMUM_POSITIVE_WEIGHT,
  EMBEDDING_MIXTURE_MINIMUM_VARIANCE
} from './embedding-mixture-parameters';

/** Eight uint32 words, with the likelihood stored by bitcast rather than conversion. */
export const EMBEDDING_MIXTURE_CONTROL_WORD_COUNT = 8;

/** Mean statistics carry both the rounded sum and its correction through the fixed tree. */
export const MIXTURE_MEAN_TREE_DECLARATIONS_WGSL = /* wgsl */ `
${ADDITION_ROUNDING_ERROR_WGSL}
var<workgroup> meanPartials: array<vec2<f32>, TILE_SIZE>;
`;

export const MIXTURE_MEAN_TREE_WGSL = /* wgsl */ `
meanPartials[localInvocationIndex] = vec2<f32>(partialSum, partialCorrection);
workgroupBarrier();
for (var stride = TILE_SIZE / 2u; stride > 0u; stride = stride / 2u) {
  if (localInvocationIndex < stride) {
    let first = meanPartials[localInvocationIndex];
    let second = meanPartials[localInvocationIndex + stride];
    let sum = first.x + second.x;
    let correction = (first.y + second.y) + getAdditionRoundingError(first.x, second.x, sum);
    meanPartials[localInvocationIndex] = vec2<f32>(sum, correction);
  }
  workgroupBarrier();
}
`;

export function getEmbeddingMixtureDeclarations(
  rowCount: number,
  dimensions: number,
  componentCount: number,
  maximumIterations: number
): string {
  return /* wgsl */ `
const ROW_COUNT = ${rowCount}u;
const DIMENSIONS = ${dimensions}u;
const COMPONENT_COUNT = ${componentCount}u;
const COEFFICIENT_COUNT = COMPONENT_COUNT * DIMENSIONS;
const MAXIMUM_ITERATIONS = ${maximumIterations}u;
const MEAN_START = COMPONENT_COUNT;
const VARIANCE_START = MEAN_START + COEFFICIENT_COUNT;
const MODEL_LENGTH = VARIANCE_START + COEFFICIENT_COUNT;
const VALIDITY = 0u;
const ITERATION_COUNT = 1u;
const CONVERGED = 2u;
const ITERATION_LIMIT_REACHED = 3u;
const INVALID_COUNT = 4u;
const EMPTY_COMPONENT_COUNT = 5u;
const LOG_LIKELIHOOD = 6u;
const RUNNING = 7u;
const MASKED_ROW = 0u;
const USABLE_ROW = 1u;
const INVALID_ROW = 2u;
const LOG_LIKELIHOOD_STATISTIC = 0u;
const USABLE_COUNT_STATISTIC = 1u;
const INVALID_COUNT_STATISTIC = 2u;
const LIKELIHOOD_CHANGE_STATISTIC = 3u;
const MASS_START = 4u;
const WEIGHTED_VALUE_START = MASS_START + COMPONENT_COUNT;
const MINIMUM_MASS: f32 = ${getWGSLFloatLiteral(EMBEDDING_MIXTURE_MINIMUM_MASS)};
const MAXIMUM_ABSOLUTE_VALUE: f32 = ${getWGSLFloatLiteral(EMBEDDING_MIXTURE_MAXIMUM_ABSOLUTE_VALUE)};
const MINIMUM_VARIANCE: f32 = ${getWGSLFloatLiteral(EMBEDDING_MIXTURE_MINIMUM_VARIANCE)};
const MAXIMUM_INITIAL_VARIANCE: f32 = ${getWGSLFloatLiteral(EMBEDDING_MIXTURE_MAXIMUM_INITIAL_VARIANCE)};
const MAXIMUM_REGULARIZATION: f32 = ${getWGSLFloatLiteral(EMBEDDING_MIXTURE_MAXIMUM_REGULARIZATION)};
const MINIMUM_POSITIVE_WEIGHT: f32 = ${getWGSLFloatLiteral(EMBEDDING_MIXTURE_MINIMUM_POSITIVE_WEIGHT)};
${IS_FINITE_VALUE_WGSL}
${GET_NAN_WGSL}

fn isEmbeddingValue(value: f32) -> bool {
  return isFiniteValue(value) && abs(value) <= MAXIMUM_ABSOLUTE_VALUE;
}
`;
}

export const INITIALIZE_MIXTURE_WGSL = /* wgsl */ `
let regularization = parameters[parametersOffset];
let tolerance = parameters[parametersOffset + 1u];
var valid = isFiniteValue(regularization) && regularization >= MINIMUM_VARIANCE &&
  regularization <= MAXIMUM_REGULARIZATION && isFiniteValue(tolerance) && tolerance >= 0.0;
var totalWeight = 0.0;
for (var component = 0u; component < COMPONENT_COUNT; component++) {
  let weight = initialWeights[initialWeightsOffset + component];
  let zeroWeight = (bitcast<u32>(weight) & 0x7fffffffu) == 0u;
  if (zeroWeight || (isFiniteValue(weight) && weight >= MINIMUM_POSITIVE_WEIGHT && weight <= 1.0)) {
    totalWeight += weight;
  } else {
    valid = false;
  }
}
valid = valid && totalWeight > 0.0;
for (var coefficient = 0u; coefficient < COEFFICIENT_COUNT; coefficient++) {
  let mean = initialMeans[initialMeansOffset + coefficient];
  let variance = initialVariance[initialVarianceOffset + coefficient];
  valid = valid && isEmbeddingValue(mean) &&
    isFiniteValue(variance) && variance >= MINIMUM_VARIANCE && variance <= MAXIMUM_INITIAL_VARIANCE;
  model[modelOffset + MEAN_START + coefficient] = mean;
  model[modelOffset + VARIANCE_START + coefficient] = variance;
}
for (var component = 0u; component < COMPONENT_COUNT; component++) {
  var weight = 0.0;
  if (valid) { weight = initialWeights[initialWeightsOffset + component] / totalWeight; }
  model[modelOffset + component] = weight;
}
control[controlOffset + VALIDITY] = select(0u, 1u, valid);
control[controlOffset + ITERATION_COUNT] = 0u;
control[controlOffset + CONVERGED] = 0u;
control[controlOffset + ITERATION_LIMIT_REACHED] = 0u;
control[controlOffset + INVALID_COUNT] = 0u;
control[controlOffset + EMPTY_COMPONENT_COUNT] = 0u;
control[controlOffset + LOG_LIKELIHOOD] = bitcast<u32>(getNaN());
control[controlOffset + RUNNING] = 1u;
`;

export function getClassifyEmbeddingRowsWGSL(hasMask: boolean): string {
  return /* wgsl */ `
${
  hasMask
    ? `if (mask[maskOffset + index] == 0u) {
  rowClasses[rowClassesOffset + index] = MASKED_ROW;
  return;
}`
    : ''
}
for (var dimension = 0u; dimension < DIMENSIONS; dimension++) {
  if (!isEmbeddingValue(vectors[vectorsOffset + index * DIMENSIONS + dimension])) {
    rowClasses[rowClassesOffset + index] = INVALID_ROW;
    return;
  }
}
rowClasses[rowClassesOffset + index] = USABLE_ROW;
`;
}

export const MIXTURE_DENSITY_WGSL = /* wgsl */ `
${COMPENSATED_SUM_WGSL}

struct MixturePeak {
  component: u32,
  score: f32,
}

// The coarse density chooses a nearby reference and restores the published total.
// Its rounded score never determines the posterior or the convergence decision directly.
fn getCoarseLogDensity(row: u32, component: u32) -> f32 {
  var total = 0.0;
  for (var dimension = 0u; dimension < DIMENSIONS; dimension++) {
    let coefficient = component * DIMENSIONS + dimension;
    let variance = model[modelOffset + VARIANCE_START + coefficient];
    let value = vectors[vectorsOffset + row * DIMENSIONS + dimension];
    let residual = (value - model[modelOffset + MEAN_START + coefficient]) / sqrt(variance);
    total -= 0.5 * (residual * residual + log(variance));
  }
  return total;
}

fn getRelativeMixtureScore(row: u32, modelStart: u32, component: u32, reference: u32) -> f32 {
  var total = vec2<f32>(0.0);
  for (var dimension = 0u; dimension < DIMENSIONS; dimension++) {
    let coefficient = component * DIMENSIONS + dimension;
    let referenceCoefficient = reference * DIMENSIONS + dimension;
    let mean = model[modelStart + MEAN_START + coefficient];
    let referenceMean = model[modelOffset + MEAN_START + referenceCoefficient];
    let variance = model[modelStart + VARIANCE_START + coefficient];
    let referenceVariance = model[modelOffset + VARIANCE_START + referenceCoefficient];
    if (mean == referenceMean && variance == referenceVariance) { continue; }
    let value = vectors[vectorsOffset + row * DIMENSIONS + dimension];
    let residual = value - mean;
    let referenceResidual = value - referenceMean;
    var relativeSquare = 0.0;
    if (variance == referenceVariance) {
      // Difference of squares, with the observation already cancelled from the first factor.
      relativeSquare = (referenceMean - mean) * (residual + referenceResidual) / variance;
    } else {
      let scaled = residual / sqrt(variance);
      let referenceScaled = referenceResidual / sqrt(referenceVariance);
      relativeSquare = scaled * scaled - referenceScaled * referenceScaled;
    }
    addCompensated(&total, -0.5 * relativeSquare);
    addCompensated(&total, -0.5 * log(variance / referenceVariance));
  }
  addCompensated(&total, log(model[modelStart + component]));
  return getCompensated(total);
}

fn getRelativeMixtureScores(
  row: u32,
  modelStart: u32,
  reference: u32,
  scores: ptr<function, array<f32, COMPONENT_COUNT>>
) -> MixturePeak {
  var peak = MixturePeak(0xffffffffu, -1e38);
  for (var component = 0u; component < COMPONENT_COUNT; component++) {
    if (model[modelStart + component] > 0.0) {
      let score = getRelativeMixtureScore(row, modelStart, component, reference);
      (*scores)[component] = score;
      if (score > peak.score) { peak = MixturePeak(component, score); }
    }
  }
  return peak;
}

fn scaleMixtureScores(
  modelStart: u32,
  peak: MixturePeak,
  scores: ptr<function, array<f32, COMPONENT_COUNT>>
) -> f32 {
  var tail = 0.0;
  for (var component = 0u; component < COMPONENT_COUNT; component++) {
    var scaled = 0.0;
    if (component == peak.component) {
      scaled = 1.0;
    } else if (model[modelStart + component] > 0.0) {
      scaled = exp((*scores)[component] - peak.score);
      tail += scaled;
    }
    (*scores)[component] = scaled;
  }
  return tail;
}

fn getMixtureLogNormalizer(tail: f32) -> f32 {
  // Two log(1 + tail) terms suffice below 2^-12 and preserve a tail below the spacing at 1.
  if (tail < 0.000244140625) { return tail - 0.5 * tail * tail; }
  return log(1.0 + tail);
}
`;

export const EVALUATE_MIXTURE_WGSL = /* wgsl */ `
let responsibilityStart = responsibilitiesOffset + index * COMPONENT_COUNT;
let rowDensity = rowLogDensitiesOffset + index;
let rowChange = rowDensity + ROW_COUNT;
if (control[controlOffset + VALIDITY] == 0u || rowClasses[rowClassesOffset + index] != USABLE_ROW) {
  labels[labelsOffset + index] = 0xffffffffu;
  rowLogDensities[rowDensity] = 0.0;
  rowLogDensities[rowChange] = 0.0;
  for (var component = 0u; component < COMPONENT_COUNT; component++) {
    responsibilities[responsibilityStart + component] = 0.0;
  }
  return;
}

var reference = 0u;
var coarseMaximum = -1e38;
for (var component = 0u; component < COMPONENT_COUNT; component++) {
  let weight = model[modelOffset + component];
  if (weight > 0.0) {
    let score = getCoarseLogDensity(index, component) + log(weight);
    if (score > coarseMaximum) {
      reference = component;
      coarseMaximum = score;
    }
  }
}

var scores: array<f32, COMPONENT_COUNT>;
var peak = getRelativeMixtureScores(index, modelOffset, reference, &scores);
if (peak.component != reference) {
  reference = peak.component;
  peak = getRelativeMixtureScores(index, modelOffset, reference, &scores);
}
let tail = scaleMixtureScores(modelOffset, peak, &scores);
let normalizer = 1.0 + tail;
let logNormalizer = getMixtureLogNormalizer(tail);
for (var component = 0u; component < COMPONENT_COUNT; component++) {
  responsibilities[responsibilityStart + component] = scores[component] / normalizer;
}
labels[labelsOffset + index] = peak.component;
rowLogDensities[rowDensity] = getCoarseLogDensity(index, reference) +
  (peak.score + logNormalizer - 0.9189385332046727 * f32(DIMENSIONS));

var change = 0.0;
if (control[controlOffset + ITERATION_COUNT] > 0u && parameters[parametersOffset + 1u] > 0.0) {
  // Evaluate the old model against the same reference. The reference and Gaussian
  // constant cancel analytically, before either absolute log density is rounded.
  let previousStart = modelOffset + MODEL_LENGTH;
  let previousPeak = getRelativeMixtureScores(index, previousStart, reference, &scores);
  let previousTail = scaleMixtureScores(previousStart, previousPeak, &scores);
  change = (peak.score - previousPeak.score) +
    (logNormalizer - getMixtureLogNormalizer(previousTail));
}
rowLogDensities[rowChange] = change;
`;

export const MIXTURE_EVALUATION_TERM_WGSL = /* wgsl */ `
let rowClass = rowClasses[rowClassesOffset + row];
if (statistic == LOG_LIKELIHOOD_STATISTIC) {
  partialSum = rowLogDensities[rowLogDensitiesOffset + row];
} else if (statistic == USABLE_COUNT_STATISTIC) {
  partialSum = select(0.0, 1.0, rowClass == USABLE_ROW);
} else if (statistic == INVALID_COUNT_STATISTIC) {
  partialSum = select(0.0, 1.0, rowClass == INVALID_ROW);
} else if (statistic == LIKELIHOOD_CHANGE_STATISTIC) {
  partialSum = rowLogDensities[rowLogDensitiesOffset + ROW_COUNT + row];
} else if (rowClass == USABLE_ROW) {
  if (statistic < WEIGHTED_VALUE_START) {
    partialSum = responsibilities[responsibilitiesOffset + row * COMPONENT_COUNT + statistic - MASS_START];
  } else {
    let coefficient = statistic - WEIGHTED_VALUE_START;
    let component = coefficient / DIMENSIONS;
    let dimension = coefficient % DIMENSIONS;
    let probability = responsibilities[responsibilitiesOffset + row * COMPONENT_COUNT + component];
    partialSum = probability * vectors[vectorsOffset + row * DIMENSIONS + dimension];
  }
}
`;

export function getCheckMixtureWGSL(arm: string, disarm: string): string {
  return /* wgsl */ `
if (control[controlOffset + RUNNING] == 0u) { return; }
let count = statistics[statisticsOffset + USABLE_COUNT_STATISTIC];
control[controlOffset + INVALID_COUNT] = u32(statistics[statisticsOffset + INVALID_COUNT_STATISTIC]);
if (control[controlOffset + VALIDITY] == 0u || count == 0.0) {
  control[controlOffset + VALIDITY] = 0u;
  control[controlOffset + RUNNING] = 0u;
  ${disarm}
  return;
}
var emptyCount = 0u;
for (var component = 0u; component < COMPONENT_COUNT; component++) {
  emptyCount += select(0u, 1u, statistics[statisticsOffset + MASS_START + component] <= MINIMUM_MASS);
}
control[controlOffset + EMPTY_COMPONENT_COUNT] = emptyCount;
let iterations = control[controlOffset + ITERATION_COUNT];
let current = statistics[statisticsOffset + LOG_LIKELIHOOD_STATISTIC];
let likelihoodChange = statistics[statisticsOffset + LIKELIHOOD_CHANGE_STATISTIC];
control[controlOffset + LOG_LIKELIHOOD] = bitcast<u32>(current);
let tolerance = parameters[parametersOffset + 1u];
if (iterations > 0u && abs(likelihoodChange) / count < tolerance) {
  control[controlOffset + CONVERGED] = 1u;
  control[controlOffset + RUNNING] = 0u;
  ${disarm}
} else if (iterations == MAXIMUM_ITERATIONS) {
  control[controlOffset + ITERATION_LIMIT_REACHED] = 1u;
  control[controlOffset + RUNNING] = 0u;
  ${disarm}
} else {
  ${arm}
}
`;
}

export const UPDATE_MIXTURE_MEANS_WGSL = /* wgsl */ `
let component = index / DIMENSIONS;
let mass = statistics[statisticsOffset + MASS_START + component];
var mean = model[modelOffset + MEAN_START + index];
if (mass > MINIMUM_MASS) {
  let weightedTotal = statistics[statisticsOffset + WEIGHTED_VALUE_START + index];
  // The exact weighted mean is in range; clamp float32 division overshoot at the endpoints.
  mean = clamp(weightedTotal / mass, -MAXIMUM_ABSOLUTE_VALUE, MAXIMUM_ABSOLUTE_VALUE);
}
nextMeans[nextMeansOffset + index] = mean;
`;

const MIXTURE_CENTERED_TERM_WGSL = /* wgsl */ `
let component = statistic / DIMENSIONS;
let dimension = statistic % DIMENSIONS;
let probability = responsibilities[responsibilitiesOffset + row * COMPONENT_COUNT + component];
if (probability > 0.0) {
  let value = vectors[vectorsOffset + row * DIMENSIONS + dimension];
  let anchor = nextMeans[nextMeansOffset + statistic];
  let difference = getEmbeddingAnchorDifference(value, anchor);
  CENTERED_TERM
}
`;

export const MIXTURE_MEAN_OFFSET_TERM_WGSL = MIXTURE_CENTERED_TERM_WGSL.replace(
  'CENTERED_TERM',
  /* wgsl */ `partialSum = probability * difference;
  // A rounded subtraction can lose the anchor before large opposite residuals cancel.
  partialCorrection = probability * getAdditionRoundingError(value, -anchor, difference);`
);

export const MIXTURE_VARIANCE_TERM_WGSL = MIXTURE_CENTERED_TERM_WGSL.replace(
  'CENTERED_TERM',
  /* wgsl */ `let mass = statistics[statisticsOffset + MASS_START + component];
  if (mass > MINIMUM_MASS) {
    let meanOffset = meanOffsetTotals[meanOffsetTotalsOffset + statistic] / mass;
    let deviation = difference - meanOffset;
    partialSum = probability * (deviation * deviation);
  }`
);

export const UPDATE_MIXTURE_MODEL_WGSL = /* wgsl */ `
let component = index / DIMENSIONS;
let mass = statistics[statisticsOffset + MASS_START + component];
let previousStart = modelOffset + MODEL_LENGTH;
model[previousStart + MEAN_START + index] = model[modelOffset + MEAN_START + index];
model[previousStart + VARIANCE_START + index] = model[modelOffset + VARIANCE_START + index];
if (mass > MINIMUM_MASS) {
  let meanOffset = meanOffsetTotals[meanOffsetTotalsOffset + index] / mass;
  let roundedMean = nextMeans[nextMeansOffset + index] + meanOffset;
  model[modelOffset + MEAN_START + index] =
    clamp(roundedMean, -MAXIMUM_ABSOLUTE_VALUE, MAXIMUM_ABSOLUTE_VALUE);
  model[modelOffset + VARIANCE_START + index] =
    varianceTotals[varianceTotalsOffset + index] / mass + parameters[parametersOffset];
}
if (index % DIMENSIONS == 0u) {
  model[previousStart + component] = model[modelOffset + component];
  var weight = 0.0;
  if (mass > MINIMUM_MASS) {
    var retainedMass = 0.0;
    for (var other = 0u; other < COMPONENT_COUNT; other++) {
      let otherMass = statistics[statisticsOffset + MASS_START + other];
      if (otherMass > MINIMUM_MASS) { retainedMass += otherMass; }
    }
    weight = mass / retainedMass;
  }
  model[modelOffset + component] = weight;
}
if (index == 0u) { control[controlOffset + ITERATION_COUNT] += 1u; }
`;

export const PUBLISH_MIXTURE_MODEL_WGSL = /* wgsl */ `
let valid = control[controlOffset + VALIDITY] != 0u;
if (index < COMPONENT_COUNT) {
  weights[weightsOffset + index] = select(getNaN(), model[modelOffset + index], valid);
}
means[meansOffset + index] = select(getNaN(), model[modelOffset + MEAN_START + index], valid);
varianceOut[varianceOutOffset + index] = select(getNaN(), model[modelOffset + VARIANCE_START + index], valid);
`;

export const PUBLISH_MIXTURE_STATUS_WGSL = /* wgsl */ `
validityOut[validityOutOffset] = control[controlOffset + VALIDITY];
invalidCountOut[invalidCountOutOffset] = control[controlOffset + INVALID_COUNT];
emptyComponentCountOut[emptyComponentCountOutOffset] = control[controlOffset + EMPTY_COMPONENT_COUNT];
iterationCountOut[iterationCountOutOffset] = control[controlOffset + ITERATION_COUNT];
convergedOut[convergedOutOffset] = control[controlOffset + CONVERGED];
iterationLimitReachedOut[iterationLimitReachedOutOffset] = control[controlOffset + ITERATION_LIMIT_REACHED];
logLikelihoodOut[logLikelihoodOutOffset] = bitcast<f32>(control[controlOffset + LOG_LIKELIHOOD]);
`;
