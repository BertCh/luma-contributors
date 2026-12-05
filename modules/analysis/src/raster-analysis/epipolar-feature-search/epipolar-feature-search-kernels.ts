// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {pixelCentreToEdge, pixelEdgeToCentre} from '../../analysis-core/contracts/camera-geometry';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {
  GPUEpipolarFeatureSearchGrid,
  GPUEpipolarFeatureSearchProps
} from './gpu-epipolar-feature-search';
import {
  EPIPOLAR_BORDER_ROUNDING_FACTOR,
  EPIPOLAR_FEATURE_SEARCH_STATUS,
  EPIPOLAR_SEARCH_WORKGROUP_SIZE,
  MAXIMUM_EPIPOLAR_BORDER_ALLOWANCE_PIXELS,
  MAXIMUM_EPIPOLAR_FEATURE_COMPONENT,
  MINIMUM_EPIPOLAR_FEATURE_NORM_SQUARED
} from './epipolar-feature-search-parameters';

export function getEpipolarFeatureSearchWGSL(
  viewA: GPUEpipolarFeatureSearchGrid,
  viewB: GPUEpipolarFeatureSearchGrid,
  embeddingWidth: number,
  maximumSteps: number,
  minimumRunnerUpSeparation: number,
  hasEpipolarLines: boolean,
  originalImageGrids?: GPUEpipolarFeatureSearchProps['originalImageGrids']
): string {
  const status = EPIPOLAR_FEATURE_SEARCH_STATUS;
  const queryGrid = originalImageGrids?.viewA ?? viewA;
  return /* wgsl */ `
${GET_NAN_WGSL}
${IS_FINITE_VALUE_WGSL}
const CHANNEL_COUNT = ${embeddingWidth}u;
const STEP_COUNT = ${maximumSteps}u;
const MINIMUM_RUNNER_UP_SEPARATION = ${getWGSLFloatLiteral(minimumRunnerUpSeparation)};
const LANE_COUNT = ${EPIPOLAR_SEARCH_WORKGROUP_SIZE}u;
const FOUND = ${status.found}u;
const AMBIGUOUS = ${status.ambiguous}u;
const LINE_OUTSIDE_IMAGE = ${status.lineOutsideImage}u;
const NO_FEATURE = ${status.noFeature}u;
const MAXIMUM_COMPONENT = ${MAXIMUM_EPIPOLAR_FEATURE_COMPONENT}.0;
const MINIMUM_NORM_SQUARED = ${MINIMUM_EPIPOLAR_FEATURE_NORM_SQUARED};
const BORDER_ROUNDING_FACTOR = ${EPIPOLAR_BORDER_ROUNDING_FACTOR};
const MAXIMUM_BORDER_ALLOWANCE_PIXELS = ${MAXIMUM_EPIPOLAR_BORDER_ALLOWANCE_PIXELS};
const MAXIMUM_DISTANCE_SQUARED = 4.0;
const INVALID_DISTANCE = 5.0;
const MINIMUM_LINE_NORMAL = 1.1754943508222875e-38;
const IMAGE_EXTENT_A = vec2f(${queryGrid.width - 1}.0, ${queryGrid.height - 1}.0);
const IMAGE_EXTENT_B = vec2f(${viewB.width - 1}.0, ${viewB.height - 1}.0);
${originalImageGrids ? getCentreResizeWGSL(viewA, viewB, originalImageGrids) : ''}

struct SearchSegment {
  first: vec2f,
  last: vec2f,
  status: u32,
}

struct PatchFootprint {
  patches: vec4u,
  weights: vec4f,
}

struct CandidateScore {
  distanceSquared: f32,
  cosine: f32,
}

var<workgroup> queryDescriptor: array<f32, CHANNEL_COUNT>;
var<workgroup> candidateScores: array<CandidateScore, STEP_COUNT>;

fn getPatchFootprint(position: vec2f, dimensions: vec2u) -> PatchFootprint {
  let patchPosition = clamp(
    position,
    vec2f(0.0),
    vec2f(dimensions - vec2u(1u))
  );
  let lower = vec2u(floor(patchPosition));
  let upper = min(lower + vec2u(1u), dimensions - vec2u(1u));
  let fraction = patchPosition - vec2f(lower);
  let firstRowBase = lower.y * dimensions.x;
  let lastRowBase = upper.y * dimensions.x;
  return PatchFootprint(
    vec4u(firstRowBase + lower.x, firstRowBase + upper.x,
          lastRowBase + lower.x, lastRowBase + upper.x),
    vec4f((1.0 - fraction.x) * (1.0 - fraction.y), fraction.x * (1.0 - fraction.y),
          (1.0 - fraction.x) * fraction.y, fraction.x * fraction.y)
  );
}

${getFeatureSamplingWGSL('A', viewA, Boolean(originalImageGrids))}
${getFeatureSamplingWGSL('B', viewB)}
${
  hasEpipolarLines
    ? ''
    : /* wgsl */ `
fn readMatrixRow(row: u32) -> vec3f {
  let word = parametersOffset + 3u * row;
  return vec3f(parameters[word], parameters[word + 1u], parameters[word + 2u]);
}

fn isNormalizedMatrixRow(row: vec3f) -> bool {
  return isFiniteValue(row.x) && isFiniteValue(row.y) && isFiniteValue(row.z) &&
    all(abs(row) <= vec3f(1.0));
}
`
}

fn getSearchSegment(pixel: vec2f, queryRow: u32, maximumRatio: f32) -> SearchSegment {
  let missing = SearchSegment(vec2f(0.0), vec2f(0.0), NO_FEATURE);
  if (!isFiniteValue(pixel.x) || !isFiniteValue(pixel.y) ||
      ${
        hasEpipolarLines
          ? 'any(pixel < vec2f(-0.5)) || any(pixel >= IMAGE_EXTENT_A + vec2f(0.5))'
          : 'any(pixel < vec2f(0.0)) || any(pixel > IMAGE_EXTENT_A)'
      } ||
      !isFiniteValue(maximumRatio) || maximumRatio < 0.0 || maximumRatio > 1.0) {
    return missing;
  }
  ${
    hasEpipolarLines
      ? /* wgsl */ `
  let lineWord = epipolarLinesOffset + 3u * queryRow;
  let suppliedLine = vec3f(epipolarLines[lineWord], epipolarLines[lineWord + 1u],
    epipolarLines[lineWord + 2u]);
  if (!isFiniteValue(suppliedLine.x) || !isFiniteValue(suppliedLine.y) ||
      !isFiniteValue(suppliedLine.z)) {
    return missing;
  }
  // Preserve unit-gradient producer lines and bound larger coefficients before clipping.
  ${originalImageGrids ? 'let inputLine' : 'let line'} =
    suppliedLine / max(1.0, max(abs(suppliedLine.x), abs(suppliedLine.y)));
  ${
    originalImageGrids
      ? /* wgsl */ `
  // Substitute originalB = inverseScaleB * featureB + inverseShiftB in inputLine.
  let resizedNormal = inputLine.xy * INVERSE_SCALE_B;
  let shiftTerms = inputLine.xy * INVERSE_SHIFT_B;
  let resizedOffset = inputLine.z + (shiftTerms.x + shiftTerms.y);
  let lineScale = max(1.0, max(abs(resizedNormal.x), abs(resizedNormal.y)));
  let line = vec3f(resizedNormal, resizedOffset) / lineScale;
  `
      : ''
  }
  `
      : /* wgsl */ `
  let firstRow = readMatrixRow(0u);
  let secondRow = readMatrixRow(1u);
  let thirdRow = readMatrixRow(2u);
  if (!isNormalizedMatrixRow(firstRow) || !isNormalizedMatrixRow(secondRow) ||
      !isNormalizedMatrixRow(thirdRow)) {
    return missing;
  }

  let homogeneousPixel = vec3f(pixel, 1.0);
  let line = vec3f(dot(firstRow, homogeneousPixel), dot(secondRow, homogeneousPixel),
    dot(thirdRow, homogeneousPixel));
  `
  }
  // Parameterize by x for a shallow line (including slope +/-1), otherwise by y.
  // The coefficient of the dependent axis then has the largest absolute magnitude.
  let swapAxes = abs(line.x) > abs(line.y);
  let extent = select(IMAGE_EXTENT_B, IMAGE_EXTENT_B.yx, swapAxes);
  let dependentCoefficient = select(line.y, line.x, swapAxes);
  let orientationSign = select(1.0, -1.0, dependentCoefficient < 0.0);
  let denominator = abs(dependentCoefficient);
  // A vanishing normal at an epipole (or a line at infinity) defines no finite search line.
  if (denominator < MINIMUM_LINE_NORMAL) {
    return missing;
  }
  let primaryCoefficient = orientationSign * select(line.x, line.y, swapAxes);
  let orientedOffset = orientationSign * line.z;

  // With dependent coordinate = -numerator / denominator, clipping keeps the
  // numerator in [-denominator * dependentExtent, 0] along the primary axis.
  let lowerLimit = -denominator * extent.y;
  let startNumerator = orientedOffset;
  let endNumerator = fma(primaryCoefficient, extent.x, orientedOffset);
  let minimumNumerator = min(startNumerator, endNumerator);
  let maximumNumerator = max(startNumerator, endNumerator);
  if (minimumNumerator > 0.0 || maximumNumerator < lowerLimit) {
    let aboveUpperLimit = minimumNumerator > 0.0;
    let closestNumerator = select(maximumNumerator, minimumNumerator, aboveUpperLimit);
    let borderNumerator = select(lowerLimit, 0.0, aboveUpperLimit);
    // Bound rounding in the available line evaluation, including cancellation.
    let numeratorMagnitude = ${
      hasEpipolarLines
        ? originalImageGrids
          ? /* wgsl */ `
      dot(abs(line.xy), IMAGE_EXTENT_B) +
      (abs(inputLine.z) + abs(shiftTerms.x) + abs(shiftTerms.y)) / lineScale`
          : 'dot(abs(line), vec3f(IMAGE_EXTENT_B, 1.0))'
        : /* wgsl */ `
      dot(abs(firstRow), homogeneousPixel) * IMAGE_EXTENT_B.x +
      dot(abs(secondRow), homogeneousPixel) * IMAGE_EXTENT_B.y +
      dot(abs(thirdRow), homogeneousPixel)`
    };
    let allowance = min(BORDER_ROUNDING_FACTOR * numeratorMagnitude,
      denominator * MAXIMUM_BORDER_ALLOWANCE_PIXELS);
    if (abs(closestNumerator - borderNumerator) > allowance) {
      return SearchSegment(vec2f(0.0), vec2f(0.0), LINE_OUTSIDE_IMAGE);
    }
    // Recover only the nearest corner, or the entire edge if the evaluations tie.
    // Leave all segments that truly intersect the rectangle on the ordinary clipping path.
    let edge = select(extent.y, 0.0, aboveUpperLimit);
    let first = vec2f(select(extent.x, 0.0, startNumerator == closestNumerator), edge);
    let last = vec2f(select(0.0, extent.x, endNumerator == closestNumerator), edge);
    return SearchSegment(select(first, first.yx, swapAxes), select(last, last.yx, swapAxes), FOUND);
  }
  let clippedStart = clamp(startNumerator, lowerLimit, 0.0);
  let clippedEnd = clamp(endNumerator, lowerLimit, 0.0);
  var firstPrimary = 0.0;
  var lastPrimary = extent.x;
  // Divide only when an endpoint crosses a boundary, so constant numerators need no division.
  if (clippedStart != startNumerator) {
    firstPrimary = clamp((clippedStart - orientedOffset) / primaryCoefficient, 0.0, extent.x);
  }
  if (clippedEnd != endNumerator) {
    lastPrimary = clamp((clippedEnd - orientedOffset) / primaryCoefficient, 0.0, extent.x);
  }
  let first = vec2f(firstPrimary, clamp(-clippedStart / denominator, 0.0, extent.y));
  let last = vec2f(lastPrimary, clamp(-clippedEnd / denominator, 0.0, extent.y));
  return SearchSegment(select(first, first.yx, swapAxes), select(last, last.yx, swapAxes), FOUND);
}

fn getSegmentPixel(segment: SearchSegment, step: u32) -> vec2f {
  if (step == STEP_COUNT - 1u) {
    return segment.last;
  }
  let fraction = f32(step) / f32(STEP_COUNT - 1u);
  return fma(vec2f(fraction), segment.last - segment.first, segment.first);
}

fn getRunnerUpOnSide(
  segment: SearchSegment, bestPixel: vec2f, bestStep: u32, direction: i32, available: u32
) -> f32 {
  // Rounded sample coordinates are monotone on either side of the winner. Find the
  // first offset at or beyond the spatial exclusion distance before ranking this side.
  let separationSquared = MINIMUM_RUNNER_UP_SEPARATION * MINIMUM_RUNNER_UP_SEPARATION;
  var lower = 1u;
  var upper = available + 1u;
  while (lower < upper) {
    let middle = (lower + upper) / 2u;
    let step = u32(i32(bestStep) + direction * i32(middle));
    let difference = getSegmentPixel(segment, step) - bestPixel;
    if (dot(difference, difference) < separationSquared) {
      lower = middle + 1u;
    } else {
      upper = middle;
    }
  }
  var distanceSquared = INVALID_DISTANCE;
  for (var offset = lower; offset <= available; offset++) {
    let step = u32(i32(bestStep) + direction * i32(offset));
    distanceSquared = min(distanceSquared, candidateScores[step].distanceSquared);
  }
  return distanceSquared;
}

fn scoreCandidate(pixel: vec2f) -> CandidateScore {
  let missing = CandidateScore(INVALID_DISTANCE, 0.0);
  let footprint = getFootprintB(pixel);
  if (!isUsableFootprintB(footprint)) {
    return missing;
  }
  var dotProduct = 0.0;
  var queryNormSquared = 0.0;
  var candidateNormSquared = 0.0;
  // Both workgroup and descriptor dimensions are bounded by the host embeddingWidth limit.
  for (var channel = 0u; channel < CHANNEL_COUNT; channel++) {
    let queryValue = queryDescriptor[channel];
    let candidateValue = readChannelB(footprint, channel);
    if (!isFiniteValue(queryValue) || !isFiniteValue(candidateValue)) {
      return missing;
    }
    dotProduct = fma(queryValue, candidateValue, dotProduct);
    queryNormSquared = fma(queryValue, queryValue, queryNormSquared);
    candidateNormSquared = fma(candidateValue, candidateValue, candidateNormSquared);
  }
  if (queryNormSquared < MINIMUM_NORM_SQUARED || candidateNormSquared < MINIMUM_NORM_SQUARED) {
    return missing;
  }
  let queryNorm = sqrt(queryNormSquared);
  let candidateNorm = sqrt(candidateNormSquared);
  let cosine = clamp(dotProduct / (queryNorm * candidateNorm), -1.0, 1.0);
  var distanceSquared = 0.0;
  // Compute the chord distance directly. Subtracting the rounded cosine from one
  // can erase the distance between nearly identical descriptors.
  for (var channel = 0u; channel < CHANNEL_COUNT; channel++) {
    let queryUnitValue = queryDescriptor[channel] / queryNorm;
    let candidateUnitValue = readChannelB(footprint, channel) / candidateNorm;
    let difference = queryUnitValue - candidateUnitValue;
    distanceSquared = fma(difference, difference, distanceSquared);
  }
  return CandidateScore(min(distanceSquared, MAXIMUM_DISTANCE_SQUARED), cosine);
}
`;
}

function getCentreResizeWGSL(
  viewA: GPUEpipolarFeatureSearchGrid,
  viewB: GPUEpipolarFeatureSearchGrid,
  originalGrids: NonNullable<GPUEpipolarFeatureSearchProps['originalImageGrids']>
): string {
  const inverseScaleX = originalGrids.viewB.width / viewB.width;
  const inverseScaleY = originalGrids.viewB.height / viewB.height;
  const shift = (scale: number) => pixelEdgeToCentre(pixelCentreToEdge(0) * scale);
  const vector = (horizontal: number, vertical: number) =>
    `vec2f(${getWGSLFloatLiteral(horizontal)}, ${getWGSLFloatLiteral(vertical)})`;
  return /* wgsl */ `
const INVERSE_SCALE_B = ${vector(inverseScaleX, inverseScaleY)};
const INVERSE_SHIFT_B = ${vector(shift(inverseScaleX), shift(inverseScaleY))};

fn getFeaturePatchPositionA(pixel: vec2f) -> vec2f {
  let patchCount = ${vector(viewA.width / viewA.patchSize, viewA.height / viewA.patchSize)};
  let originalSize = ${vector(originalGrids.viewA.width, originalGrids.viewA.height)};
  // In patch units, the half-pixel resize uses the patch count as its destination size.
  // Form the numerator with exact integer counts and half-integer offsets before division.
  let numerator = fma(pixel, patchCount, (patchCount - originalSize) * 0.5);
  let patchPosition = numerator / originalSize;
  let nearestPatch = round(patchPosition);
  // Check in numerator units before the quotient can put an exact centre on the wrong side.
  return select(patchPosition, nearestPatch, numerator == nearestPatch * originalSize);
}
`;
}

function getFeatureSamplingWGSL(
  view: 'A' | 'B',
  grid: GPUEpipolarFeatureSearchGrid,
  usesOriginalImageGrids = false
): string {
  const {width, height, patchSize, patchValidity} = grid;
  // Patch zero is centred at (patchSize - 1) / 2 in integer-centred feature image pixels.
  const patchPosition = usesOriginalImageGrids
    ? 'getFeaturePatchPositionA(pixel)'
    : `(pixel - vec2f((${patchSize}.0 - 1.0) * 0.5)) / ${patchSize}.0`;
  return /* wgsl */ `
fn getFootprint${view}(pixel: vec2f) -> PatchFootprint {
  return getPatchFootprint(${patchPosition}, vec2u(${width / patchSize}u, ${height / patchSize}u));
}
fn isUsableFootprint${view}(footprint: PatchFootprint) -> bool {
  ${
    patchValidity
      ? /* wgsl */ `
  for (var corner = 0u; corner < 4u; corner++) {
    if (footprint.weights[corner] > 0.0 &&
        patchValidity${view}[patchValidity${view}Offset + footprint.patches[corner]] == 0u) {
      return false;
    }
  }`
      : '_ = footprint;'
  }
  return true;
}
fn readChannel${view}(footprint: PatchFootprint, channel: u32) -> f32 {
  var value = 0.0;
  for (var corner = 0u; corner < 4u; corner++) {
    let weight = footprint.weights[corner];
    if (weight > 0.0) {
      let word = embeddings${view}Offset + footprint.patches[corner] * CHANNEL_COUNT + channel;
      let component = embeddings${view}[word];
      if (!isFiniteValue(component) || abs(component) > MAXIMUM_COMPONENT) {
        return getNaN();
      }
      value = fma(weight, component, value);
    }
  }
  return value;
}
`;
}

export function getEpipolarFeatureSearchBody(hasEpipolarLines: boolean): string {
  return /* wgsl */ `
// One workgroup per query, including a uniform guard for any padded workgroups.
if (workgroupIndex >= INVOCATION_COUNT / LANE_COUNT) {
  return;
}
let queryWord = queryPixelsOffset + 2u * workgroupIndex;
let queryPixel = vec2f(queryPixels[queryWord], queryPixels[queryWord + 1u]);
${
  hasEpipolarLines
    ? 'let segment = getSearchSegment(queryPixel, workgroupIndex, 1.0);'
    : `let maximumRatio = parameters[parametersOffset + 9u];
let segment = getSearchSegment(queryPixel, workgroupIndex, maximumRatio);`
}

var candidateCount = 0u;
if (segment.status == FOUND) {
  let footprint = getFootprintA(queryPixel);
  if (isUsableFootprintA(footprint)) {
    candidateCount = select(STEP_COUNT, 1u, all(segment.first == segment.last));
    for (var channel = localInvocationIndex; channel < CHANNEL_COUNT; channel += LANE_COUNT) {
      queryDescriptor[channel] = readChannelA(footprint, channel);
    }
  }
}
workgroupBarrier();
for (var step = localInvocationIndex; step < candidateCount; step += LANE_COUNT) {
  let pixel = getSegmentPixel(segment, step);
  var score = CandidateScore(INVALID_DISTANCE, 0.0);
  // A sub-ULP interval may round consecutive samples to the same pixel. Count it once.
  if (step == 0u || any(pixel != getSegmentPixel(segment, step - 1u))) {
    score = scoreCandidate(pixel);
  }
  candidateScores[step] = score;
}
workgroupBarrier();

if (localInvocationIndex == 0u) {
  var result = vec4f(getNaN());
  var rowStatus = select(segment.status, NO_FEATURE, segment.status == FOUND);
  var bestStep = 0u;
  var bestDistance = INVALID_DISTANCE;
  // This is a bounded local ranking of at most maximumSteps scores in one workgroup.
  // Strict comparisons preserve increasing sample-index order when distances tie.
  for (var step = 0u; step < candidateCount; step++) {
    let distanceSquared = candidateScores[step].distanceSquared;
    if (distanceSquared < bestDistance) {
      bestDistance = distanceSquared;
      bestStep = step;
    }
  }
  if (bestDistance < INVALID_DISTANCE) {
    let bestPixel = getSegmentPixel(segment, bestStep);
    let secondDistance = min(
      getRunnerUpOnSide(segment, bestPixel, bestStep, -1, bestStep),
      getRunnerUpOnSide(segment, bestPixel, bestStep, 1, candidateCount - bestStep - 1u)
    );
    var ratio = getNaN();
    rowStatus = FOUND;
    if (secondDistance < INVALID_DISTANCE) {
      ratio = 1.0;
      if (bestDistance != secondDistance) {
        ratio = bestDistance / secondDistance;
      }
      ${
        hasEpipolarLines
          ? ''
          : `if (ratio >= maximumRatio) {
        rowStatus = AMBIGUOUS;
      }`
      }
    }
    result = vec4f(bestPixel, candidateScores[bestStep].cosine, ratio);
  }
  let outputWord = matchOutputOffset + 4u * workgroupIndex;
  matchOutput[outputWord] = result.x;
  matchOutput[outputWord + 1u] = result.y;
  matchOutput[outputWord + 2u] = result.z;
  matchOutput[outputWord + 3u] = result.w;
  matchStatusOutput[matchStatusOutputOffset + workgroupIndex] = rowStatus;
}
`;
}

// A separate pass leaves the search within the portable eight storage bindings even with both
// patch validity views. The threshold remains a replayable GPU word in both geometry modes.
export const EPIPOLAR_LINE_CLASSIFICATION_WGSL = {
  declarations: GET_NAN_WGSL + IS_FINITE_VALUE_WGSL,
  body: /* wgsl */ `
let maximumRatio = parameters[parametersOffset];
let outputWord = matchOutputOffset + 4u * index;
let statusWord = matchStatusOutputOffset + index;
if (!isFiniteValue(maximumRatio) || maximumRatio < 0.0 || maximumRatio > 1.0) {
  let missing = getNaN();
  matchOutput[outputWord] = missing;
  matchOutput[outputWord + 1u] = missing;
  matchOutput[outputWord + 2u] = missing;
  matchOutput[outputWord + 3u] = missing;
  matchStatusOutput[statusWord] = ${EPIPOLAR_FEATURE_SEARCH_STATUS.noFeature}u;
} else if (matchStatusOutput[statusWord] == ${EPIPOLAR_FEATURE_SEARCH_STATUS.found}u) {
  let ratio = matchOutput[outputWord + 3u];
  if (isFiniteValue(ratio) && ratio >= maximumRatio) {
    matchStatusOutput[statusWord] = ${EPIPOLAR_FEATURE_SEARCH_STATUS.ambiguous}u;
  }
}
`
};
