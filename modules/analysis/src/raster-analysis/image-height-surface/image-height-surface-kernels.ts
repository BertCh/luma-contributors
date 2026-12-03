// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  GPU_IMAGE_HEIGHT_SURFACE_MAXIMUM_ANCHOR_COUNT,
  GPU_IMAGE_HEIGHT_SURFACE_PARAMETER_LENGTH
} from './image-height-surface-parameters';

/** Ready, predictor origin/span/mean, mean inverse depth, slope, inverse depth scale. */
export const HEIGHT_SURFACE_CALIBRATION_WORD_COUNT = 7;

export function getHeightSurfaceProjectionWGSL(
  imageWidth: number,
  cellWidth: number,
  cellHeight: number
): string {
  return /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
const IMAGE_WIDTH = ${imageWidth}u;
const CELL_WIDTH = ${cellWidth}u;
const CELL_HEIGHT = ${cellHeight}u;
const MISSING_CELL = 0xffffffffu;

fn getParameter(word: u32) -> f32 {
  return parameters[parametersOffset + word];
}

fn getParameterVector(word: u32) -> vec3f {
  return vec3f(getParameter(word), getParameter(word + 1u), getParameter(word + 2u));
}

fn getRay(imagePixel: u32) -> vec3f {
  let pixelColumn = f32(imagePixel % IMAGE_WIDTH) + 0.5;
  let pixelRow = f32(imagePixel / IMAGE_WIDTH) + 0.5;
  return getParameterVector(3u) +
    (pixelColumn - getParameter(12u)) * getParameterVector(6u) +
    (pixelRow - getParameter(13u)) * getParameterVector(9u);
}

fn depthInRange(cameraDepth: f32) -> bool {
  return isFiniteValue(cameraDepth) &&
    cameraDepth >= getParameter(14u) && cameraDepth <= getParameter(15u);
}

fn getCell(ray: vec3f, cameraDepth: f32) -> u32 {
  let location = getParameterVector(0u).xy + cameraDepth * ray.xy;
  if (!isFiniteValue(location.x) || !isFiniteValue(location.y) ||
      any(location < vec2f(0.0)) ||
      any(location >= vec2f(f32(CELL_WIDTH), f32(CELL_HEIGHT)))) {
    return MISSING_CELL;
  }
  let cell = vec2u(floor(location));
  return cell.y * CELL_WIDTH + cell.x;
}
`;
}

export function getHeightSurfacePreparationBody(hasInputComplete: boolean): string {
  return /* wgsl */ `
state[stateOffset] = 0.0;
${hasInputComplete ? 'if (inputComplete[inputCompleteOffset] != 1u) { return; }' : ''}
for (var word = 0u; word < ${GPU_IMAGE_HEIGHT_SURFACE_PARAMETER_LENGTH}u; word++) {
  if (!isFiniteValue(getParameter(word))) { return; }
}
if (getParameter(14u) < 0x1p-126f || getParameter(15u) > 0x1p126f ||
    getParameter(14u) >= getParameter(15u)) { return; }
let forward = getParameterVector(3u);
let right = getParameterVector(6u);
let down = getParameterVector(9u);
let forwardMagnitude = max(max(abs(forward.x), abs(forward.y)), abs(forward.z));
let rightMagnitude = max(max(abs(right.x), abs(right.y)), abs(right.z));
let downMagnitude = max(max(abs(down.x), abs(down.y)), abs(down.z));
if (min(min(forwardMagnitude, rightMagnitude), downMagnitude) < 0x1p-126f) { return; }
// Scale each vector before the determinant so grid units and focal length cannot overflow it.
let basisVolume = dot(
  forward / forwardMagnitude, cross(right / rightMagnitude, down / downMagnitude)
);
if (!isFiniteValue(basisVolume) || abs(basisVolume) <= 0x1p-20f) { return; }
`;
}

export function getHeightSurfaceAnchorWGSL(anchorCount: number, imagePixelCount: number): string {
  return /* wgsl */ `
const ANCHOR_COUNT = ${anchorCount}u;
const MAXIMUM_ANCHORS = ${GPU_IMAGE_HEIGHT_SURFACE_MAXIMUM_ANCHOR_COUNT}u;
const IMAGE_PIXEL_COUNT = ${imagePixelCount}u;
const TERRAIN_CELL_COUNT = CELL_WIDTH * CELL_HEIGHT;

fn getAnchor(anchorIndex: u32) -> vec2f {
  let anchorWord = anchorsOffset + 2u * anchorIndex;
  let imagePixel = anchors[anchorWord];
  let terrainCell = anchors[anchorWord + 1u];
  if (imagePixel >= IMAGE_PIXEL_COUNT || terrainCell >= TERRAIN_CELL_COUNT) {
    return vec2f(0.0);
  }
  if (depthValidity[depthValidityOffset + imagePixel] == 0u ||
      terrainValidity[terrainValidityOffset + terrainCell] == 0u) { return vec2f(0.0); }
  let prediction = depth[depthOffset + imagePixel];
  let ground = terrain[terrainOffset + terrainCell];
  if (!isFiniteValue(prediction) || !isFiniteValue(ground)) {
    return vec2f(0.0);
  }
  let ray = getRay(imagePixel);
  if (!isFiniteValue(ray.z) || ray.z == 0.0) { return vec2f(0.0); }
  // The camera-depth parameter is optical-axis z, so the ray is intentionally unnormalized.
  let cameraDepth = (ground - getParameter(2u)) / ray.z;
  if (!depthInRange(cameraDepth) || getCell(ray, cameraDepth) != terrainCell) {
    return vec2f(0.0);
  }
  return vec2f(prediction, 1.0 / cameraDepth);
}
`;
}

export const HEIGHT_SURFACE_FIT_BODY = /* wgsl */ `
// Compact only this bounded control set into private storage before centering the fit.
var pairs: array<vec2f, MAXIMUM_ANCHORS>;
var count = 0u;
var minimumPrediction = 0.0;
var maximumPrediction = 0.0;
var maximumInverse = 0.0;
for (var anchorIndex = 0u; anchorIndex < ANCHOR_COUNT; anchorIndex++) {
  let pair = getAnchor(anchorIndex);
  if (pair.y > 0.0) {
    minimumPrediction = select(min(minimumPrediction, pair.x), pair.x, count == 0u);
    maximumPrediction = select(max(maximumPrediction, pair.x), pair.x, count == 0u);
    maximumInverse = max(maximumInverse, pair.y);
    pairs[count] = pair;
    count++;
  }
}
let predictionSpan = maximumPrediction - minimumPrediction;
if (count < 2u || !isFiniteValue(predictionSpan) || predictionSpan < 0x1p-126f) { return; }
let origin = vec2f(minimumPrediction, 0.0);
let magnitude = vec2f(predictionSpan, maximumInverse);
var mean = vec2f(0.0);
for (var acceptedIndex = 0u; acceptedIndex < count && acceptedIndex < MAXIMUM_ANCHORS; acceptedIndex++) {
  mean += (pairs[acceptedIndex] - origin) / magnitude;
}
mean /= f32(count);
var variance = 0.0;
var covariance = 0.0;
for (var acceptedIndex = 0u; acceptedIndex < count && acceptedIndex < MAXIMUM_ANCHORS; acceptedIndex++) {
  let centered = (pairs[acceptedIndex] - origin) / magnitude - mean;
  variance += centered.x * centered.x;
  covariance += centered.x * centered.y;
}
if (variance <= 0.0 || covariance <= 0.0) { return; }
state[stateOffset + 1u] = minimumPrediction;
state[stateOffset + 2u] = predictionSpan;
state[stateOffset + 3u] = mean.x;
state[stateOffset + 4u] = mean.y;
state[stateOffset + 5u] = covariance / variance;
state[stateOffset + 6u] = maximumInverse;
state[stateOffset] = 1.0;
`;

export const HEIGHT_SURFACE_RELATIVE_INVERSE_WGSL = /* wgsl */ `let normalized = (prediction - state[stateOffset + 1u]) / state[stateOffset + 2u];
let centered = normalized - state[stateOffset + 3u];
let scaledInverse = state[stateOffset + 4u] + centered * state[stateOffset + 5u];
let inverseDepth = scaledInverse * state[stateOffset + 6u];`;

export function getHeightSurfaceScatterBody(relative: boolean): string {
  return /* wgsl */ `
if (state[stateOffset] != 1.0 || depthValidity[depthValidityOffset + index] == 0u) { return; }
let prediction = depth[depthOffset + index];
if (!isFiniteValue(prediction)) { return; }
${
  relative
    ? `${HEIGHT_SURFACE_RELATIVE_INVERSE_WGSL}
if (!isFiniteValue(inverseDepth) || inverseDepth < 0x1p-126f) { return; }
let cameraDepth = 1.0 / inverseDepth;`
    : 'let cameraDepth = prediction;'
}
if (!depthInRange(cameraDepth)) { return; }
let ray = getRay(index);
let cell = getCell(ray, cameraDepth);
if (cell == MISSING_CELL) { return; }
if (terrainValidity[terrainValidityOffset + cell] == 0u) { return; }
let ground = terrain[terrainOffset + cell];
if (!isFiniteValue(ground)) { return; }
// Compute the z offset from ground with the vertical datum already cancelled.
let heightAboveGround = (getParameter(2u) - ground) + cameraDepth * ray.z;
if (!isFiniteValue(heightAboveGround)) { return; }
// Nonnegative float bits have uint order. Bias by one to keep valid zero distinct from no hit.
var key = 1u;
if (heightAboveGround > 0.0) { key += bitcast<u32>(heightAboveGround); }
atomicMax(&maximumKey[maximumKeyOffset + cell], key);
`;
}

export const HEIGHT_SURFACE_PUBLISH_DECLARATIONS = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${GET_NAN_WGSL}
`;

export function getHeightSurfaceBandCalibrationBody(hasValidity: boolean): string {
  return /* wgsl */ `
let raw = sourceValues[sourceValuesOffset + index];
let scale = calibration[calibrationOffset];
let offset = calibration[calibrationOffset + 1u];
let sentinel = calibration[calibrationOffset + 2u];
let usable = isFiniteValue(raw) && isFiniteValue(scale) && isFiniteValue(offset) &&
  (!isFiniteValue(sentinel) || raw != sentinel)
  ${hasValidity ? '&& sourceValidity[sourceValidityOffset + index] != 0u' : ''};
var result = getNaN();
var valid = false;
if (usable) {
  let calibrated = raw * scale + offset;
  valid = isFiniteValue(calibrated);
  if (valid) { result = calibrated; }
}
normalizedValues[normalizedValuesOffset + index] = result;
normalizedValidity[normalizedValidityOffset + index] = u32(valid);
`;
}

export function getNadirHeightSurfaceBody(hasInputComplete: boolean): string {
  return /* wgsl */ `
let complete = ${hasInputComplete ? 'inputComplete[inputCompleteOffset] == 1u' : 'true'};
let prediction = head[headOffset + index];
let usable = complete && headValidity[headValidityOffset + index] != 0u && isFiniteValue(prediction);
heights[heightsOffset + index] = select(getNaN(), select(0.0, prediction, prediction > 0.0), usable);
validity[validityOffset + index] = u32(usable);
if (index == 0u) {
  outputComplete[outputCompleteOffset] = u32(complete);
  approximation[approximationOffset] = 0u;
}
`;
}

export function getObliqueHeightSurfacePublishBody(hasUnresolvedControls: boolean): string {
  return /* wgsl */ `
let key = maximumKey[maximumKeyOffset + index];
var result = getNaN();
if (key != 0u) { result = bitcast<f32>(key - 1u); }
heights[heightsOffset + index] = result;
validity[validityOffset + index] = u32(key != 0u);
if (index == 0u) {
  let complete = u32(state[stateOffset] == 1.0);
  outputComplete[outputCompleteOffset] = ${hasUnresolvedControls ? 'complete * u32(unresolvedCount[unresolvedCountOffset] == 0u)' : 'complete'};
  approximation[approximationOffset] = complete;
}
`;
}
