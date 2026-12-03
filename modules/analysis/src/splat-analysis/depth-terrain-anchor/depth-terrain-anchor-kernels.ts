// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {PINHOLE_CAMERA_RAY_WGSL} from './depth-terrain-anchor-camera-wgsl';
import {
  ANCHOR_PARAMETER,
  CAMERA_ROTATION_TOLERANCE,
  GPU_DEPTH_TERRAIN_ANCHOR_PARAMETER_LENGTH,
  MINIMUM_NORMAL_FLOAT,
  NO_RESIDUAL_CUTOFF
} from './depth-terrain-anchor-parameters';
import {GPU_DEPTH_TERRAIN_PIXEL_CLASS} from './depth-terrain-pixel-class';

export const PARAMETER_ACCESS = /* wgsl */ `
fn parameter(slot: u32) -> f32 { return parameters[parametersOffset + slot]; }

fn getParameterVector(slot: u32) -> vec3f {
  return vec3f(parameter(slot), parameter(slot + 1u), parameter(slot + 2u));
}
`;

export const ANCHOR_NUMERICS = /* wgsl */ `
${GET_NAN_WGSL}
${IS_FINITE_VALUE_WGSL}
const MINIMUM_NORMAL = ${getWGSLFloatLiteral(MINIMUM_NORMAL_FLOAT)};
const MISSING = 0xffffffffu;

fn positiveNormal(value: f32) -> bool {
  return value >= MINIMUM_NORMAL && isFiniteValue(value);
}

fn isNonnegativeRange(value: f32) -> bool {
  return value >= 0.0 && isFiniteValue(value);
}

fn finiteVector(value: vec3f) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y) && isFiniteValue(value.z);
}
`;

export const RANGES = /* wgsl */ `
fn predictedLogBounds() -> vec2f {
  return log(vec2f(parameter(${ANCHOR_PARAMETER.minimumPredictedRange}u),
                   parameter(${ANCHOR_PARAMETER.maximumPredictedRange}u)));
}
fn terrainLogBounds() -> vec2f {
  return log(terrainMetricBounds());
}
fn terrainMetricBounds() -> vec2f {
  return vec2f(parameter(${ANCHOR_PARAMETER.minimumTerrainRange}u),
               parameter(${ANCHOR_PARAMETER.maximumTerrainRange}u));
}
`;

export const ANCHOR_CAMERA_DECLARATIONS = /* wgsl */ `
${ANCHOR_NUMERICS}
${PARAMETER_ACCESS}
${PINHOLE_CAMERA_RAY_WGSL}
fn getCameraRay(pixel: vec2u) -> ScaledPinholeRay {
  let image = vec2f(pixel) + vec2f(0.5);
  let principal = vec2f(parameter(${ANCHOR_PARAMETER.principalX}u), parameter(${ANCHOR_PARAMETER.principalY}u));
  let focal = vec2f(parameter(${ANCHOR_PARAMETER.focalX}u), parameter(${ANCHOR_PARAMETER.focalY}u));
  return getScaledPinholeRay(image, principal, focal, parameter(${ANCHOR_PARAMETER.skew}u));
}

fn toEnu(direction: vec3f) -> vec3f {
  return vec3f(
    dot(getParameterVector(${ANCHOR_PARAMETER.cameraToEnu}u), direction),
    dot(getParameterVector(${ANCHOR_PARAMETER.cameraToEnu + 3}u), direction),
    dot(getParameterVector(${ANCHOR_PARAMETER.cameraToEnu + 6}u), direction)
  );
}
`;

export const FRAME_DECLARATIONS = /* wgsl */ `
${ANCHOR_CAMERA_DECLARATIONS}
${RANGES}
override HAS_MODEL_COMPLETE: bool;
override HAS_TERRAIN_COMPLETE: bool;
`;

export const VALIDATE_FRAME = /* wgsl */ `
frame[frameOffset] = 0u;
if ((HAS_MODEL_COMPLETE && modelComplete[modelCompleteOffset] == 0u) ||
    (HAS_TERRAIN_COMPLETE && terrainComplete[terrainCompleteOffset] == 0u)) { return; }
for (var slot = 0u; slot < ${GPU_DEPTH_TERRAIN_ANCHOR_PARAMETER_LENGTH}u; slot++) {
  if (!isFiniteValue(parameter(slot))) { return; }
}
let tolerance = ${getWGSLFloatLiteral(CAMERA_ROTATION_TOLERANCE)};
let right = toEnu(vec3f(1.0, 0.0, 0.0));
let down = toEnu(vec3f(0.0, 1.0, 0.0));
let forward = toEnu(vec3f(0.0, 0.0, 1.0));
if (!(abs(length(right) - 1.0) <= tolerance && abs(length(down) - 1.0) <= tolerance &&
      abs(dot(right, down)) <= tolerance && length(cross(right, down) - forward) <= tolerance)) {
  return;
}
let edgeRatio = parameter(${ANCHOR_PARAMETER.edgeRatio}u);
let cutoff = parameter(${ANCHOR_PARAMETER.maximumCorrectionLogResidual}u);
let sampleHalves = vec2f(parameter(${ANCHOR_PARAMETER.minimumBinSamplesLow}u),
                        parameter(${ANCHOR_PARAMETER.minimumBinSamplesHigh}u));
if (any(sampleHalves < vec2f(0.0)) || any(sampleHalves > vec2f(65535.0)) ||
    any(floor(sampleHalves) != sampleHalves) || all(sampleHalves == vec2f(0.0))) { return; }
if (!positiveNormal(parameter(${ANCHOR_PARAMETER.focalX}u)) ||
    !positiveNormal(parameter(${ANCHOR_PARAMETER.focalY}u)) ||
    !positiveNormal(parameter(${ANCHOR_PARAMETER.minimumPredictedRange}u)) ||
    !positiveNormal(parameter(${ANCHOR_PARAMETER.minimumTerrainRange}u)) ||
    parameter(${ANCHOR_PARAMETER.maximumPredictedRange}u) <= parameter(${ANCHOR_PARAMETER.minimumPredictedRange}u) ||
    parameter(${ANCHOR_PARAMETER.maximumTerrainRange}u) <= parameter(${ANCHOR_PARAMETER.minimumTerrainRange}u) ||
    !positiveNormal(parameter(${ANCHOR_PARAMETER.nearRadius}u)) ||
    !positiveNormal(parameter(${ANCHOR_PARAMETER.sigmaFraction}u)) ||
    !positiveNormal(parameter(${ANCHOR_PARAMETER.flatFraction}u)) ||
    parameter(${ANCHOR_PARAMETER.flatFraction}u) > 1.0 ||
    parameter(${ANCHOR_PARAMETER.maximumStretch}u) < 1.0 ||
    parameter(${ANCHOR_PARAMETER.opacity}u) < 0.0 || parameter(${ANCHOR_PARAMETER.opacity}u) > 1.0 ||
    parameter(${ANCHOR_PARAMETER.objectMargin}u) < 0.0 || parameter(${ANCHOR_PARAMETER.objectMargin}u) > 1.0 ||
    parameter(${ANCHOR_PARAMETER.minimumObjectGap}u) < 0.0 ||
    parameter(${ANCHOR_PARAMETER.correctionSigma}u) < 0.25 ||
    (cutoff < 0.0 && cutoff != ${NO_RESIDUAL_CUTOFF}.0) ||
    parameter(${ANCHOR_PARAMETER.minimumCorrectionWeight}u) < 0.0 ||
    parameter(${ANCHOR_PARAMETER.minimumCorrectionWeight}u) > 1.0 ||
    (edgeRatio != 0.0 && edgeRatio < 1.0)) { return; }
let predicted = predictedLogBounds();
let terrain = terrainLogBounds();
frame[frameOffset] = u32(predicted.x < predicted.y && terrain.x < terrain.y);
`;

export const SAMPLE_FLAG_DECLARATIONS = /* wgsl */ `
const SKY_FLAG = 1u;
const OBJECT_FLAG = 2u;
const INACTIVE_FLAG = 4u;
`;

export const MASK_TERRAIN_RANGE = /* wgsl */ `
maskedTerrain[maskedTerrainOffset + index] = select(
  getNaN(), terrainRange[terrainRangeOffset + index], terrainValidity[terrainValidityOffset + index] != 0u
);
`;

export const PREPARE_DECLARATIONS = /* wgsl */ `
${ANCHOR_CAMERA_DECLARATIONS}
${RANGES}
${SAMPLE_FLAG_DECLARATIONS}
override IMAGE_WIDTH: u32;
override HAS_SKY: bool;
override HAS_OBJECTS: bool;
`;

/** One pixel record contains log predicted ray, log DEM range, class flags and exact DEM range. */
export const PREPARE_PIXELS = /* wgsl */ `
let base = preparedOffset + 4u * index;
prepared[base] = getNaN();
prepared[base + 1u] = getNaN();
prepared[base + 2u] = f32(INACTIVE_FLAG);
prepared[base + 3u] = getNaN();
if (frame[frameOffset] == 0u) { return; }
prepared[base + 2u] = 0.0;
if (HAS_SKY && sky[skyOffset + index] != 0u) {
  prepared[base + 2u] = f32(SKY_FLAG);
  return;
}
let terrainValue = terrainRange[terrainRangeOffset + index];
if (isNonnegativeRange(terrainValue)) {
  prepared[base + 3u] = terrainValue;
  let bounds = terrainMetricBounds();
  if (terrainValue >= bounds.x && terrainValue <= bounds.y) {
    prepared[base + 1u] = log(terrainValue);
  }
}
if (HAS_OBJECTS && objects[objectsOffset + index] != 0u) {
  prepared[base + 2u] = f32(OBJECT_FLAG);
}
let depth = predictedDepth[predictedDepthOffset + index];
if (modelValidity[modelValidityOffset + index] == 0u || !positiveNormal(depth)) { return; }
let ray = getCameraRay(vec2u(index % IMAGE_WIDTH, index / IMAGE_WIDTH));
let rayLength = length(ray.components);
if (ray.exponent == 0) {
  prepared[base] = log(depth) + log(rayLength);
} else {
  let depthParts = frexp(depth);
  prepared[base] = log(depthParts.fract * rayLength) +
    f32(depthParts.exp + ray.exponent) * 0.6931471805599453;
}
`;

export const GAUSSIAN_DECLARATIONS = /* wgsl */ `
${PARAMETER_ACCESS}
override RADIUS: u32;
`;

export const GAUSSIAN_TAPS = /* wgsl */ `
if (frame[frameOffset] == 0u) {
  taps[tapsOffset + index] = f32(index == RADIUS);
  return;
}
let sigma = parameter(${ANCHOR_PARAMETER.correctionSigma}u);
let distance = f32(i32(index) - i32(RADIUS)) / sigma;
taps[tapsOffset + index] = exp(-0.5 * distance * distance);
`;

export const NORMALIZE_GAUSSIAN_TAPS = /* wgsl */ `
normalizedTaps[normalizedTapsOffset + index] = taps[tapsOffset + index] / weightSum[weightSumOffset];
`;

export const FULL_SUPPORT_DECLARATIONS = /* wgsl */ `
${PARAMETER_ACCESS}
override AXIS_LENGTH: u32;
override AXIS_STRIDE: u32;
override SHIFT: u32;
`;

// Each pass combines two overlapping spans to cover as many as twice the previous span's seeds.
export const EXPAND_FULL_SUPPORT = /* wgsl */ `
if (parameter(${ANCHOR_PARAMETER.minimumCorrectionWeight}u) != 1.0) { return; }
let coordinate = (index / AXIS_STRIDE) % AXIS_LENGTH;
var covered = false;
if (coordinate + SHIFT < AXIS_LENGTH) {
  covered = spans[spansOffset + index] != 0.0 &&
    spans[spansOffset + index + SHIFT * AXIS_STRIDE] != 0.0;
}
coverage[coverageOffset + index] = f32(covered);
`;

const {Sky, Terrain, Object: ObjectClass, Far, Unknown} = GPU_DEPTH_TERRAIN_PIXEL_CLASS;
export const CLASS_DECLARATIONS = /* wgsl */ `
${ANCHOR_NUMERICS}
const SKY = ${Sky}u;
const TERRAIN = ${Terrain}u;
const OBJECT = ${ObjectClass}u;
const FAR = ${Far}u;
const UNKNOWN = ${Unknown}u;
`;

export const CLASSIFY_DECLARATIONS = /* wgsl */ `
${CLASS_DECLARATIONS}
${PARAMETER_ACCESS}
${SAMPLE_FLAG_DECLARATIONS}
override HAS_SKY: bool;
override CORRECTION_RADIUS: u32;
override IMAGE_WIDTH: u32;
override FULL_FOOTPRINT_FITS: bool;

fn hasFullCorrectionSupport(index: u32) -> bool {
  if (CORRECTION_RADIUS == 0u) { return true; }
  let column = index % IMAGE_WIDTH;
  let row = index / IMAGE_WIDTH;
  if (!FULL_FOOTPRINT_FITS || column < CORRECTION_RADIUS || row < CORRECTION_RADIUS) {
    return false;
  }
  let start = (row - CORRECTION_RADIUS) * IMAGE_WIDTH + column - CORRECTION_RADIUS;
  return fullSupport[fullSupportOffset + start] != 0.0;
}
`;

/** Rigi's split, with a DEM-only fallback whenever the scene has no usable curve. */
export const CLASSIFY_PIXELS = /* wgsl */ `
let base = preparedOffset + 4u * index;
let destination = pixelsOffset + 4u * index;
var classification = UNKNOWN;
var range = getNaN();
var correction = 1.0;
var hasAnchoredRange = false;
let flags = u32(prepared[base + 2u]);
let modelValid = isFiniteValue(prepared[base]);
let terrain = prepared[base + 3u];
let terrainValid = isNonnegativeRange(terrain);
let nearRadius = parameter(${ANCHOR_PARAMETER.nearRadius}u);
if ((flags & INACTIVE_FLAG) == 0u) {
  let hasFit = complete[completeOffset] != 0u;
  var logCorrection = 0.0;
  var useCorrection = false;
  if (hasFit) {
    let support = denominator[denominatorOffset + index];
    let minimumWeight = parameter(${ANCHOR_PARAMETER.minimumCorrectionWeight}u);
    if (support > 0.0 && ((minimumWeight < 1.0 && support >= minimumWeight) ||
        (minimumWeight == 1.0 && hasFullCorrectionSupport(index)))) {
      useCorrection = true;
      logCorrection = numerator[numeratorOffset + index] / support;
    }
    let candidateCorrection = exp(logCorrection);
    correction = select(getNaN(), candidateCorrection, positiveNormal(candidateCorrection));
  }
  if ((flags & SKY_FLAG) != 0u) {
    classification = SKY;
  } else if (!modelValid) {
    if (terrainValid) {
      classification = FAR;
      range = terrain;
    } else if (!HAS_SKY) {
      classification = SKY;
    }
  } else if (!hasFit) {
    if (terrainValid) {
      classification = select(FAR, TERRAIN, terrain <= nearRadius);
      range = terrain;
    }
  } else {
    var candidateRange = terrain;
    if (CORRECTION_RADIUS != 0u || !useCorrection) {
      candidateRange = exp(curveByPixel[curveByPixelOffset + index] + logCorrection);
    }
    if (positiveNormal(candidateRange)) {
      range = candidateRange;
      hasAnchoredRange = true;
      if ((flags & OBJECT_FLAG) != 0u) {
        classification = OBJECT;
      } else if (range > nearRadius) {
        classification = FAR;
      } else if (!terrainValid ||
          (range < terrain * (1.0 - parameter(${ANCHOR_PARAMETER.objectMargin}u)) &&
           terrain - range >= parameter(${ANCHOR_PARAMETER.minimumObjectGap}u))) {
        classification = OBJECT;
      } else {
        classification = TERRAIN;
      }
    }
  }
}
pixels[destination] = range;
pixels[destination + 1u] = correction;
pixels[destination + 2u] = f32(classification);
pixels[destination + 3u] = f32(hasAnchoredRange);
`;

export const PUBLISH_PIXELS = /* wgsl */ `
let base = pixelsOffset + 4u * index;
range[rangeOffset + index] = pixels[base];
correction[correctionOffset + index] = pixels[base + 1u];
pixelClasses[pixelClassesOffset + index] = u32(pixels[base + 2u]);
validity[validityOffset + index] = u32(isNonnegativeRange(pixels[base]));
`;
