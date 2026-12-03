// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import {
  GET_NAN_WGSL,
  GET_ORDERED_KEY_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {
  GPU_SPLAT_TRAINING_WEIGHT_LENGTH,
  SPLAT_TRAINING_MAXIMUM_COLOR_MAGNITUDE,
  SPLAT_TRAINING_MAXIMUM_LOG_DIAGONAL_MAGNITUDE,
  SPLAT_TRAINING_MAXIMUM_LOGIT_MAGNITUDE,
  SPLAT_TRAINING_MAXIMUM_MEAN_MAGNITUDE,
  SPLAT_TRAINING_MAXIMUM_SKEW_MAGNITUDE,
  SPLAT_TRAINING_PARTIAL_LENGTH,
  SPLAT_TRAINING_PROJECTED_LENGTH,
  SPLAT_TRAINING_SUPPORT_SIGMA,
  SPLAT_TRAINING_TAPE_LENGTH,
  SPLAT_TRAINING_TILE_SIZE
} from './splat-training-parameters';

const TRAINING_LAYOUT_WGSL = /* wgsl */ `
const WEIGHT_LENGTH: u32 = ${GPU_SPLAT_TRAINING_WEIGHT_LENGTH}u;
const PROJECTED_LENGTH: u32 = ${SPLAT_TRAINING_PROJECTED_LENGTH}u;
const PARTIAL_LENGTH: u32 = ${SPLAT_TRAINING_PARTIAL_LENGTH}u;
const TILE_SIZE: u32 = ${SPLAT_TRAINING_TILE_SIZE}u;
const SUPPORT_SIGMA: f32 = ${SPLAT_TRAINING_SUPPORT_SIGMA}.0;
const MISSING_SLOT: u32 = 0xffffffffu;
`;

export const PREPARE_SPLATS_WGSL = /* wgsl */ `
${TRAINING_LAYOUT_WGSL}
${GET_ORDERED_KEY_WGSL}
${IS_FINITE_VALUE_WGSL}

fn inMagnitude(value: f32, limit: f32) -> bool {
  return isFiniteValue(value) && abs(value) <= limit;
}
`;

export const PREPARE_SPLATS_BODY = /* wgsl */ `
  let firstWord = weightsOffset + index * WEIGHT_LENGTH;
  let color = vec3f(weights[firstWord], weights[firstWord + 1u], weights[firstWord + 2u]);
  let logit = weights[firstWord + 3u];
  let mean = vec2f(weights[firstWord + 4u], weights[firstWord + 5u]);
  let logDiagonalX = weights[firstWord + 6u];
  let skew = weights[firstWord + 7u];
  let logDiagonalY = weights[firstWord + 8u];
  let depth = depths[depthsOffset + index];
  let valid = isFiniteValue(depth) &&
    inMagnitude(color.x, ${SPLAT_TRAINING_MAXIMUM_COLOR_MAGNITUDE}.0) &&
    inMagnitude(color.y, ${SPLAT_TRAINING_MAXIMUM_COLOR_MAGNITUDE}.0) &&
    inMagnitude(color.z, ${SPLAT_TRAINING_MAXIMUM_COLOR_MAGNITUDE}.0) &&
    inMagnitude(logit, ${SPLAT_TRAINING_MAXIMUM_LOGIT_MAGNITUDE}.0) &&
    inMagnitude(mean.x, ${SPLAT_TRAINING_MAXIMUM_MEAN_MAGNITUDE}.0) &&
    inMagnitude(mean.y, ${SPLAT_TRAINING_MAXIMUM_MEAN_MAGNITUDE}.0) &&
    inMagnitude(logDiagonalX, ${SPLAT_TRAINING_MAXIMUM_LOG_DIAGONAL_MAGNITUDE}.0) &&
    inMagnitude(skew, ${SPLAT_TRAINING_MAXIMUM_SKEW_MAGNITUDE}.0) &&
    inMagnitude(logDiagonalY, ${SPLAT_TRAINING_MAXIMUM_LOG_DIAGONAL_MAGNITUDE}.0);
  indices[indicesOffset + index] = index;
  invalidSplats[invalidSplatsOffset + index] = select(1u, 0u, valid);
  if (!valid) {
    depthKeys[depthKeysOffset + index] = 0xffffffffu;
    return;
  }
  // Signed zeros are equal depths and must retain source order.
  let depthIsZero = (bitcast<u32>(depth) & 0x7fffffffu) == 0u;
  depthKeys[depthKeysOffset + index] = select(getOrderedKey(depth), 0x80000000u, depthIsZero);
  let opacityTail = exp(-abs(logit));
  let opacityDivisor = 1.0 + opacityTail;
  let smallProbability = opacityTail / opacityDivisor;
  // Subtract the positive branch's complement so it can survive rounding of the divisor to one.
  let opacity = select(smallProbability, 1.0 - smallProbability, logit >= 0.0);
  let row = projectedOffset + index * PROJECTED_LENGTH;
  projected[row] = color.x;
  projected[row + 1u] = color.y;
  projected[row + 2u] = color.z;
  projected[row + 3u] = opacity;
  projected[row + 4u] = mean.x;
  projected[row + 5u] = mean.y;
  projected[row + 6u] = exp(logDiagonalX);
  projected[row + 7u] = skew;
  projected[row + 8u] = exp(logDiagonalY);
  // Equivalent to opacity * (1 - opacity), including when computed opacity rounds to one.
  projected[row + 9u] = opacityTail / (opacityDivisor * opacityDivisor);
  let stagedWord = adamWeightsOffset + index * WEIGHT_LENGTH;
  for (var component = 0u; component < WEIGHT_LENGTH; component++) {
    adamWeights[stagedWord + component] = weights[firstWord + component];
  }
`;

const READ_SPLAT_WGSL = /* wgsl */ `
struct TrainingSplat {
  color: vec3f,
  opacity: f32,
  mean: vec2f,
  cholesky: vec3f,
  opacitySlope: f32,
}

fn readTrainingSplat(row: u32) -> TrainingSplat {
  let word = projectedOffset + row * PROJECTED_LENGTH;
  return TrainingSplat(
    vec3f(projected[word], projected[word + 1u], projected[word + 2u]),
    projected[word + 3u],
    vec2f(projected[word + 4u], projected[word + 5u]),
    vec3f(projected[word + 6u], projected[word + 7u], projected[word + 8u]),
    projected[word + 9u]);
}
`;

const TILE_GEOMETRY_WGSL = /* wgsl */ `
override IMAGE_WIDTH: u32;
override IMAGE_HEIGHT: u32;
override TILE_COLUMNS: u32;
override TILE_CAPACITY: u32;

fn tileOrigin(tile: u32) -> vec2u {
  return vec2u(tile % TILE_COLUMNS, tile / TILE_COLUMNS) * TILE_SIZE;
}
`;

export const BIN_SPLATS_WGSL = /* wgsl */ `
${TRAINING_LAYOUT_WGSL}
${TILE_GEOMETRY_WGSL}
${READ_SPLAT_WGSL}
override SPLAT_COUNT: u32;
`;

export const BIN_SPLATS_BODY = /* wgsl */ `
  let origin = tileOrigin(index);
  let firstCentre = vec2f(origin) + vec2f(0.5);
  let lastCentre = vec2f(min(origin + vec2u(TILE_SIZE), vec2u(IMAGE_WIDTH, IMAGE_HEIGHT))) - vec2f(0.5);
  var stored = 0u;
  var overflow = 0u;
  for (var rank = 0u; rank < SPLAT_COUNT; rank++) {
    let lookup = rankSlotsOffset + index * SPLAT_COUNT + rank;
    rankSlots[lookup] = MISSING_SLOT;
    let row = sortedRows[sortedRowsOffset + rank];
    if (invalidSplats[invalidSplatsOffset + row] != 0u) { continue; }
    let splat = readTrainingSplat(row);
    // Axis extrema of L times the support disk are sigma times the Euclidean row norms.
    // A one-pixel pad makes the broad phase conservative under float32 rounding.
    let radius = SUPPORT_SIGMA * vec2f(splat.cholesky.x, length(splat.cholesky.yz)) + vec2f(1.0);
    if (any(splat.mean + radius < firstCentre) || any(splat.mean - radius > lastCentre)) {
      continue;
    }
    if (stored == TILE_CAPACITY) {
      overflow = 1u;
      continue;
    }
    tileRows[tileRowsOffset + index * TILE_CAPACITY + stored] = row;
    rankSlots[lookup] = stored;
    stored++;
  }
  tileCounts[tileCountsOffset + index] = stored;
  tileOverflow[tileOverflowOffset + index] = overflow;
`;

const EVALUATE_SPLAT_WGSL = /* wgsl */ `
fn getStandardizedOffset(splat: TrainingSplat, centre: vec2f) -> vec2f {
  let displacement = centre - splat.mean;
  let standardizedX = displacement.x / splat.cholesky.x;
  return vec2f(standardizedX, (displacement.y - splat.cholesky.y * standardizedX) / splat.cholesky.z);
}

fn getGaussianFalloff(standardized: vec2f) -> f32 {
  let distanceSquared = dot(standardized, standardized);
  if (distanceSquared > SUPPORT_SIGMA * SUPPORT_SIGMA) { return 0.0; }
  return exp(-0.5 * distanceSquared);
}

fn getTapeWord(pixel: u32, slot: u32) -> u32 {
  return pixelTapeOffset + (pixel * TILE_CAPACITY + slot) * ${SPLAT_TRAINING_TAPE_LENGTH}u;
}
`;

const PIXEL_WALK_WGSL = /* wgsl */ `
${TRAINING_LAYOUT_WGSL}
${READ_SPLAT_WGSL}
${EVALUATE_SPLAT_WGSL}
override IMAGE_WIDTH: u32;
override TILE_COLUMNS: u32;
override TILE_CAPACITY: u32;

fn getPixelCoordinate(pixel: u32) -> vec2u {
  return vec2u(pixel % IMAGE_WIDTH, pixel / IMAGE_WIDTH);
}

fn getTileIndex(coordinate: vec2u) -> u32 {
  let tile = coordinate / vec2u(TILE_SIZE);
  return tile.y * TILE_COLUMNS + tile.x;
}
`;

const READ_TARGET_WGSL = /* wgsl */ `
fn readSupervision(pixel: u32) -> vec3f {
  let word = targetColorsOffset + pixel * 3u;
  return vec3f(targetColors[word], targetColors[word + 1u], targetColors[word + 2u]);
}
`;

export const FORWARD_SPLATS_WGSL = /* wgsl */ `
${PIXEL_WALK_WGSL}
${READ_TARGET_WGSL}
${IS_FINITE_VALUE_WGSL}
${ADDITION_ROUNDING_ERROR_WGSL}
override PIXEL_COUNT: u32;

fn getColorAdditionError(first: vec3f, second: vec3f, sum: vec3f) -> vec3f {
  return vec3f(getAdditionRoundingError(first.x, second.x, sum.x),
    getAdditionRoundingError(first.y, second.y, sum.y),
    getAdditionRoundingError(first.z, second.z, sum.z));
}

fn encodeLossSlope(residual: vec3f) -> u32 {
  let channels = vec3u(sign(residual) + vec3f(1.0));
  return channels.x | (channels.y << 2u) | (channels.z << 4u);
}

fn isSupervisionValid(color: vec3f) -> bool {
  return isFiniteValue(color.x) && isFiniteValue(color.y) && isFiniteValue(color.z) &&
    all(color >= vec3f(0.0)) && all(color <= vec3f(1.0));
}
`;

export const FORWARD_SPLATS_BODY = /* wgsl */ `
  let coordinate = getPixelCoordinate(index);
  let centre = vec2f(coordinate) + vec2f(0.5);
  let tile = getTileIndex(coordinate);
  let listed = tileCounts[tileCountsOffset + tile];
  var transmittance = 1.0;
  var color = vec3f(0.0);
  var correction = vec3f(0.0);
  for (var slot = 0u; slot < listed; slot++) {
    let row = tileRows[tileRowsOffset + tile * TILE_CAPACITY + slot];
    let splat = readTrainingSplat(row);
    let alpha = splat.opacity * getGaussianFalloff(getStandardizedOffset(splat, centre));
    pixelTape[getTapeWord(index, slot)] = transmittance;
    let contribution = (transmittance * alpha) * splat.color;
    let nextColor = color + contribution;
    correction += getColorAdditionError(color, contribution, nextColor);
    color = nextColor;
    transmittance *= 1.0 - alpha;
  }

  let word = renderedColorsOffset + index * 3u;
  let roundedColor = color + correction;
  renderedColors[word] = roundedColor.x;
  renderedColors[word + 1u] = roundedColor.y;
  renderedColors[word + 2u] = roundedColor.z;
  let supervision = readSupervision(index);
  let valid = isSupervisionValid(supervision);
  pixelAdjoints[pixelAdjointsOffset + index] = select(1u, 0u, valid);
  var residual = vec3f(0.0);
  if (valid) {
    // Score before rounding the published RGB so a residual below one RGB ulp still has a sign.
    let leading = color - supervision;
    residual = leading + (correction + getColorAdditionError(color, -supervision, leading));
  }
  pixelAdjoints[pixelAdjointsOffset + PIXEL_COUNT + index] = encodeLossSlope(residual);
  let absoluteResidual = abs(residual);
  pixelLoss[pixelLossOffset + index] = absoluteResidual.x + absoluteResidual.y + absoluteResidual.z;
`;

const LOSS_SLOPE_WGSL = /* wgsl */ `
override PIXEL_COUNT: u32;
fn getLossSlope(pixel: u32) -> vec3f {
  let encoded = pixelAdjoints[pixelAdjointsOffset + PIXEL_COUNT + pixel];
  let channels = vec3u(encoded, encoded >> 2u, encoded >> 4u) & vec3u(3u);
  return vec3f(channels) - vec3f(1.0);
}
`;

export const REVERSE_SPLATS_WGSL = /* wgsl */ `
${PIXEL_WALK_WGSL}
${LOSS_SLOPE_WGSL}
`;

export const REVERSE_SPLATS_BODY = /* wgsl */ `
  let coordinate = getPixelCoordinate(index);
  let centre = vec2f(coordinate) + vec2f(0.5);
  let tile = getTileIndex(coordinate);
  var remaining = tileCounts[tileCountsOffset + tile];
  let lossSlope = getLossSlope(index);
  var suffixColor = vec3f(0.0);
  while (remaining > 0u) {
    remaining--;
    let row = tileRows[tileRowsOffset + tile * TILE_CAPACITY + remaining];
    let splat = readTrainingSplat(row);
    let alpha = splat.opacity * getGaussianFalloff(getStandardizedOffset(splat, centre));
    let word = getTapeWord(index, remaining);
    // color = prefix + T * (alpha * color_i + (1 - alpha) * suffixColor).
    // Differentiating this form requires neither division by (1 - alpha) nor subtraction of
    // the already-composited prefix, including when a nearer splat is fully opaque.
    pixelTape[word + 1u] = pixelTape[word] * dot(lossSlope, splat.color - suffixColor);
    suffixColor = alpha * splat.color + (1.0 - alpha) * suffixColor;
  }
`;

export const TILE_GRADIENTS_WGSL = /* wgsl */ `
${TRAINING_LAYOUT_WGSL}
${TILE_GEOMETRY_WGSL}
${READ_SPLAT_WGSL}
${EVALUATE_SPLAT_WGSL}
${LOSS_SLOPE_WGSL}
override SPLAT_COUNT: u32;
`;

export const TILE_GRADIENTS_BODY = /* wgsl */ `
  let tile = index / SPLAT_COUNT;
  let rank = index % SPLAT_COUNT;
  let slot = rankSlots[rankSlotsOffset + index];
  var colorGradient = vec3f(0.0);
  var opacityGradient = 0.0;
  var meanGradient = vec2f(0.0);
  var covarianceGradient = vec3f(0.0);
  var choleskyGradient = vec3f(0.0);
  if (slot != MISSING_SLOT) {
    let origin = tileOrigin(tile);
    let row = sortedRows[sortedRowsOffset + rank];
    let splat = readTrainingSplat(row);
    for (var localPixel = 0u; localPixel < TILE_SIZE * TILE_SIZE; localPixel++) {
      let coordinate = origin + vec2u(localPixel % TILE_SIZE, localPixel / TILE_SIZE);
      if (coordinate.x >= IMAGE_WIDTH || coordinate.y >= IMAGE_HEIGHT) { continue; }
      let pixel = coordinate.y * IMAGE_WIDTH + coordinate.x;
      let standardized = getStandardizedOffset(splat, vec2f(coordinate) + vec2f(0.5));
      let falloff = getGaussianFalloff(standardized);
      if (falloff == 0.0) { continue; }
      let tapeWord = getTapeWord(pixel, slot);
      let alpha = splat.opacity * falloff;
      let alphaCotangent = pixelTape[tapeWord + 1u];
      let exponentCotangent = alphaCotangent * alpha;
      colorGradient += (pixelTape[tapeWord] * alpha) * getLossSlope(pixel);
      opacityGradient += alphaCotangent * falloff;

      // w = L^-1 (pixel - mean); precisionOffset = L^-T w. The symmetric covariance
      // gradient is (1/2) * exponentCotangent * precisionOffset * precisionOffset^T.
      // The single XY parameter contributes from both equal off-diagonal entries.
      let precisionY = standardized.y / splat.cholesky.z;
      let precisionX = (standardized.x - splat.cholesky.y * precisionY) / splat.cholesky.x;
      meanGradient += exponentCotangent * vec2f(precisionX, precisionY);
      covarianceGradient += exponentCotangent *
        vec3f(0.5 * precisionX * precisionX, precisionX * precisionY, 0.5 * precisionY * precisionY);
      // Differentiate L directly to avoid cancellation from a covariance-to-L pullback.
      // Its lower-triangular gradient entries are exponentCotangent * precisionOffset * w^T.
      choleskyGradient += exponentCotangent * vec3f(
        precisionX * standardized.x * splat.cholesky.x,
        precisionY * standardized.x,
        precisionY * standardized.y * splat.cholesky.z);
    }
  }
  let word = tilePartialsOffset + index * PARTIAL_LENGTH;
  tilePartials[word] = colorGradient.x;
  tilePartials[word + 1u] = colorGradient.y;
  tilePartials[word + 2u] = colorGradient.z;
  tilePartials[word + 3u] = opacityGradient;
  tilePartials[word + 4u] = meanGradient.x;
  tilePartials[word + 5u] = meanGradient.y;
  tilePartials[word + 6u] = covarianceGradient.x;
  tilePartials[word + 7u] = covarianceGradient.y;
  tilePartials[word + 8u] = covarianceGradient.z;
  tilePartials[word + 9u] = choleskyGradient.x;
  tilePartials[word + 10u] = choleskyGradient.y;
  tilePartials[word + 11u] = choleskyGradient.z;
`;

export const PUBLISH_TRAINING_STATUS_BODY = /* wgsl */ `
  let rejected = invalidSplatCount[invalidSplatCountOffset] + invalidPixelCount[invalidPixelCountOffset];
  let overflow = overflowFlag[overflowFlagOffset];
  let usable = rejected == 0u && overflow == 0u;
  complete[completeOffset] = select(0u, 1u, usable);
  invalidCount[invalidCountOffset] = rejected;
  candidateOverflow[candidateOverflowOffset] = overflow;
  loss[lossOffset] = select(getNaN(), summedLoss[summedLossOffset] / f32(3u * PIXEL_COUNT), usable);
`;

export const PUBLISH_TRAINING_GRADIENTS_WGSL = /* wgsl */ `
${TRAINING_LAYOUT_WGSL}
${GET_NAN_WGSL}
override PIXEL_COUNT: u32;
`;

export const PUBLISH_TRAINING_GRADIENTS_BODY = /* wgsl */ `
  let rank = index / WEIGHT_LENGTH;
  let component = index % WEIGHT_LENGTH;
  let row = sortedRows[sortedRowsOffset + rank];
  let destination = row * WEIGHT_LENGTH + component;
  if (index == 0u) { approximation[approximationOffset] = 1u; }
  if (complete[completeOffset] == 0u) {
    gradients[gradientsOffset + destination] = getNaN();
    optimizerGradients[optimizerGradientsOffset + destination] = getNaN();
    return;
  }
  let word = summedGradientsOffset + rank * PARTIAL_LENGTH;
  let normalizer = f32(3u * PIXEL_COUNT);
  let physicalDerivative = summedGradients[word + component] / normalizer;
  var optimizerDerivative = physicalDerivative;
  if (component == 3u) {
    optimizerDerivative *= projected[projectedOffset + row * PROJECTED_LENGTH + 9u];
  }
  if (component >= 6u) {
    optimizerDerivative = summedGradients[word + component + 3u] / normalizer;
  }
  gradients[gradientsOffset + destination] = physicalDerivative;
  optimizerGradients[optimizerGradientsOffset + destination] = optimizerDerivative;
`;

export const PROJECT_ADAM_WEIGHTS_WGSL = /* wgsl */ `
${TRAINING_LAYOUT_WGSL}

fn getWeightLimit(component: u32) -> f32 {
  switch component {
    case 0u, 1u, 2u: { return ${SPLAT_TRAINING_MAXIMUM_COLOR_MAGNITUDE}.0; }
    case 3u: { return ${SPLAT_TRAINING_MAXIMUM_LOGIT_MAGNITUDE}.0; }
    case 4u, 5u: { return ${SPLAT_TRAINING_MAXIMUM_MEAN_MAGNITUDE}.0; }
    case 7u: { return ${SPLAT_TRAINING_MAXIMUM_SKEW_MAGNITUDE}.0; }
    default: { return ${SPLAT_TRAINING_MAXIMUM_LOG_DIAGONAL_MAGNITUDE}.0; }
  }
}
`;

export const PROJECT_ADAM_WEIGHTS_BODY = /* wgsl */ `
  let proposed = adamWeights[adamWeightsOffset + index];
  let bits = bitcast<u32>(proposed);
  let magnitude = bits & 0x7fffffffu;
  let limit = getWeightLimit(index % WEIGHT_LENGTH);
  if (magnitude > 0x7f800000u) {
    // Retain the previous accepted coordinate if the proposal is NaN.
    return;
  }
  if (magnitude > bitcast<u32>(limit)) {
    weights[weightsOffset + index] = select(limit, -limit, (bits & 0x80000000u) != 0u);
    return;
  }
  weights[weightsOffset + index] = proposed;
`;
