// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {getDenseCholeskyWGSL} from '../../analysis-core/kernels/dense-solve-wgsl';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';

import {SKYLINE_FIT_STATISTIC_COUNT, SKYLINE_FIT_WORKGROUP_SIZE} from './image-skyline-parameters';

export const SKYLINE_PARAMETER_WORDS = /* wgsl */ `
const BELOW_BAND = 0u;
const ABOVE_BAND = 1u;
const EDGE_WEIGHT = 2u;
const JUMP_COST = 3u;
const JUMP_CAP = 4u;
const MINIMUM_CONFIDENCE = 5u;
const FIT_TOLERANCE = 6u;
`;

export const SKYLINE_FIT_STATE = /* wgsl */ `
const ACTIVE_FIT = 0u;
const VALID_MODEL = 1u;
const ITERATION_COUNT = 2u;
const FAILED_TO_CONVERGE = 3u;
const LIMIT_REACHED = 4u;
const INVALID_COUNT = 5u;
`;

export const SKYLINE_ACCUMULATE_DECLARATIONS = /* wgsl */ `
override SAMPLE_COUNT: u32;
override SAMPLE_COLUMNS: u32;
override GROUP_COUNT: u32;
override SAMPLE_STEP: u32;
override IS_REFIT: u32;
override IS_REWEIGHT: u32;
const STATISTIC_COUNT = ${SKYLINE_FIT_STATISTIC_COUNT}u;
const FIT_LANES = ${SKYLINE_FIT_WORKGROUP_SIZE}u;
var<workgroup> statisticTiles: array<f32, ${SKYLINE_FIT_STATISTIC_COUNT * SKYLINE_FIT_WORKGROUP_SIZE}>;
`;

export const SKYLINE_ACCUMULATE_FIT = /* wgsl */ `
  let lane = localInvocationIndex;
  let tileIndex = index / FIT_LANES;
  var statistics: array<f32, STATISTIC_COUNT>;
  if (index < SAMPLE_COUNT) {
    let column = (index % SAMPLE_COLUMNS) * SAMPLE_STEP;
    let row = (index / SAMPLE_COLUMNS) * SAMPLE_STEP;
    let pixel = row * WIDTH + column;
    let fromTop = 1.0 - f32(row) / f32(HEIGHT);
    let fromTopSquared = fromTop * fromTop;
    var weight = prior[priorOffset + pixel] * fromTopSquared * fromTopSquared * fromTopSquared;
    if (IS_REFIT == 1u) {
      let distance = i32(previousBoundary[previousBoundaryOffset + column]) - i32(row);
      let aboveBand = i32(parameters[parametersOffset + ABOVE_BAND]);
      weight = select(0.0, (0.2 + prior[priorOffset + pixel]) *
        select(0.2, 1.0, distance < aboveBand), distance > 4);
    }
    if (weight > 0.0) {
      let horizontal = f32(column) / f32(WIDTH) - 0.5;
      let vertical = f32(row) / f32(HEIGHT) - 0.5;
      let verticalSquared = vertical * vertical;
      let basis = array<f32, 8>(1.0, horizontal, vertical, horizontal * horizontal,
        horizontal * vertical, verticalSquared, verticalSquared * vertical,
        horizontal * verticalSquared);
      let colour = imageColour(pixel);
      if (IS_REWEIGHT == 1u) {
        var prediction = vec3<f32>(0.0);
        for (var term = 0u; term < 8u; term++) {
          prediction += basis[term] * vec3<f32>(
            model[modelOffset + term], model[modelOffset + 8u + term], model[modelOffset + 16u + term]);
        }
        let residual = colour - prediction;
        let squaredResidual = dot(residual, residual);
        let sigma = model[modelOffset + 24u];
        weight /= 1.0 + squaredResidual / (sigma * sigma);
        statistics[61] = weight * squaredResidual;
      }
      statistics[60] = weight;
      var statistic = 0u;
      for (var rowTerm = 0u; rowTerm < 8u; rowTerm++) {
        for (var columnTerm = rowTerm; columnTerm < 8u; columnTerm++) {
          statistics[statistic] = weight * basis[rowTerm] * basis[columnTerm];
          statistic++;
        }
        for (var channel = 0u; channel < 3u; channel++) {
          statistics[36u + 8u * channel + rowTerm] = weight * basis[rowTerm] * colour[channel];
        }
      }
    }
  }
  for (var statistic = 0u; statistic < STATISTIC_COUNT; statistic++) {
    statisticTiles[statistic * FIT_LANES + lane] = statistics[statistic];
  }
  workgroupBarrier();
  for (var stride = FIT_LANES / 2u; stride > 0u; stride >>= 1u) {
    if (lane < stride) {
      for (var statistic = 0u; statistic < STATISTIC_COUNT; statistic++) {
        let entry = statistic * FIT_LANES + lane;
        statisticTiles[entry] += statisticTiles[entry + stride];
      }
    }
    workgroupBarrier();
  }
  if (tileIndex < GROUP_COUNT && lane < STATISTIC_COUNT) {
    partials[partialsOffset + tileIndex * STATISTIC_COUNT + lane] = statisticTiles[lane * FIT_LANES];
  }
`;

/** Each invocation merges one statistic from a fixed tile of at most 64 records. */
export const SKYLINE_MERGE_FIT = /* wgsl */ `
  const STATISTIC_COUNT = ${SKYLINE_FIT_STATISTIC_COUNT}u;
  const FIT_LANES = ${SKYLINE_FIT_WORKGROUP_SIZE}u;
  let statistic = index % STATISTIC_COUNT;
  let start = (index / STATISTIC_COUNT) * FIT_LANES;
  let length = min(FIT_LANES, SOURCE_LENGTH - start);
  var total = 0.0;
  for (var offset = 0u; offset < length; offset++) {
    total += partials[partialsOffset + (start + offset) * STATISTIC_COUNT + statistic];
  }
  merged[mergedOffset + index] = total;
`;

export const SKYLINE_SOLVE_DECLARATIONS =
  SKYLINE_FIT_STATE +
  SKYLINE_PARAMETER_WORDS +
  IS_FINITE_VALUE_WGSL +
  getDenseCholeskyWGSL(8) +
  /* wgsl */ `
override LAST_ITERATION: u32;
fn stopFit(failed: bool, exhausted: bool) {
  state[stateOffset + ACTIVE_FIT] = 0u;
  state[stateOffset + FAILED_TO_CONVERGE] |= u32(failed);
  state[stateOffset + LIMIT_REACHED] |= u32(exhausted);
}
`;

/** Ridge makes the 8 by 8 normal system positive definite. Solve all three RHSs using one factor. */
export const SKYLINE_SOLVE_FIT = /* wgsl */ `
  if (state[stateOffset + ACTIVE_FIT] == 0u) { return; }
  state[stateOffset + ITERATION_COUNT] += 1u;
  let weightSum = totals[totalsOffset + 60u];
  if (weightSum < 20.0) {
    stopFit(true, false);
    return;
  }
  var matrix: array<f32, 64>;
  var statistic = 0u;
  for (var column = 0u; column < 8u; column++) {
    for (var row = column; row < 8u; row++) {
      matrix[row * 8u + column] = totals[totalsOffset + statistic];
      statistic++;
    }
    matrix[column * 8u + column] += 1e-3 * weightSum;
  }
  var factorization = factorDenseCholesky_8(&matrix, 8u, false, 0.0);
  if (factorization.status != 0u) {
    stopFit(true, false);
    return;
  }
  var coefficients: array<f32, 24>;
  for (var channel = 0u; channel < 3u; channel++) {
    var vector: array<f32, 8>;
    for (var term = 0u; term < 8u; term++) {
      vector[term] = totals[totalsOffset + 36u + channel * 8u + term];
    }
    if (!solveDenseCholesky_8(&matrix, &factorization, &vector)) {
      stopFit(true, false);
      return;
    }
    for (var term = 0u; term < 8u; term++) {
      coefficients[channel * 8u + term] = vector[term];
    }
  }
  let hadModel = state[stateOffset + VALID_MODEL] != 0u;
  let sigma = select(0.1, clamp(sqrt(totals[totalsOffset + 61u] / weightSum), 0.015, 0.05), hadModel);
  var change = abs(sigma - model[modelOffset + 24u]);
  var coefficientScale = 1.0;
  for (var term = 0u; term < 24u; term++) {
    change = max(change, abs(coefficients[term] - model[modelOffset + term]));
    coefficientScale = max(coefficientScale, abs(coefficients[term]));
    model[modelOffset + term] = coefficients[term];
  }
  model[modelOffset + 24u] = sigma;
  state[stateOffset + VALID_MODEL] = 1u;
  let converged = hadModel && change <= parameters[parametersOffset + FIT_TOLERANCE] * coefficientScale;
  if (converged || LAST_ITERATION == 1u) {
    stopFit(!converged, !converged);
  }
`;

export const SKYLINE_MODEL_PROBABILITY = /* wgsl */ `
  if (state[stateOffset + VALID_MODEL] == 0u) {
    sky[skyOffset + index] = fallback[fallbackOffset + index];
    return;
  }
  let horizontal = f32(index % WIDTH) / f32(WIDTH) - 0.5;
  let vertical = f32(index / WIDTH) / f32(HEIGHT) - 0.5;
  let verticalSquared = vertical * vertical;
  var predicted = vec3<f32>(0.0);
  for (var channel = 0u; channel < 3u; channel++) {
    let base = modelOffset + channel * 8u;
    let intercept = model[base] + model[base + 2u] * vertical +
      model[base + 5u] * verticalSquared + model[base + 6u] * verticalSquared * vertical;
    let linear = model[base + 1u] + model[base + 4u] * vertical + model[base + 7u] * verticalSquared;
    predicted[channel] = intercept + horizontal * (linear + horizontal * model[base + 3u]);
  }
  let colour = imageColour(index);
  let difference = colour - predicted;
  let luminanceDifference = (difference.r + difference.g + difference.b) / 3.0;
  let chroma = difference - vec3<f32>(luminanceDifference);
  let brightest = max(colour.r, max(colour.g, colour.b));
  let saturation = (brightest - min(colour.r, min(colour.g, colour.b))) / max(brightest, 1e-10);
  let predictedBrightest = max(0.001, max(predicted.r, max(predicted.g, predicted.b)));
  let predictedSaturation = (predictedBrightest - min(predicted.r, min(predicted.g, predicted.b))) /
    predictedBrightest;
  let sigma = 2.0 * model[modelOffset + 24u];
  var probability = exp(-(luminanceDifference * luminanceDifference + dot(chroma, chroma)) /
    (sigma * sigma));
  let cloud = smoothstep(0.0, 0.08, predictedSaturation - saturation) * smoothstep(0.45, 0.6, brightest);
  if (luminanceDifference > 0.0) {
    probability = max(probability, max(cloud, 0.2));
  } else {
    probability = max(probability, cloud * (1.0 - smoothstep(0.08, 0.2, -luminanceDifference)));
  }
  let green = smoothstep(0.0, 0.06, colour.g - colour.b);
  let smoothness = 1.0 - smoothstep(0.03, 0.1, textureValues[textureValuesOffset + index]);
  sky[skyOffset + index] = probability * smoothness * (1.0 - green);
`;
