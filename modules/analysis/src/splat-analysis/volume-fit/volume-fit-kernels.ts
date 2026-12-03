// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {PERMUTATION_RANDOM_WGSL} from '../../analysis-core/kernels/permutation-random';
import {PHILOX_PURPOSES} from '../../analysis-core/kernels/philox-random';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  GPU_VOLUME_SPLAT_FIT_MAXIMUM_DENSITY,
  GPU_VOLUME_SPLAT_FIT_PARAMETER_LENGTH,
  GPU_VOLUME_SPLAT_FIT_TILE_SIZE,
  VOLUME_SPLAT_FIT_MAXIMUM_CELL_SIZE,
  VOLUME_SPLAT_FIT_MAXIMUM_LEARNING_RATE,
  VOLUME_SPLAT_FIT_MAXIMUM_ORIGIN_IN_CELLS,
  VOLUME_SPLAT_FIT_MAXIMUM_SIGMA,
  VOLUME_SPLAT_FIT_MINIMUM_CELL_SIZE,
  VOLUME_SPLAT_FIT_MINIMUM_LEARNING_RATE,
  VOLUME_SPLAT_FIT_MINIMUM_SIGMA
} from './volume-fit-parameters';

/** x, y, z, log sigma x/y/z, normalized amplitude, kept packed in scalar storage. */
export const VOLUME_SPLAT_FIT_WEIGHTS_PER_SPLAT = 7;

export const VOLUME_DENSITY_WGSL = /* wgsl */ `
fn isUsableDensity(density: f32) -> bool {
  let bits = bitcast<u32>(density);
  let magnitude = bits & 0x7fffffffu;
  return magnitude == 0u || (bits == magnitude && magnitude >= 0x00800000u
    && magnitude <= bitcast<u32>(f32(${getWGSLFloatLiteral(GPU_VOLUME_SPLAT_FIT_MAXIMUM_DENSITY)})));
}
`;

export const VOLUME_SETTINGS_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
fn getVolumeOrigin() -> vec3<f32> {
  return vec3<f32>(settings[settingsOffset], settings[settingsOffset + 1u], settings[settingsOffset + 2u]);
}
fn isUsableSeedHalf(value: f32) -> bool {
  return value >= 0.0 && value <= 65535.0 && value == floor(value);
}
fn areVolumeSettingsUsable() -> bool {
  for (var word = 0u; word < ${GPU_VOLUME_SPLAT_FIT_PARAMETER_LENGTH}u; word++) {
    if (!isFiniteValue(settings[settingsOffset + word])) { return false; }
  }
  let cellSize = settings[settingsOffset + 3u];
  let initialSigma = settings[settingsOffset + 4u];
  let learningRate = settings[settingsOffset + 5u];
  let tolerance = settings[settingsOffset + 6u];
  return cellSize >= ${getWGSLFloatLiteral(VOLUME_SPLAT_FIT_MINIMUM_CELL_SIZE)}
    && cellSize <= ${getWGSLFloatLiteral(VOLUME_SPLAT_FIT_MAXIMUM_CELL_SIZE)}
    && all(abs(getVolumeOrigin()) <= vec3<f32>(cellSize * ${VOLUME_SPLAT_FIT_MAXIMUM_ORIGIN_IN_CELLS}.0))
    && initialSigma >= ${getWGSLFloatLiteral(VOLUME_SPLAT_FIT_MINIMUM_SIGMA)}
    && initialSigma <= ${getWGSLFloatLiteral(VOLUME_SPLAT_FIT_MAXIMUM_SIGMA)}
    && learningRate >= ${getWGSLFloatLiteral(VOLUME_SPLAT_FIT_MINIMUM_LEARNING_RATE)}
    && learningRate <= ${getWGSLFloatLiteral(VOLUME_SPLAT_FIT_MAXIMUM_LEARNING_RATE)}
    && tolerance >= 0.0 && tolerance <= 1.0
    && isUsableSeedHalf(settings[settingsOffset + 7u])
    && isUsableSeedHalf(settings[settingsOffset + 8u]);
}
`;

export const VOLUME_FIT_DRAW_WGSL = /* wgsl */ `
${PERMUTATION_RANDOM_WGSL}
fn makeVolumeDraw(row: u32, iteration: u32, phase: u32) -> PhiloxStream {
  let seed = u32(settings[settingsOffset + 7u]) | (u32(settings[settingsOffset + 8u]) << 16u);
  let key = vec2<u32>(seed, 0u);
  return createPhiloxStream(key, row, 8u * iteration + phase, ${PHILOX_PURPOSES.fittingMinibatchOrder.id}u);
}
fn drawVolumeRank(row: u32, iteration: u32, phase: u32, count: u32) -> u32 {
  var stream = makeVolumeDraw(row, iteration, phase);
  return nextPhiloxBelow(&stream, count);
}
`;

export const VOLUME_FIT_IMPORTANCE_DRAW_WGSL = /* wgsl */ `
${UINT64_WGSL}
fn drawVolumeImportanceRank(row: u32, phase: u32, total: vec2<u32>) -> vec2<u32> {
  var stream = makeVolumeDraw(row, 0u, phase);
  if (total.x == 0u) {
    return vec2<u32>(0u, nextPhiloxBelow(&stream, total.y));
  }
  // Uniform on a whole number of 32-bit low-word ranges. Only the last range
  // may be partial, so each pair is accepted with probability at least one half.
  let largest = subtractUint64(total, vec2<u32>(0u, 1u));
  loop {
    let high = nextPhiloxBelow(&stream, largest.x + 1u);
    let low = nextPhiloxUint32(&stream);
    let rank = vec2<u32>(high, low);
    if (isLessUint64(rank, total)) { return rank; }
  }
}
`;

export const VOLUME_FIT_GRID_WGSL = /* wgsl */ `
override COLUMNS: u32;
override ROWS: u32;

fn getVoxelCentre(index: u32) -> vec3<f32> {
  return vec3<f32>(f32(index % COLUMNS), f32((index / COLUMNS) % ROWS),
    f32(index / (COLUMNS * ROWS))) + vec3<f32>(0.5);
}
`;

export const VOLUME_FIT_GAUSSIAN_WGSL = /* wgsl */ `
fn getGaussianFalloff(displacementInSigmas: vec3<f32>) -> f32 {
  let squaredDistance = dot(displacementInSigmas, displacementInSigmas);
  return select(exp(-0.5 * squaredDistance), 1.0, squaredDistance == 0.0);
}
`;

export const VOLUME_FIT_NORMALIZE_WGSL = /* wgsl */ `
fn getNormalizedDensity(value: f32, peakValue: f32) -> f32 {
  // Preserve an exactly unit peak across GPU division implementations.
  return select(clamp(value / peakValue, 0.0, 1.0), 1.0, value == peakValue);
}
`;

export const VOLUME_FIT_MODEL_WGSL = /* wgsl */ `
const WEIGHTS_PER_SPLAT = ${VOLUME_SPLAT_FIT_WEIGHTS_PER_SPLAT}u;

fn getModelCentre(base: u32) -> vec3<f32> {
  return vec3<f32>(weights[base], weights[base + 1u], weights[base + 2u]);
}
fn getModelLogScale(base: u32) -> vec3<f32> {
  return vec3<f32>(weights[base + 3u], weights[base + 4u], weights[base + 5u]);
}
fn getModelAmplitude(base: u32) -> f32 {
  return weights[base + 6u];
}
`;

export const VOLUME_FIT_PREDICTION_WGSL = /* wgsl */ `
fn getModelPrediction(centre: vec3<f32>) -> f32 {
  var prediction = 0.0;
  // contract-allow: single-invocation GPU_VOLUME_SPLAT_FIT_MAXIMUM_SPLATS = 64.
  for (var splat = 0u; splat < SPLAT_COUNT; splat++) {
    let base = weightsOffset + splat * WEIGHTS_PER_SPLAT;
    let displacementInSigmas = (centre - getModelCentre(base)) * exp(-getModelLogScale(base));
    prediction += getModelAmplitude(base) * getGaussianFalloff(displacementInSigmas);
  }
  return prediction;
}
`;

export const VOLUME_FIT_TILE_WGSL = /* wgsl */ `
override TILE_COLUMNS: u32;
override TILE_ROWS: u32;
const TILE_SIZE = ${GPU_VOLUME_SPLAT_FIT_TILE_SIZE}u;
const TILE_VOXELS = TILE_SIZE * TILE_SIZE * TILE_SIZE;

fn getTileOrigin(tile: u32) -> vec3<u32> {
  return TILE_SIZE * vec3<u32>(tile % TILE_COLUMNS,
    (tile / TILE_COLUMNS) % TILE_ROWS, tile / (TILE_COLUMNS * TILE_ROWS));
}
fn getTileVoxel(origin: vec3<u32>, slot: u32) -> vec3<u32> {
  return origin + vec3<u32>(slot % TILE_SIZE, (slot / TILE_SIZE) % TILE_SIZE,
    slot / (TILE_SIZE * TILE_SIZE));
}
`;
