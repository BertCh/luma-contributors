// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity, validateFiniteNumber} from '../../kernels/gpu-contributor-utils';

export const PARTICLE_LOCALIZATION_ID = 'particle-filter-localization';

/** Keeps the prefix sum within 31 bits while retaining at least 19 bits per peak mass. */
export const MAXIMUM_PARTICLE_LOCALIZATION_COUNT = 4096;
/** One packed float32 occupancy band fits in a 64 MiB storage binding. */
export const MAXIMUM_PARTICLE_LOCALIZATION_GRID_CELL_COUNT = 2 ** 24;
/** Finite local positions, motion, and range values use native units within this magnitude. */
export const MAXIMUM_PARTICLE_LOCALIZATION_LENGTH = 2 ** 24;
/** Keeps the largest squared range residual in float32, even at the position limit. */
export const MINIMUM_PARTICLE_LOCALIZATION_RANGE_STANDARD_DEVIATION = 2 ** -16;

export const MAXIMUM_PARTICLE_HEADING_MAGNITUDE = Math.fround(2 * Math.PI);
export const PARTICLE_LOCALIZATION_PARAMETER_COUNT = 7;
export const PARTICLE_LOCALIZATION_RANDOM_KEY_COUNT = 3;
export const PARTICLE_LOCALIZATION_AFFINE_COUNT = 10;
export const PARTICLE_LOCALIZATION_STATUS_FIELDS = [
  'approximation',
  'complete',
  'invalidCount',
  'unresolvedCount'
] as const;

export type GPUParticleFilterLocalizationParameters = {
  /** Body-frame odometry in the old heading's coordinate frame. Defaults to zero. */
  forward?: number;
  lateral?: number;
  /** Heading increment in radians, counterclockwise. Defaults to zero. */
  headingDelta?: number;
  /** Independent Gaussian standard deviations in body-frame units or heading radians. */
  forwardStandardDeviation?: number;
  lateralStandardDeviation?: number;
  headingStandardDeviation?: number;
  /** Resample when ESS is strictly below this fraction of particleCount. Defaults to 0.5. */
  resampleThreshold?: number;
};

export type GPUParticleFilterLocalizationRandomKey = {
  seed: number;
  /** Caller-selected independent stream. Defaults to zero. */
  scenario?: number;
  /** Step number in this stream. Advance between filter steps. Defaults to zero. */
  step?: number;
};

export type GPUParticleFilterLocalizationRange = {
  landmarkX: number;
  landmarkY: number;
  range: number;
  standardDeviation: number;
};

/** Packs motion and ESS threshold for a caller-owned float32 GPUParameterBuffer. */
export function getGPUParticleFilterLocalizationParameterValues({
  forward = 0,
  lateral = 0,
  headingDelta = 0,
  forwardStandardDeviation = 0,
  lateralStandardDeviation = 0,
  headingStandardDeviation = 0,
  resampleThreshold = 0.5
}: GPUParticleFilterLocalizationParameters = {}): Float32Array {
  const lengthLimit = MAXIMUM_PARTICLE_LOCALIZATION_LENGTH;
  const headingLimit = MAXIMUM_PARTICLE_HEADING_MAGNITUDE;
  const limits = [
    ['forward', forward, -lengthLimit, lengthLimit],
    ['lateral', lateral, -lengthLimit, lengthLimit],
    ['headingDelta', headingDelta, -headingLimit, headingLimit],
    ['forwardStandardDeviation', forwardStandardDeviation, 0, lengthLimit],
    ['lateralStandardDeviation', lateralStandardDeviation, 0, lengthLimit],
    ['headingStandardDeviation', headingStandardDeviation, 0, headingLimit],
    ['resampleThreshold', resampleThreshold, 0, 1]
  ] as const;
  for (const [name, value, minimum, maximum] of limits) {
    validateFiniteNumber(PARTICLE_LOCALIZATION_ID, name, value, minimum, maximum);
  }
  return new Float32Array(limits.map(([, value]) => value));
}

/** Packs the seed, scenario and step for a caller-owned uint32 GPUParameterBuffer. */
export function getGPUParticleFilterLocalizationRandomKeyValues({
  seed,
  scenario = 0,
  step = 0
}: GPUParticleFilterLocalizationRandomKey): Uint32Array {
  for (const [name, value] of Object.entries({seed, scenario, step})) {
    validateCapacity(PARTICLE_LOCALIZATION_ID, name, value, 0, 0xffffffff);
  }
  return Uint32Array.of(seed, scenario, step);
}

/** Packs one [landmarkX, landmarkY, range, standardDeviation] float32x4 observation row. */
export function getGPUParticleFilterLocalizationRangeValues({
  landmarkX,
  landmarkY,
  range,
  standardDeviation
}: GPUParticleFilterLocalizationRange): Float32Array {
  const limit = MAXIMUM_PARTICLE_LOCALIZATION_LENGTH;
  validateFiniteNumber(PARTICLE_LOCALIZATION_ID, 'landmarkX', landmarkX, -limit, limit);
  validateFiniteNumber(PARTICLE_LOCALIZATION_ID, 'landmarkY', landmarkY, -limit, limit);
  validateFiniteNumber(PARTICLE_LOCALIZATION_ID, 'range', range, 0, limit);
  validateFiniteNumber(
    PARTICLE_LOCALIZATION_ID,
    'standardDeviation',
    standardDeviation,
    MINIMUM_PARTICLE_LOCALIZATION_RANGE_STANDARD_DEVIATION,
    limit
  );
  return Float32Array.of(landmarkX, landmarkY, range, standardDeviation);
}
