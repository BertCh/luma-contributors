// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_CORE_MAX_STORAGE_BUFFER_BINDING_SIZE,
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const LIDAR_NOISE_ID = 'lidar-noise-model';

/** Bounds the per-invocation local sort and footprint grouping. */
export const GPU_LIDAR_NOISE_MAXIMUM_SUB_RAYS = 32;
/** Bounds the per-pulse echo scratch and publication work. */
export const GPU_LIDAR_NOISE_MAXIMUM_RETURNS = 8;
/** Bounds the packed pulse count, scan hierarchy and scratch. */
export const GPU_LIDAR_NOISE_MAXIMUM_PULSE_COUNT = 2 ** 20;
/** Bounds the largest input column (three float32 elements per sub-ray) at the core storage limit. */
export const GPU_LIDAR_NOISE_MAXIMUM_SAMPLE_COUNT = Math.floor(
  GPU_CORE_MAX_STORAGE_BUFFER_BINDING_SIZE / (3 * Float32Array.BYTES_PER_ELEMENT)
);
/** Bounds the compact output and guarantees no uint32 count or offset can wrap. */
export const GPU_LIDAR_NOISE_MAXIMUM_OUTPUT_CAPACITY =
  GPU_LIDAR_NOISE_MAXIMUM_PULSE_COUNT * GPU_LIDAR_NOISE_MAXIMUM_RETURNS;
/** Positive clean-range bound and noisy range floor, keeping inverse squared range finite. */
export const GPU_LIDAR_NOISE_MINIMUM_RANGE = Math.fround(0.0001);
/** Clean-range and coordinate working scale in native units, keeping float32 intermediates finite. */
export const GPU_LIDAR_NOISE_MAXIMUM_CLEAN_RANGE = 10_000_000;

/** Bounds the calibrated inverse-square intensity multiplier. */
const MAXIMUM_INTENSITY_SCALE = 1e12;
/** The footprint accepts forward rays only. */
const MAXIMUM_BEAM_HALF_ANGLE_RADIANS = Math.fround(Math.PI / 2);

export const LIDAR_NOISE_PARAMETER_WORD = {
  seed: 0,
  beamHalfAngleRadians: 1,
  rangeResolution: 2,
  rangeSigmaIntercept: 3,
  rangeSigmaSlope: 4,
  intensityScale: 5,
  incidenceDropout: 6,
  reflectanceDropout: 7,
  originX: 8,
  originY: 9,
  originZ: 10
} as const;

export const GPU_LIDAR_NOISE_PARAMETER_LENGTH = 11;

/** Per-frame sensor calibration, using local Cartesian units for coordinates and distances. */
export type GPULidarNoiseSettings = {
  /** Full uint32 seed. Defaults to zero. */
  seed?: number;
  /** Angular radius in radians of the included clean sub-rays. Defaults to zero. */
  beamHalfAngleRadians?: number;
  /** Maximum distance from the nearest sample in a group to join that group. Defaults to zero. */
  rangeResolution?: number;
  /** Constant term of range sigma in local length units. Defaults to zero. */
  rangeSigmaIntercept?: number;
  /** Proportional term of range sigma in length units per length unit. Defaults to zero. */
  rangeSigmaSlope?: number;
  /** Multiplier of reflectance times incidence cosine over range squared. Zero suppresses returns. Defaults to one. */
  intensityScale?: number;
  /** Dropout strength at grazing incidence, in [0, 1]. Defaults to zero. */
  incidenceDropout?: number;
  /** Dropout strength at zero reflectance, in [0, 1]. Defaults to zero. */
  reflectanceDropout?: number;
  /** Common scanner origin for all pulses. Defaults to [0, 0, 0]. */
  scannerOrigin?: readonly [number, number, number];
};

/** Packs a uint32 GPUParameterBuffer update. Calibration words are float32 bit patterns. */
export function getGPULidarNoiseParameterValues(settings: GPULidarNoiseSettings = {}): Uint32Array {
  const {
    seed = 0,
    beamHalfAngleRadians = 0,
    rangeResolution = 0,
    rangeSigmaIntercept = 0,
    rangeSigmaSlope = 0,
    intensityScale = 1,
    incidenceDropout = 0,
    reflectanceDropout = 0,
    scannerOrigin = [0, 0, 0]
  } = settings;
  validateCapacity(LIDAR_NOISE_ID, 'seed', seed, 0);
  validateFiniteNumber(
    LIDAR_NOISE_ID,
    'beamHalfAngleRadians',
    beamHalfAngleRadians,
    0,
    MAXIMUM_BEAM_HALF_ANGLE_RADIANS
  );
  validateFiniteNumber(
    LIDAR_NOISE_ID,
    'rangeResolution',
    rangeResolution,
    0,
    GPU_LIDAR_NOISE_MAXIMUM_CLEAN_RANGE
  );
  validateFiniteNumber(
    LIDAR_NOISE_ID,
    'rangeSigmaIntercept',
    rangeSigmaIntercept,
    0,
    GPU_LIDAR_NOISE_MAXIMUM_CLEAN_RANGE
  );
  validateFiniteNumber(LIDAR_NOISE_ID, 'rangeSigmaSlope', rangeSigmaSlope, 0, 1);
  validateFiniteNumber(
    LIDAR_NOISE_ID,
    'intensityScale',
    intensityScale,
    0,
    MAXIMUM_INTENSITY_SCALE
  );
  validateFiniteNumber(LIDAR_NOISE_ID, 'incidenceDropout', incidenceDropout, 0, 1);
  validateFiniteNumber(LIDAR_NOISE_ID, 'reflectanceDropout', reflectanceDropout, 0, 1);
  validateRequirement(
    LIDAR_NOISE_ID,
    scannerOrigin?.length === 3,
    'scannerOrigin must contain three coordinates'
  );
  const [originX, originY, originZ] = scannerOrigin;
  for (const [axis, coordinate] of [originX, originY, originZ].entries()) {
    validateFiniteNumber(
      LIDAR_NOISE_ID,
      `scannerOrigin[${axis}]`,
      coordinate,
      -GPU_LIDAR_NOISE_MAXIMUM_CLEAN_RANGE,
      GPU_LIDAR_NOISE_MAXIMUM_CLEAN_RANGE
    );
  }

  const values = Float32Array.of(
    0,
    beamHalfAngleRadians,
    rangeResolution,
    rangeSigmaIntercept,
    rangeSigmaSlope,
    intensityScale,
    incidenceDropout,
    reflectanceDropout,
    originX,
    originY,
    originZ
  );
  const words = new Uint32Array(values.buffer);
  words[LIDAR_NOISE_PARAMETER_WORD.seed] = seed;
  return words;
}
