// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '@luma-contributors/analysis/analysis-core';
import {PHILOX_PURPOSES} from '../../analysis-core/kernels/philox-random';

export const PHYSARUM_NETWORK_ID = 'physarum-network';

/** Maximum raster dimension. Float32 positions near this limit are spaced 1/256 cell apart. */
export const GPU_PHYSARUM_NETWORK_MAXIMUM_DIMENSION = 65535;
/** Maximum raster cell count, so each f32 or u32 cell scratch binding fits in 128 MiB. */
export const GPU_PHYSARUM_NETWORK_MAXIMUM_CELL_COUNT = 33554432;
/** Maximum agent count, bounding both the position binding and worst-case atomic contention. */
export const GPU_PHYSARUM_NETWORK_MAXIMUM_AGENT_COUNT = 1000000;
/** Maximum unrolled steps, bounding graph construction and pipeline count. */
export const GPU_PHYSARUM_NETWORK_MAXIMUM_STEP_COUNT = 64;
/** Deposit scale in integer units per concentration unit. */
export const GPU_PHYSARUM_NETWORK_DEPOSIT_SCALE = 256;
/** At most 4,096 integer units per agent. Even one million colocated agents fit in u32. */
export const GPU_PHYSARUM_NETWORK_MAXIMUM_DEPOSIT_AMOUNT = 16;
/** Number of float32 settings supplied per encoding. */
export const GPU_PHYSARUM_NETWORK_PARAMETER_LENGTH = 7;
/** Number of uint32 settings supplied per encoding. */
export const GPU_PHYSARUM_NETWORK_UINT32_PARAMETER_LENGTH = 2;

export const PHYSARUM_MAXIMUM_SENSOR_DISTANCE = 128;
export const PHYSARUM_MAXIMUM_STEP_DISTANCE = 1;
export const PHYSARUM_MAXIMUM_ATTRACTOR_WEIGHT = 1024;
export const PHYSARUM_MAXIMUM_CONCENTRATION = 1e30;

export const PHYSARUM_STEERING_PURPOSE = PHILOX_PURPOSES.physarumSteering.id;

/** Per-encoding settings. Distances are in raster cells and angles are in radians. */
export type GPUPhysarumNetworkSettings = {
  /** Sensor offset in [0, 128]. Defaults to 3. */
  sensorDistance?: number;
  /** Angle of each side sensor relative to the forward sensor in [0, π]. Defaults to π/4. */
  sensorAngle?: number;
  /** Steering angle in [0, π]. Defaults to π/4. */
  rotationAngle?: number;
  /**
   * Travel distance in [0, 1]. Defaults to 1. Each axis rounds to float32 on every step.
   * A displacement of at least the gap to the next representable coordinate in its direction
   * survives position rounding. With round-to-nearest, a displacement below half that gap
   * rounds away. Every step starts from the stored coordinate. At column 32768.5, the eastward
   * gap is 1/256 cell, and a displacement of 1/1024 cell can round away on every step.
   */
  stepDistance?: number;
  /** Deposit per valid agent in [0, 16], rounded to the nearest 1/256. Defaults to 1. */
  depositAmount?: number;
  /** Fraction of trail removed after diffusion in [0, 1]. Defaults to 0.05. */
  decay?: number;
  /** Multiplier of the optional attractor in [0, 1024]. Defaults to 1. */
  attractorWeight?: number;
};

/** Per-encoding step request and random seed. */
export type GPUPhysarumNetworkUint32Settings = {
  /** Requested steps. The graph executes at most its maximumSteps. */
  stepCount: number;
  /** 32-bit Philox seed. Defaults to zero. */
  seed?: number;
};

/**
 * Packs float32 settings for the caller's GPUParameterBuffer in this order: sensor distance,
 * sensor angle, rotation angle, step distance, integer deposit units, decay and attractor weight.
 */
export function getGPUPhysarumNetworkParameterValues(
  settings: GPUPhysarumNetworkSettings = {},
  target: Float32Array = new Float32Array(GPU_PHYSARUM_NETWORK_PARAMETER_LENGTH)
): Float32Array {
  validateRequirement(
    PHYSARUM_NETWORK_ID,
    target.length >= GPU_PHYSARUM_NETWORK_PARAMETER_LENGTH,
    `target must contain at least ${GPU_PHYSARUM_NETWORK_PARAMETER_LENGTH} float32 elements`
  );
  const {
    sensorDistance = 3,
    sensorAngle = Math.PI / 4,
    rotationAngle = Math.PI / 4,
    stepDistance = 1,
    depositAmount = 1,
    decay = 0.05,
    attractorWeight = 1
  } = settings;
  for (const [name, value, maximum] of [
    ['sensorDistance', sensorDistance, PHYSARUM_MAXIMUM_SENSOR_DISTANCE],
    ['sensorAngle', sensorAngle, Math.PI],
    ['rotationAngle', rotationAngle, Math.PI],
    ['stepDistance', stepDistance, PHYSARUM_MAXIMUM_STEP_DISTANCE],
    ['depositAmount', depositAmount, GPU_PHYSARUM_NETWORK_MAXIMUM_DEPOSIT_AMOUNT],
    ['decay', decay, 1],
    ['attractorWeight', attractorWeight, PHYSARUM_MAXIMUM_ATTRACTOR_WEIGHT]
  ] as const) {
    validateFiniteNumber(PHYSARUM_NETWORK_ID, name, value);
    validateRequirement(
      PHYSARUM_NETWORK_ID,
      value >= 0 && value <= maximum,
      `${name} must be in [0, ${maximum}]`
    );
  }
  target.set([
    sensorDistance,
    sensorAngle,
    rotationAngle,
    stepDistance,
    Math.round(depositAmount * GPU_PHYSARUM_NETWORK_DEPOSIT_SCALE),
    decay,
    attractorWeight
  ]);
  return target;
}

/** Packs [stepCount, seed] for the caller's GPUParameterBuffer. */
export function getGPUPhysarumNetworkUint32ParameterValues(
  {stepCount, seed = 0}: GPUPhysarumNetworkUint32Settings,
  target: Uint32Array = new Uint32Array(GPU_PHYSARUM_NETWORK_UINT32_PARAMETER_LENGTH)
): Uint32Array {
  validateRequirement(
    PHYSARUM_NETWORK_ID,
    target.length >= GPU_PHYSARUM_NETWORK_UINT32_PARAMETER_LENGTH,
    `target must contain at least ${GPU_PHYSARUM_NETWORK_UINT32_PARAMETER_LENGTH} uint32 elements`
  );
  validateCapacity(PHYSARUM_NETWORK_ID, 'stepCount', stepCount, 0);
  validateCapacity(PHYSARUM_NETWORK_ID, 'seed', seed, 0);
  target.set([stepCount, seed]);
  return target;
}
