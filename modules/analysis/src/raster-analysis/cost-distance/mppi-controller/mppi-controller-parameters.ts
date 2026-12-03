// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';

export const MPPI_CONTROLLER_ID = 'mppi-controller';

/** Caps work per segment of the published fixed-order reduction and rollout scratch. */
export const MAXIMUM_MPPI_ROLLOUT_COUNT = 8192;
/** Caps the sequential integration work per rollout and the size of the control horizon. */
export const MAXIMUM_MPPI_STEP_COUNT = 128;
/** Leaves fractional pixel precision for segment intersections in float32. */
export const MAXIMUM_MPPI_GRID_AXIS = 2 ** 20;
/** An axis of the sweep can intersect at most six closed cells over a four-pixel displacement. */
export const MAXIMUM_MPPI_STEP_PIXELS = 4;
/** Smallest positive time step, temperature or nonzero exploration scale. */
export const MINIMUM_MPPI_POSITIVE_PARAMETER = 2 ** -20;
/** Caps the sampled-control arithmetic, including the likelihood correction at minimum noise. */
export const MAXIMUM_MPPI_VELOCITY = 1e6;

/** Length in uint32 words of the mixed float32/uint32 parameter record. */
export const GPU_MPPI_CONTROLLER_PARAMETER_LENGTH = 14;

export function validateMPPICounts(id: string, stepCount: number, rolloutCount: number): void {
  validateCapacity(id, 'stepCount', stepCount, 1, MAXIMUM_MPPI_STEP_COUNT);
  validateCapacity(id, 'rolloutCount', rolloutCount, 1, MAXIMUM_MPPI_ROLLOUT_COUNT);
}

export type GPUMPPIControllerSettings = {
  /** Initial planar position in the same local coordinates and units as the raster affine. */
  initialPosition: readonly [number, number];
  /** Terminal goal in those coordinates. */
  goalPosition: readonly [number, number];
  /** Positive integration step. */
  timeStep: number;
  /** Positive bound on the absolute value of each velocity component. */
  maximumVelocity: number;
  /** Isotropic velocity perturbation scale. Zero disables perturbation and the likelihood term. */
  noiseStandardDeviation: number;
  /** Positive path-integral temperature in cost units. */
  temperature: number;
  /** Running raster cost multiplier, default 1. The unscaled time-step and cell-cost products must be finite in float32. */
  fieldWeight?: number;
  /** Squared terminal distance multiplier, default 1. Its product must be finite in float32 before temperature scaling. */
  goalWeight?: number;
  /** Distance grid only. Cells at or below this clearance are forbidden. Default 0. */
  minimumClearance?: number;
  /** Distance grid only. Shortfall below this clearance is penalized quadratically. Defaults to the minimum. */
  preferredClearance?: number;
  /** Philox seed, the full uint32 range. */
  seed: number;
  /** Philox scenario, the full uint32 range. Defaults to zero. Change it for a fresh ensemble. */
  scenario?: number;
};

/** Pack twelve float32 coordinate, dynamics and cost values followed by two uint32 keys. */
export function getGPUMPPIControllerParameterValues(
  settings: GPUMPPIControllerSettings,
  destination = new Uint32Array(GPU_MPPI_CONTROLLER_PARAMETER_LENGTH)
): Uint32Array {
  const {
    initialPosition: [initialX, initialY],
    goalPosition: [goalX, goalY],
    timeStep,
    maximumVelocity,
    noiseStandardDeviation,
    temperature,
    fieldWeight = 1,
    goalWeight = 1,
    minimumClearance = 0,
    preferredClearance = minimumClearance,
    seed,
    scenario = 0
  } = settings;
  const id = MPPI_CONTROLLER_ID;
  validateRequirement(
    id,
    destination.length >= GPU_MPPI_CONTROLLER_PARAMETER_LENGTH,
    `destination must contain at least ${GPU_MPPI_CONTROLLER_PARAMETER_LENGTH} uint32 words`
  );
  validateFiniteNumber(id, 'initialPosition[0]', initialX);
  validateFiniteNumber(id, 'initialPosition[1]', initialY);
  validateFiniteNumber(id, 'goalPosition[0]', goalX);
  validateFiniteNumber(id, 'goalPosition[1]', goalY);
  validateFiniteNumber(id, 'timeStep', timeStep, MINIMUM_MPPI_POSITIVE_PARAMETER);
  validateFiniteNumber(
    id,
    'maximumVelocity',
    maximumVelocity,
    MINIMUM_MPPI_POSITIVE_PARAMETER,
    MAXIMUM_MPPI_VELOCITY
  );
  if (noiseStandardDeviation !== 0) {
    validateRequirement(
      id,
      typeof noiseStandardDeviation === 'number' &&
        Math.fround(noiseStandardDeviation) >= MINIMUM_MPPI_POSITIVE_PARAMETER &&
        Math.fround(noiseStandardDeviation) <= MAXIMUM_MPPI_VELOCITY,
      `noiseStandardDeviation must be zero or in [${MINIMUM_MPPI_POSITIVE_PARAMETER}, ${MAXIMUM_MPPI_VELOCITY}] in float32`
    );
  }
  validateFiniteNumber(id, 'temperature', temperature, MINIMUM_MPPI_POSITIVE_PARAMETER);
  validateFiniteNumber(id, 'fieldWeight', fieldWeight, 0);
  validateFiniteNumber(id, 'goalWeight', goalWeight, 0);
  validateFiniteNumber(id, 'minimumClearance', minimumClearance, 0);
  validateFiniteNumber(id, 'preferredClearance', preferredClearance, Math.fround(minimumClearance));
  validateCapacity(id, 'seed', seed, 0, 0xffffffff);
  validateCapacity(id, 'scenario', scenario, 0, 0xffffffff);
  const floatWords = new Float32Array(destination.buffer, destination.byteOffset, 12);
  floatWords.set([
    initialX,
    initialY,
    goalX,
    goalY,
    timeStep,
    maximumVelocity,
    noiseStandardDeviation,
    temperature,
    fieldWeight,
    goalWeight,
    minimumClearance,
    preferredClearance
  ]);
  destination[12] = seed;
  destination[13] = scenario;
  return destination;
}
