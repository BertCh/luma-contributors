// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const TERRAIN_SLOPE_STABILITY_ID = 'terrain-slope-stability';

/** Maximum calibrated percent rise. Keeps the squared slope cosine in normal float32. */
export const GPU_TERRAIN_SLOPE_STABILITY_MAXIMUM_PERCENT_RISE = 100 * 2 ** 62;

export const SLOPE_STABILITY_PARAMETER_SLOT = {
  soilDepth: 0,
  unsaturatedUnitWeight: 1,
  saturatedUnitWeight: 2,
  waterUnitWeight: 3,
  cohesion: 4,
  frictionAngleDegrees: 5,
  waterTableFraction: 6
} as const;

/** Number of packed float32 words per scenario. */
export const GPU_TERRAIN_SLOPE_STABILITY_PARAMETER_LENGTH = 7;

/** Vertical depth and effective-stress parameters for one soil scenario. */
export type GPUTerrainSlopeStabilitySettings = {
  /** Vertical depth from ground to the assumed slip plane in meters. Must be positive. */
  soilDepth: number;
  /** Bulk unit weight above the water table in kN/m³. Must be positive. */
  unsaturatedUnitWeight: number;
  /** Bulk unit weight below the water table in kN/m³. Must be at least the unsaturated weight. */
  saturatedUnitWeight: number;
  /** Water unit weight in kN/m³. Must be positive and smaller than the saturated weight. */
  waterUnitWeight: number;
  /** Effective cohesion in kPa (kN/m²). Must be nonnegative. */
  cohesion: number;
  /** Effective friction angle in degrees in [0, 90). */
  frictionAngleDegrees: number;
  /** Fraction of the vertical depth below the water table. Zero is dry and one is saturated. */
  waterTableFraction: number;
};

/** Packs one scenario for upload to a float32 GPUParameterBuffer or a lane-major batch. */
export function getGPUTerrainSlopeStabilityParameterValues(
  settings: GPUTerrainSlopeStabilitySettings
): Float32Array {
  const id = TERRAIN_SLOPE_STABILITY_ID;
  validateRequirement(
    id,
    settings !== null && typeof settings === 'object',
    'settings must provide one soil record'
  );
  const names = Object.keys(
    SLOPE_STABILITY_PARAMETER_SLOT
  ) as (keyof GPUTerrainSlopeStabilitySettings)[];
  const values = new Float32Array(GPU_TERRAIN_SLOPE_STABILITY_PARAMETER_LENGTH);
  for (const name of names) {
    const value = settings[name];
    const maximum =
      name === 'waterTableFraction' ? 1 : name === 'frictionAngleDegrees' ? 90 : Infinity;
    validateFiniteNumber(id, name, value, 0, maximum);
    values[SLOPE_STABILITY_PARAMETER_SLOT[name]] = value;
  }
  const {
    soilDepth,
    unsaturatedUnitWeight,
    saturatedUnitWeight,
    waterUnitWeight,
    frictionAngleDegrees
  } = SLOPE_STABILITY_PARAMETER_SLOT;
  validateRequirement(id, values[soilDepth] > 0, 'soilDepth must be positive in float32');
  validateRequirement(
    id,
    values[unsaturatedUnitWeight] > 0,
    'unsaturatedUnitWeight must be positive in float32'
  );
  validateRequirement(
    id,
    values[waterUnitWeight] > 0,
    'waterUnitWeight must be positive in float32'
  );
  validateRequirement(
    id,
    values[saturatedUnitWeight] >= values[unsaturatedUnitWeight] &&
      values[saturatedUnitWeight] > values[waterUnitWeight],
    'saturatedUnitWeight must be at least unsaturatedUnitWeight and greater than waterUnitWeight in float32'
  );
  validateRequirement(
    id,
    values[frictionAngleDegrees] < 90,
    'frictionAngleDegrees must be less than 90 in float32'
  );
  return values;
}
