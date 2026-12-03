// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {getRasterGridGeoreference} from '../../analysis-core/contracts/raster-grid';
import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateParameterTarget,
  validateRasterGrid,
  validateRasterGridOrthogonal
} from '../../raster-analysis/raster-band-utils';
import {
  RASTER_GRID_PARAMETER_LENGTH,
  writeRasterGridPrefix
} from '../../raster-analysis/cost-distance/raster-grid-utils';

/** A fixed-size GPU lookup table indexed directly by the unsigned surface class. */
export const GPU_TERRAIN_TRAVERSABILITY_MAXIMUM_SURFACE_CLASS_COUNT = 256;

export const TRAVERSABILITY_PARAMETER_SLOTS = {
  cellSizeIndex: 0,
  northEdgeIndex: 2,
  basePace: RASTER_GRID_PARAMETER_LENGTH,
  gradeSensitivity: 5,
  preferredGrade: 6,
  maximumSlope: 7,
  maximumStepHeight: 8,
  roughnessWeight: 9,
  surfaceClasses: 10
} as const;

/** Number of float32 values in the traversability parameter buffer. */
export const GPU_TERRAIN_TRAVERSABILITY_COST_PARAMETER_LENGTH =
  TRAVERSABILITY_PARAMETER_SLOTS.surfaceClasses +
  GPU_TERRAIN_TRAVERSABILITY_MAXIMUM_SURFACE_CLASS_COUNT;

/** Agent parameters. Grades are signed rise over horizontal ground distance, expressed as a ratio. */
export type GPUTerrainTraversabilityProfile = {
  /** Speed at preferredGrade, in km/h. Must be positive. */
  speedKilometresPerHour: number;
  /** Non-negative exponent multiplier for departure from preferredGrade. Defaults to 0. */
  gradeSensitivity?: number;
  /** Signed grade of maximum speed. Defaults to 0. */
  preferredGrade?: number;
  /** Maximum absolute grade. Omit for no cutoff. */
  maximumSlope?: number;
  /** Maximum DEM step height in metres. Omit to skip the step test. */
  maximumStepHeight?: number;
  /** Non-negative multiplier per metre of RMS detrended roughness. Defaults to 0. */
  roughnessWeight?: number;
};

/** Presets are example model parameters. Customize the limits for the intended agent and DEM. */
export const GPU_TERRAIN_TRAVERSABILITY_PROFILES = Object.freeze({
  pedestrian: Object.freeze({
    speedKilometresPerHour: 6,
    gradeSensitivity: 3.5,
    preferredGrade: -0.05
  }),
  wheelchair: Object.freeze({
    speedKilometresPerHour: 4,
    maximumSlope: 0.0833,
    maximumStepHeight: 0.02
  }),
  vehicle: Object.freeze({speedKilometresPerHour: 12, maximumSlope: 0.3}),
  robot: Object.freeze({speedKilometresPerHour: 3, maximumStepHeight: 0.15})
} satisfies Record<string, GPUTerrainTraversabilityProfile>);

export type GPUTerrainTraversabilityProfileName = keyof typeof GPU_TERRAIN_TRAVERSABILITY_PROFILES;

export type GPUTerrainTraversabilityCostSettings = {
  /** Named preset or custom profile. Default pedestrian. */
  profile?: GPUTerrainTraversabilityProfileName | GPUTerrainTraversabilityProfile;
  /**
   * Positive float32 multipliers indexed by unsigned class. Null entries and unlisted classes
   * are impassable. Required for any class to pass when a surface-class band is attached.
   */
  classMultipliers?: readonly (number | null)[];
};

/** Packs the affine-derived lengths and row edges, resolved profile and surface table for replay. */
export function getGPUTerrainTraversabilityCostParameterValues(
  settings: GPUTerrainTraversabilityCostSettings,
  grid: GPURasterMetadata,
  destination: Float32Array = new Float32Array(GPU_TERRAIN_TRAVERSABILITY_COST_PARAMETER_LENGTH)
): Float32Array {
  const identity = 'getGPUTerrainTraversabilityCostParameterValues';
  validateParameterTarget(identity, destination, GPU_TERRAIN_TRAVERSABILITY_COST_PARAMETER_LENGTH);
  validateRasterGrid(identity, grid);
  validateRasterGridOrthogonal(identity, grid);
  const {northEdge, southEdge} = getRasterGridGeoreference(grid);
  validateFiniteNumber(identity, 'grid.affine row 0 edge', northEdge);
  validateFiniteNumber(identity, 'grid.affine last row edge', southEdge);

  const selection = settings.profile ?? 'pedestrian';
  validateRequirement(
    identity,
    typeof selection !== 'string' || Object.hasOwn(GPU_TERRAIN_TRAVERSABILITY_PROFILES, selection),
    'profile must be pedestrian, wheelchair, vehicle, robot, or a custom profile'
  );
  const profile: GPUTerrainTraversabilityProfile =
    typeof selection === 'string' ? GPU_TERRAIN_TRAVERSABILITY_PROFILES[selection] : selection;
  const speed = profile.speedKilometresPerHour;
  const basePace = 3.6 / speed;
  validateFiniteNumber(identity, 'profile.speedKilometresPerHour', speed, 0);
  validateRequirement(
    identity,
    Math.fround(speed) > 0 && Math.fround(basePace) > 0 && Number.isFinite(Math.fround(basePace)),
    'profile.speedKilometresPerHour must be positive and yield positive finite float32 seconds per metre'
  );
  const gradeSensitivity = profile.gradeSensitivity ?? 0;
  const preferredGrade = profile.preferredGrade ?? 0;
  const roughnessWeight = profile.roughnessWeight ?? 0;
  validateFiniteNumber(identity, 'profile.gradeSensitivity', gradeSensitivity, 0);
  validateFiniteNumber(identity, 'profile.preferredGrade', preferredGrade);
  validateFiniteNumber(identity, 'profile.roughnessWeight', roughnessWeight, 0);
  const {maximumSlope, maximumStepHeight} = profile;
  if (maximumSlope !== undefined) {
    validateFiniteNumber(identity, 'profile.maximumSlope', maximumSlope, 0);
  }
  if (maximumStepHeight !== undefined) {
    validateFiniteNumber(identity, 'profile.maximumStepHeight', maximumStepHeight, 0);
  }
  const classMultipliers = settings.classMultipliers ?? [];
  const classCount = classMultipliers.length;
  validateCapacity(
    identity,
    'classMultipliers.length',
    classCount,
    0,
    GPU_TERRAIN_TRAVERSABILITY_MAXIMUM_SURFACE_CLASS_COUNT
  );
  const packedMultipliers = new Float32Array(classCount);
  for (let index = 0; index < classCount; index++) {
    const multiplier = classMultipliers[index];
    if (multiplier === null) continue;
    validateFiniteNumber(identity, `classMultipliers[${index}]`, multiplier, 0);
    validateRequirement(
      identity,
      Math.fround(multiplier) > 0,
      `classMultipliers[${index}] must be positive after float32 conversion or null for impassable`
    );
    packedMultipliers[index] = multiplier;
  }
  const slots = TRAVERSABILITY_PARAMETER_SLOTS;
  writeRasterGridPrefix(destination, grid);
  destination.set(
    [
      basePace,
      gradeSensitivity,
      preferredGrade,
      maximumSlope ?? -1,
      maximumStepHeight ?? -1,
      roughnessWeight
    ],
    slots.basePace
  );
  destination.fill(0, slots.surfaceClasses, GPU_TERRAIN_TRAVERSABILITY_COST_PARAMETER_LENGTH);
  destination.set(packedMultipliers, slots.surfaceClasses);
  return destination;
}
