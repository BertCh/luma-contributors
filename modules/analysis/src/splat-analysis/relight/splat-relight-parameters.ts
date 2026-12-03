// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const SPLAT_RELIGHT_ID = 'gpu-splat-relight';

/** Float32 words in the relighting parameter block. */
export const GPU_SPLAT_RELIGHT_PARAMETER_LENGTH = 13;

// Bounds the lighting scale and captured RGB while leaving headroom for a sharp GGX lobe
// and for division by the minimum recoverable original diffuse factor.
export const MAXIMUM_RELIGHT_INPUT_MAGNITUDE = 65_536;
// Keeps the largest Trowbridge-Reitz distribution finite and replaces an ideal mirror delta.
export const MINIMUM_RELIGHT_ROUGHNESS = 1 / 16;
// A nearly unlit capture cannot constrain albedo. Bound the inverse scale to 1024.
export const MINIMUM_ORIGINAL_DIFFUSE_FACTOR = 1 / 1024;

type Vector3 = readonly [number, number, number];

/** Achromatic direct and sky lighting in a local Cartesian frame with +z up. */
export type GPUSplatRelightLighting = {
  /** Direction toward the sun. Defaults to +z. Use getSplatSunDirection for a geographic location. */
  sunDirection?: Vector3;
  /** Beam irradiance on a plane normal to the sun, in [0, 65536]. Default 1. */
  sunIrradiance?: number;
  /** Uniform upper-hemisphere radiance in [0, 65536]. Default 0.2. */
  skyRadiance?: number;
};

/** Per-frame settings shared by both relighting modes. */
export type GPUSplatRelightSettings = GPUSplatRelightLighting & {
  /** Perspective eye in scene space, used in material mode. Default [0, 0, 1]. */
  cameraPosition?: Vector3;
  /** Assumed unoccluded capture lighting for ratio mode. Defaults to overhead sun and uniform sky. */
  originalLighting?: GPUSplatRelightLighting;
};

function packLighting(
  lighting: GPUSplatRelightLighting,
  path: string
): readonly [number, number, number, number, number] {
  const {sunDirection = [0, 0, 1], sunIrradiance = 1, skyRadiance = 0.2} = lighting;
  const directionPath = `${path}sunDirection`;
  validateRequirement(
    SPLAT_RELIGHT_ID,
    sunDirection?.length === 3 &&
      Number.isFinite(sunDirection[0]) &&
      Number.isFinite(sunDirection[1]) &&
      Number.isFinite(sunDirection[2]),
    `${directionPath} must have three finite components`
  );
  const [east, north, up] = sunDirection;
  const largest = Math.max(Math.abs(east), Math.abs(north), Math.abs(up));
  validateRequirement(SPLAT_RELIGHT_ID, largest > 0, `${directionPath} must be nonzero`);
  const scaledEast = east / largest;
  const scaledNorth = north / largest;
  const scaledUp = up / largest;
  const length = Math.hypot(scaledEast, scaledNorth, scaledUp);
  validateFiniteNumber(
    SPLAT_RELIGHT_ID,
    `${path}sunIrradiance`,
    sunIrradiance,
    0,
    MAXIMUM_RELIGHT_INPUT_MAGNITUDE
  );
  validateFiniteNumber(
    SPLAT_RELIGHT_ID,
    `${path}skyRadiance`,
    skyRadiance,
    0,
    MAXIMUM_RELIGHT_INPUT_MAGNITUDE
  );
  return [scaledEast / length, scaledNorth / length, scaledUp / length, sunIrradiance, skyRadiance];
}

/**
 * Packs [sun.xyz, sunIrradiance, skyRadiance, camera.xyz, originalSun.xyz,
 * originalSunIrradiance, originalSkyRadiance] for a float32 GPUParameterBuffer.
 */
export function getGPUSplatRelightParameterValues(
  settings: GPUSplatRelightSettings = {}
): Float32Array {
  const {cameraPosition = [0, 0, 1], originalLighting = {}} = settings;
  validateRequirement(
    SPLAT_RELIGHT_ID,
    cameraPosition?.length === 3 &&
      [cameraPosition[0], cameraPosition[1], cameraPosition[2]].every(
        value => typeof value === 'number' && Number.isFinite(Math.fround(value))
      ),
    'cameraPosition must have three finite float32 components'
  );
  validateRequirement(
    SPLAT_RELIGHT_ID,
    originalLighting !== null && typeof originalLighting === 'object',
    'originalLighting must be given as an object'
  );
  return new Float32Array([
    ...packLighting(settings, ''),
    ...cameraPosition,
    ...packLighting(originalLighting, 'originalLighting.')
  ]);
}
