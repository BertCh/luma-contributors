// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateFiniteNumber} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {GPU_SPLAT_DEFAULT_SUPPORT_SIGMA} from '../../operations/splat-limits';
import {
  MAXIMUM_LOCAL_METERS,
  MAXIMUM_SUPPORT_SIGMA,
  MINIMUM_RADIUS_METERS,
  MINIMUM_SUPPORT_SIGMA
} from '../splat-walkable-surface-parameters';

export const SPLAT_CLEARANCE_CORRIDOR_ID = 'gpu-splat-clearance-corridor';

/** Bounds waypoint and candidate scratch even when the scene is empty. */
export const GPU_SPLAT_CLEARANCE_CORRIDOR_MAXIMUM_WAYPOINTS = 4_097;
/** Bounds exhaustive sphere–ellipsoid contact work and keeps the pair binding at or below 1 MiB. */
export const GPU_SPLAT_CLEARANCE_CORRIDOR_MAXIMUM_COLLISION_PAIRS = 262_144;
/** Both endpoints and three equally spaced interior values of the clearance interval. */
export const GPU_SPLAT_CLEARANCE_CORRIDOR_CLEARANCE_LEVEL_COUNT = 5;
/** Float32 words in [sigmaLevel, minimumClearance, maximumClearance] order. */
export const GPU_SPLAT_CLEARANCE_CORRIDOR_PARAMETER_LENGTH = 3;

export type GPUSplatClearanceCorridorSettings = {
  /** Gaussian semi-axis multiplier in [1/256, 16]. Defaults to 3. */
  sigmaLevel?: number;
  /** Smallest tested clearance in meters, in [2^-14, 65536]. Defaults to 0.25. */
  minimumClearance?: number;
  /** Largest tested clearance in meters, in [minimumClearance, 65536]. Defaults to max(1, minimumClearance). */
  maximumClearance?: number;
};

/** Packs frame settings for a float32 GPUParameterBuffer. */
export function getGPUSplatClearanceCorridorParameterValues(
  settings: GPUSplatClearanceCorridorSettings = {},
  id = SPLAT_CLEARANCE_CORRIDOR_ID
): Float32Array {
  const {sigmaLevel = GPU_SPLAT_DEFAULT_SUPPORT_SIGMA, minimumClearance = 0.25} = settings;
  validateFiniteNumber(id, 'sigmaLevel', sigmaLevel, MINIMUM_SUPPORT_SIGMA, MAXIMUM_SUPPORT_SIGMA);
  validateFiniteNumber(
    id,
    'minimumClearance',
    minimumClearance,
    MINIMUM_RADIUS_METERS,
    MAXIMUM_LOCAL_METERS
  );
  const maximumClearance = settings.maximumClearance ?? Math.max(1, minimumClearance);
  validateFiniteNumber(
    id,
    'maximumClearance',
    maximumClearance,
    Math.fround(minimumClearance),
    MAXIMUM_LOCAL_METERS
  );
  return new Float32Array([sigmaLevel, minimumClearance, maximumClearance]);
}
