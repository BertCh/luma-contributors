// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateFiniteNumber} from '../../../analysis-core/kernels/gpu-contributor-utils';

/** One signed integer unit encodes this fraction of a natural-log odds unit. */
export const GPU_VOLUME_OCCUPANCY_FUSION_LOG_ODDS_SCALE = 1024;

/** Keeps the two uint32 tallies per cell within a single 32 MiB storage binding. */
export const MAXIMUM_OCCUPANCY_CELLS = 4 * 1024 * 1024;
/** Fits a dense sensor frame and bounds each cell's signed evidence sum to 2^30 units. */
export const MAXIMUM_OCCUPANCY_RAYS = 1024 * 1024;
/** Caps the worst-case free-space walk in one submission, independent of the device. */
export const MAXIMUM_OCCUPANCY_CELL_VISITS = 32 * 1024 * 1024;
/** Maximum magnitude of the log-odds change contributed by one ray. */
export const MAXIMUM_OCCUPANCY_EVIDENCE = 1;
/** Maximum saturation bound, leaving room for a full frame's evidence in signed arithmetic. */
export const MAXIMUM_OCCUPANCY_LOG_ODDS = 32;

export const OCCUPANCY_PARAMETER_WORDS = 3;

export type GPUVolumeOccupancyFusionSettings = {
  /** Negative inverse-sensor increment for each traversed free cell. Defaults to -0.5. */
  freeLogOdds?: number;
  /** Positive inverse-sensor increment for the cell containing a hit. Defaults to 1. */
  occupiedLogOdds?: number;
  /** Symmetric saturation bound applied once per updated cell per submission. Defaults to 4. */
  maximumLogOdds?: number;
};

/** Packs three unsigned fixed-point magnitudes for a uint32 GPUParameterBuffer. */
export function getGPUVolumeOccupancyFusionParameterValues(
  settings: GPUVolumeOccupancyFusionSettings = {}
): Uint32Array {
  const id = 'getGPUVolumeOccupancyFusionParameterValues';
  const {freeLogOdds = -0.5, occupiedLogOdds = 1, maximumLogOdds = 4} = settings;
  const minimumMagnitude = 1 / GPU_VOLUME_OCCUPANCY_FUSION_LOG_ODDS_SCALE;
  validateFiniteNumber(
    id,
    'freeLogOdds',
    freeLogOdds,
    -MAXIMUM_OCCUPANCY_EVIDENCE,
    -minimumMagnitude
  );
  validateFiniteNumber(
    id,
    'occupiedLogOdds',
    occupiedLogOdds,
    minimumMagnitude,
    MAXIMUM_OCCUPANCY_EVIDENCE
  );
  validateFiniteNumber(
    id,
    'maximumLogOdds',
    maximumLogOdds,
    minimumMagnitude,
    MAXIMUM_OCCUPANCY_LOG_ODDS
  );
  return Uint32Array.from([-freeLogOdds, occupiedLogOdds, maximumLogOdds], magnitude =>
    Math.round(magnitude * GPU_VOLUME_OCCUPANCY_FUSION_LOG_ODDS_SCALE)
  );
}
