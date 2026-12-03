// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  MAXIMUM_CAMERA_DEPTH as MAXIMUM_RANGE,
  MINIMUM_CAMERA_DEPTH as MINIMUM_RANGE,
  MINIMUM_CAMERA_DEPTH_RESOLUTION as MINIMUM_RANGE_RESOLUTION
} from '../../../analysis-core/contracts/depth-camera-limits';

export {MAXIMUM_RANGE, MINIMUM_RANGE, MINIMUM_RANGE_RESOLUTION};

export const SPLAT_DEPTH_CAMERA_ID = 'splat-depth-camera';

export const SPLAT_DEPTH_CAMERA_PARAMETER_WORD = {
  seed: 0,
  minimumRange: 1,
  maximumRange: 2,
  rangeSigmaIntercept: 3,
  rangeSigmaSlope: 4,
  rangeResolution: 5,
  incidenceDropout: 6
} as const;

/** Number of uint32 words in the per-frame camera settings view. */
export const GPU_SPLAT_DEPTH_CAMERA_PARAMETER_LENGTH = 7;

/** Per-frame clipping and noise settings in local scene units. */
export type GPUSplatDepthCameraSettings = {
  /** Inclusive near range. Defaults to approximately 0.0001. */
  minimumRange?: number;
  /** Inclusive far range. Defaults to 10,000,000 and must exceed minimumRange. */
  maximumRange?: number;
  /** Gaussian range standard deviation at range zero. Defaults to zero. */
  rangeSigmaIntercept?: number;
  /** Standard deviation added per unit of clean range, in [0, 1]. Defaults to zero. */
  rangeSigmaSlope?: number;
  /** Round to the nearest multiple with half ties up. Zero disables rounding and is the default. */
  rangeResolution?: number;
  /** Dropout probability at grazing incidence, in [0, 1]. Defaults to zero. */
  incidenceDropout?: number;
  /** Full uint32 Philox seed. Defaults to zero. */
  seed?: number;
};

/** Packs a uint32 GPUParameterBuffer update. All words except the seed are float32 bit patterns. */
export function getGPUSplatDepthCameraParameterValues(
  settings: GPUSplatDepthCameraSettings = {}
): Uint32Array {
  const {
    seed = 0,
    minimumRange = MINIMUM_RANGE,
    maximumRange = MAXIMUM_RANGE,
    rangeSigmaIntercept = 0,
    rangeSigmaSlope = 0,
    rangeResolution = 0,
    incidenceDropout = 0
  } = settings;
  const id = SPLAT_DEPTH_CAMERA_ID;
  validateCapacity(id, 'seed', seed, 0);
  validateFiniteNumber(id, 'minimumRange', minimumRange, MINIMUM_RANGE, MAXIMUM_RANGE);
  validateFiniteNumber(id, 'maximumRange', maximumRange, MINIMUM_RANGE, MAXIMUM_RANGE);
  validateRequirement(
    id,
    Math.fround(maximumRange) > Math.fround(minimumRange),
    'maximumRange must exceed minimumRange in float32'
  );
  validateFiniteNumber(id, 'rangeSigmaIntercept', rangeSigmaIntercept, 0, MAXIMUM_RANGE);
  validateFiniteNumber(id, 'rangeSigmaSlope', rangeSigmaSlope, 0, 1);
  validateFiniteNumber(id, 'rangeResolution', rangeResolution, 0, MAXIMUM_RANGE);
  validateRequirement(
    id,
    rangeResolution === 0 || Math.fround(rangeResolution) >= MINIMUM_RANGE_RESOLUTION,
    `rangeResolution must be zero or at least ${MINIMUM_RANGE_RESOLUTION}`
  );
  validateFiniteNumber(id, 'incidenceDropout', incidenceDropout, 0, 1);

  const word = SPLAT_DEPTH_CAMERA_PARAMETER_WORD;
  const values = new Float32Array(GPU_SPLAT_DEPTH_CAMERA_PARAMETER_LENGTH);
  values[word.minimumRange] = minimumRange;
  values[word.maximumRange] = maximumRange;
  values[word.rangeSigmaIntercept] = rangeSigmaIntercept;
  values[word.rangeSigmaSlope] = rangeSigmaSlope;
  values[word.rangeResolution] = rangeResolution;
  values[word.incidenceDropout] = incidenceDropout;
  const words = new Uint32Array(values.buffer);
  words[word.seed] = seed;
  return words;
}
