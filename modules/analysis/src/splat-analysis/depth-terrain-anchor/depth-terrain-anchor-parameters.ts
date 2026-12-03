// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const DEPTH_TERRAIN_ANCHOR_ID = 'gpu-depth-terrain-anchor';
export const DEPTH_ANCHOR_WORKGROUP_SIZE = 64;
// DEM median histograms retain a fixed subdivision count per populated quantile bin.
export const HISTOGRAM_SUBBINS = 256;
// Quantile keys group round-off in model rays reprojected through float32 camera intrinsics.
export const LOG_FIT_KEY_SCALE = 65536;
export const COLOR_TILE_AXIS = 8;
export const METRIC_NEAR_RANGE = 15;
export const NO_RESIDUAL_CUTOFF = -1;
const MAXIMUM_UINT32 = 0xffffffff;
// Positive subnormal inputs can be flushed to zero by the GPU.
export const MINIMUM_NORMAL_FLOAT = 2 ** -126;
export const CAMERA_ROTATION_TOLERANCE = 1e-5;

export const ANCHOR_PARAMETER = {
  focalX: 0,
  skew: 1,
  principalX: 2,
  focalY: 3,
  principalY: 4,
  cameraToEnu: 5,
  eye: 14,
  minimumPredictedRange: 17,
  maximumPredictedRange: 18,
  minimumTerrainRange: 19,
  maximumTerrainRange: 20,
  nearRadius: 21,
  objectMargin: 22,
  minimumObjectGap: 23,
  correctionSigma: 24,
  maximumCorrectionLogResidual: 25,
  minimumCorrectionWeight: 26,
  edgeRatio: 27,
  sigmaFraction: 28,
  flatFraction: 29,
  maximumStretch: 30,
  opacity: 31,
  minimumBinSamplesLow: 32,
  minimumBinSamplesHigh: 33
} as const;

/** Number of float32 rows consumed from the packed parameter view. */
export const GPU_DEPTH_TERRAIN_ANCHOR_PARAMETER_LENGTH = 34;

/** Per-frame camera and numerical settings. Ranges and ENU coordinates are in meters. */
export type GPUDepthTerrainAnchorSettings = {
  /** Row-major pinhole K in pixels on the anchor input grid. For terrain producer stride s,
   * divide focal lengths and skew by s and transform each principal point p to
   * (p - floor(s / 2) - 0.5) / s + 0.5. At stride one, use the original intrinsics. */
  intrinsics: readonly [number, number, number, number, number, number, number, number, number];
  /** Proper row-major rotation from camera right/down/forward to east/north/up. */
  cameraToEnu: readonly [number, number, number, number, number, number, number, number, number];
  /** Camera eye in the output ENU frame. */
  eye: readonly [number, number, number];
  /** Inclusive lower model-ray bound used in the fit. Defaults to 0.25. */
  minimumPredictedRange?: number;
  /** Inclusive upper model-ray bound used in the fit. Defaults to 3000. */
  maximumPredictedRange?: number;
  /** Inclusive lower DEM range used in the fit. Defaults to 15. */
  minimumTerrainRange?: number;
  /** Inclusive upper DEM range used in the fit. Defaults to 3000. */
  maximumTerrainRange?: number;
  /** Near/far split in meters. Defaults to 150. */
  nearRadius?: number;
  /** Required fractional foreground margin relative to DEM range. Defaults to 0.5. */
  objectMargin?: number;
  /** Required absolute foreground gap in meters. Defaults to 3. */
  minimumObjectGap?: number;
  /** Gaussian standard deviation in image pixels, at least 0.25. Defaults to 4. */
  correctionSigma?: number;
  /** Optional maximum absolute log residual admitted to the correction field. */
  maximumCorrectionLogResidual?: number;
  /** Minimum supported Gaussian mass in [0, 1]. One requires a seed at every tap. Defaults to 0.001. */
  minimumCorrectionWeight?: number;
  /** Reject flying pixels above this ratio of maximum to minimum anchored model z in a 3 by 3 lift window.
   *  Zero disables the check. Defaults to 1.5. */
  edgeRatio?: number;
  /** Splat sigma as a multiple of the projected strided pixel size. Defaults to 0.6. */
  sigmaFraction?: number;
  /** Normal-axis sigma fraction in (0, 1]. Defaults to 0.15. */
  flatFraction?: number;
  /** Maximum view-dependent tangential stretch, at least one. Defaults to 4. */
  maximumStretch?: number;
  /** Minimum population of an occupied quantile bin. Defaults to 4. */
  minimumBinSamples?: number;
  /** Linear splat opacity in [0, 1]. Defaults to 1. */
  opacity?: number;
};

/** Validates and packs parameters for a caller-owned float32 GPUParameterBuffer. */
export function getGPUDepthTerrainAnchorParameterValues(
  settings: GPUDepthTerrainAnchorSettings,
  target = new Float32Array(GPU_DEPTH_TERRAIN_ANCHOR_PARAMETER_LENGTH)
): Float32Array {
  const id = DEPTH_TERRAIN_ANCHOR_ID;
  validateRequirement(
    id,
    target instanceof Float32Array && target.length === GPU_DEPTH_TERRAIN_ANCHOR_PARAMETER_LENGTH,
    `target must contain ${GPU_DEPTH_TERRAIN_ANCHOR_PARAMETER_LENGTH} float32 rows`
  );
  const {intrinsics, cameraToEnu, eye} = settings;
  validateRequirement(
    id,
    intrinsics?.length === 9 &&
      Array.from(intrinsics).every(value => Number.isFinite(Math.fround(value))) &&
      intrinsics[3] === 0 &&
      intrinsics[6] === 0 &&
      intrinsics[7] === 0 &&
      intrinsics[8] === 1,
    'intrinsics must be finite float32 row-major [focalX, skew, principalX, 0, focalY, principalY, 0, 0, 1]'
  );
  validateFiniteNumber(id, 'intrinsics.focalX', intrinsics[0], MINIMUM_NORMAL_FLOAT);
  validateFiniteNumber(id, 'intrinsics.focalY', intrinsics[4], MINIMUM_NORMAL_FLOAT);
  validateRequirement(
    id,
    cameraToEnu?.length === 9 && Array.from(cameraToEnu).every(Number.isFinite),
    'cameraToEnu must contain nine finite rotation values'
  );
  const [
    rightEast,
    downEast,
    forwardEast,
    rightNorth,
    downNorth,
    forwardNorth,
    rightUp,
    downUp,
    forwardUp
  ] = Array.from(cameraToEnu, Math.fround);
  validateRequirement(
    id,
    Math.abs(Math.hypot(rightEast, rightNorth, rightUp) - 1) <= CAMERA_ROTATION_TOLERANCE &&
      Math.abs(Math.hypot(downEast, downNorth, downUp) - 1) <= CAMERA_ROTATION_TOLERANCE &&
      Math.abs(rightEast * downEast + rightNorth * downNorth + rightUp * downUp) <=
        CAMERA_ROTATION_TOLERANCE &&
      Math.hypot(
        rightNorth * downUp - rightUp * downNorth - forwardEast,
        rightUp * downEast - rightEast * downUp - forwardNorth,
        rightEast * downNorth - rightNorth * downEast - forwardUp
      ) <= CAMERA_ROTATION_TOLERANCE,
    'cameraToEnu must be a proper orthonormal rotation within 1e-5 in float32'
  );
  validateRequirement(
    id,
    eye?.length === 3 && Array.from(eye).every(value => Number.isFinite(Math.fround(value))),
    'eye must contain three finite float32 ENU coordinates'
  );

  const values = {
    minimumPredictedRange: settings.minimumPredictedRange ?? 0.25,
    maximumPredictedRange: settings.maximumPredictedRange ?? 3000,
    minimumTerrainRange: settings.minimumTerrainRange ?? 15,
    maximumTerrainRange: settings.maximumTerrainRange ?? 3000,
    nearRadius: settings.nearRadius ?? 150,
    objectMargin: settings.objectMargin ?? 0.5,
    minimumObjectGap: settings.minimumObjectGap ?? 3,
    correctionSigma: settings.correctionSigma ?? 4,
    maximumCorrectionLogResidual: settings.maximumCorrectionLogResidual ?? NO_RESIDUAL_CUTOFF,
    minimumCorrectionWeight: settings.minimumCorrectionWeight ?? 0.001,
    edgeRatio: settings.edgeRatio ?? 1.5,
    sigmaFraction: settings.sigmaFraction ?? 0.6,
    flatFraction: settings.flatFraction ?? 0.15,
    maximumStretch: settings.maximumStretch ?? 4,
    opacity: settings.opacity ?? 1
  };
  for (const [rangeName, minimum, maximum] of [
    ['Predicted', values.minimumPredictedRange, values.maximumPredictedRange],
    ['Terrain', values.minimumTerrainRange, values.maximumTerrainRange]
  ] as const) {
    validateFiniteNumber(id, `minimum${rangeName}Range`, minimum, MINIMUM_NORMAL_FLOAT);
    validateFiniteNumber(id, `maximum${rangeName}Range`, maximum, MINIMUM_NORMAL_FLOAT);
    validateRequirement(
      id,
      Math.fround(Math.log(Math.fround(maximum))) > Math.fround(Math.log(Math.fround(minimum))),
      `maximum${rangeName}Range must exceed minimum${rangeName}Range in float32 log space`
    );
  }
  validateFiniteNumber(id, 'nearRadius', values.nearRadius, MINIMUM_NORMAL_FLOAT);
  validateFiniteNumber(id, 'objectMargin', values.objectMargin, 0, 1);
  validateFiniteNumber(id, 'minimumObjectGap', values.minimumObjectGap, 0);
  validateFiniteNumber(id, 'correctionSigma', values.correctionSigma, 0.25);
  if (settings.maximumCorrectionLogResidual !== undefined) {
    validateFiniteNumber(
      id,
      'maximumCorrectionLogResidual',
      values.maximumCorrectionLogResidual,
      0
    );
  }
  const minimumBinSamples = settings.minimumBinSamples ?? 4;
  validateCapacity(id, 'minimumBinSamples', minimumBinSamples, 1, MAXIMUM_UINT32);
  validateFiniteNumber(id, 'minimumCorrectionWeight', values.minimumCorrectionWeight, 0, 1);
  validateFiniteNumber(id, 'edgeRatio', values.edgeRatio, values.edgeRatio === 0 ? 0 : 1);
  validateFiniteNumber(id, 'sigmaFraction', values.sigmaFraction, MINIMUM_NORMAL_FLOAT);
  validateFiniteNumber(id, 'flatFraction', values.flatFraction, MINIMUM_NORMAL_FLOAT, 1);
  validateFiniteNumber(id, 'maximumStretch', values.maximumStretch, 1);
  validateFiniteNumber(id, 'opacity', values.opacity, 0, 1);

  target.set([intrinsics[0], intrinsics[1], intrinsics[2], intrinsics[4], intrinsics[5]]);
  target.set(cameraToEnu, ANCHOR_PARAMETER.cameraToEnu);
  target.set(eye, ANCHOR_PARAMETER.eye);
  for (const [name, value] of Object.entries(values)) {
    target[ANCHOR_PARAMETER[name as keyof typeof values]] = value;
  }
  // Two exact 16-bit halves preserve the full uint32 range in a float32 parameter buffer.
  target[ANCHOR_PARAMETER.minimumBinSamplesLow] = minimumBinSamples & 0xffff;
  target[ANCHOR_PARAMETER.minimumBinSamplesHigh] = minimumBinSamples >>> 16;
  return target;
}
