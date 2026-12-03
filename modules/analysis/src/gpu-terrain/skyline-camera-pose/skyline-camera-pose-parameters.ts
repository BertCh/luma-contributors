// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateFiniteNumber,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const SKYLINE_CAMERA_POSE_ID = 'skyline-camera-pose';
/** Pixel and bin indices and sums of validity flags must be representable in float32. */
export const MAXIMUM_EXACT_SKYLINE_COUNT = 2 ** 24;
/** Each tiled reduction dispatch uses a uint32 linear invocation index. */
export const MAXIMUM_SKYLINE_INVOCATIONS = 0xffffffff;
/** Minimum support for the four fitted parameters. */
export const MINIMUM_SKYLINE_COLUMNS = 4;
/** Keep the pinhole model away from the poles and the singular FOV endpoints. */
export const MAXIMUM_SKYLINE_PITCH = 89;
export const MINIMUM_SKYLINE_FIELD_OF_VIEW = 1;
export const MAXIMUM_SKYLINE_FIELD_OF_VIEW = 179;
/** Squared horizontal ray length below which compass azimuth is numerically undefined. */
export const MINIMUM_SKYLINE_HORIZONTAL_LENGTH_SQUARED = 1e-12;
/** A near-tangent row ray cannot safely convert an angular mismatch to image-row pixels. */
export const MINIMUM_SKYLINE_ROW_SENSITIVITY = 1e-6;
/** Bound how many neighboring segments one column can inspect before charging the cutoff. */
export const MAXIMUM_SKYLINE_CROSSING_SEGMENTS = 16;
export const SKYLINE_CROSSING_BISECTION_STEPS = 10;
/** At higher bin densities, retain low ray components when recovering the local bin phase. */
export const MAXIMUM_SKYLINE_FLOAT32_AZIMUTH_COUNT = 2 ** 16;

/** Camera angles in degrees. Yaw is clockwise from grid north, pitch is positive up,
 * and positive roll moves the right end of a level horizon up in the image. */
export type SkylineCameraPose = {
  yaw: number;
  pitch: number;
  roll: number;
  horizontalFieldOfView: number;
};

/** Shape and flattened index order (yaw fastest, then pitch, roll and horizontal FOV). */
export type GPUSkylineCameraPoseGrid = {
  yawCount: number;
  pitchCount: number;
  rollCount: number;
  fieldOfViewCount: number;
};

/** Uniformly spaced axis, in degrees. A singleton has a step of zero. */
export type SkylineCameraPoseAxis = {start: number; step: number};

/** Settings shared by the GPU grid search and CPU polish. */
export type GPUSkylineCameraPoseSettings = {
  imageHeight: number;
  yaw: SkylineCameraPoseAxis;
  pitch: SkylineCameraPoseAxis;
  roll: SkylineCameraPoseAxis;
  horizontalFieldOfView: SkylineCameraPoseAxis;
  /** Truncated L1 cutoff in image-row pixels. Defaults to 4. */
  truncationPixels?: number;
  /** Minimum DEM overlap as a fraction of observed columns. Defaults to 0.5. */
  minimumOverlap?: number;
  /** First global bin of the horizon window, which may wrap across north. Defaults to 0. */
  firstAzimuthIndex?: number;
};

/** Scalar slots of the packed float32 parameters view. */
export const SKYLINE_PARAMETER_SLOTS = {
  yawStart: 0,
  yawStep: 1,
  pitchStart: 2,
  pitchStep: 3,
  rollStart: 4,
  rollStep: 5,
  fieldOfViewStart: 6,
  fieldOfViewStep: 7,
  imageHeight: 8,
  truncation: 9,
  minimumOverlap: 10,
  firstAzimuthIndex: 11
} as const;

/** Number of float32 rows in the per-frame parameters view. */
export const GPU_SKYLINE_CAMERA_POSE_PARAMETER_LENGTH = 12;

export function validateSkylineGrid(id: string, grid: GPUSkylineCameraPoseGrid): number {
  const names = ['yawCount', 'pitchCount', 'rollCount', 'fieldOfViewCount'] as const;
  for (const name of names) {
    validateCapacity(id, `grid.${name}`, grid?.[name], 1, MAXIMUM_EXACT_SKYLINE_COUNT);
  }
  const count = grid.yawCount * grid.pitchCount * grid.rollCount * grid.fieldOfViewCount;
  validateMaximumCount(id, 'grid cell count', count, MAXIMUM_SKYLINE_INVOCATIONS);
  return count;
}

function validateAxis(
  id: string,
  parameters: ArrayLike<number>,
  startSlot: number,
  name: string,
  count: number,
  minimum: number,
  maximum: number,
  circular: boolean
): void {
  const start = parameters[startSlot];
  const step = parameters[startSlot + 1];
  const span = Math.fround((count - 1) * step);
  const end = Math.fround(start + span);
  validateRequirement(
    id,
    Number.isFinite(start) &&
      start >= minimum &&
      (circular ? start < maximum : start <= maximum) &&
      Number.isFinite(step) &&
      (count === 1 ? step === 0 : step > 0) &&
      (circular ? span < 360 : end <= maximum),
    `${name} must have a start in ${circular ? '[0, 360)' : `[${minimum}, ${maximum}]`}, a zero step for one sample or a positive step for multiple samples, and ${circular ? 'a span below 360 degrees' : `an end at most ${maximum} degrees`}`
  );
}

export function validateSkylineParameters(
  id: string,
  grid: GPUSkylineCameraPoseGrid,
  parameters: ArrayLike<number>
): void {
  validateRequirement(
    id,
    parameters?.length === GPU_SKYLINE_CAMERA_POSE_PARAMETER_LENGTH,
    `parameters must have ${GPU_SKYLINE_CAMERA_POSE_PARAMETER_LENGTH} float32 rows`
  );
  const slots = SKYLINE_PARAMETER_SLOTS;
  validateAxis(id, parameters, slots.yawStart, 'yaw', grid.yawCount, 0, 360, true);
  validateAxis(
    id,
    parameters,
    slots.pitchStart,
    'pitch',
    grid.pitchCount,
    -MAXIMUM_SKYLINE_PITCH,
    MAXIMUM_SKYLINE_PITCH,
    false
  );
  validateAxis(id, parameters, slots.rollStart, 'roll', grid.rollCount, -180, 180, false);
  validateAxis(
    id,
    parameters,
    slots.fieldOfViewStart,
    'horizontalFieldOfView',
    grid.fieldOfViewCount,
    MINIMUM_SKYLINE_FIELD_OF_VIEW,
    MAXIMUM_SKYLINE_FIELD_OF_VIEW,
    false
  );
  validateCapacity(
    id,
    'imageHeight',
    parameters[slots.imageHeight],
    1,
    MAXIMUM_EXACT_SKYLINE_COUNT
  );
  const truncation = parameters[slots.truncation];
  validateFiniteNumber(id, 'truncationPixels', truncation, 0, MAXIMUM_EXACT_SKYLINE_COUNT);
  validateRequirement(
    id,
    truncation > 0,
    `truncationPixels must be in (0, ${MAXIMUM_EXACT_SKYLINE_COUNT}]`
  );
  const overlap = parameters[slots.minimumOverlap];
  validateFiniteNumber(id, 'minimumOverlap', overlap, 0, 1);
  validateRequirement(id, overlap > 0, 'minimumOverlap must be in (0, 1]');
}

/** Packs per-frame values for a float32 GPUParameterBuffer and the host polish function.
 * Pass the full-turn azimuthCount for a nonzero firstAzimuthIndex.
 */
export function getGPUSkylineCameraPoseParameterValues(
  grid: GPUSkylineCameraPoseGrid,
  settings: GPUSkylineCameraPoseSettings,
  azimuthCount?: number
): Float32Array {
  const id = SKYLINE_CAMERA_POSE_ID;
  validateSkylineGrid(id, grid);
  validateCapacity(id, 'imageHeight', settings.imageHeight, 1, MAXIMUM_EXACT_SKYLINE_COUNT);
  if (azimuthCount !== undefined) {
    validateCapacity(id, 'azimuthCount', azimuthCount, 2, MAXIMUM_EXACT_SKYLINE_COUNT);
  }
  const firstAzimuthIndex = settings.firstAzimuthIndex ?? 0;
  validateCapacity(id, 'firstAzimuthIndex', firstAzimuthIndex, 0, (azimuthCount ?? 1) - 1);
  const values = new Float32Array([
    settings.yaw?.start,
    settings.yaw?.step,
    settings.pitch?.start,
    settings.pitch?.step,
    settings.roll?.start,
    settings.roll?.step,
    settings.horizontalFieldOfView?.start,
    settings.horizontalFieldOfView?.step,
    settings.imageHeight,
    settings.truncationPixels ?? 4,
    settings.minimumOverlap ?? 0.5,
    firstAzimuthIndex
  ]);
  validateSkylineParameters(id, grid, values);
  return values;
}

export function getSkylineGridPose(
  grid: GPUSkylineCameraPoseGrid,
  parameters: Float32Array,
  index: number
): SkylineCameraPose {
  const yawIndex = index % grid.yawCount;
  const pitchIndex = Math.floor(index / grid.yawCount) % grid.pitchCount;
  const rollIndex = Math.floor(index / (grid.yawCount * grid.pitchCount)) % grid.rollCount;
  const fieldOfViewIndex = Math.floor(index / (grid.yawCount * grid.pitchCount * grid.rollCount));
  const slots = SKYLINE_PARAMETER_SLOTS;
  const value = (start: number, axisIndex: number) =>
    Math.fround(parameters[start] + Math.fround(axisIndex * parameters[start + 1]));
  return {
    yaw: parameters[slots.yawStart] + Math.fround(yawIndex * parameters[slots.yawStep]),
    pitch: value(slots.pitchStart, pitchIndex),
    roll: value(slots.rollStart, rollIndex),
    horizontalFieldOfView: value(slots.fieldOfViewStart, fieldOfViewIndex)
  };
}

export function validateSkylineHorizon(id: string, azimuthCount: number, binCount: number): void {
  validateCapacity(id, 'azimuthCount', azimuthCount, 2, MAXIMUM_EXACT_SKYLINE_COUNT);
  validateCapacity(id, 'horizonAngles length', binCount, 2, azimuthCount);
}
