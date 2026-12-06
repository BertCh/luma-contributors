// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_BACKGROUND_LABEL,
  type GPUCameraPoint
} from '../../analysis-core/contracts/camera-geometry';
import {
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const OBJECT_RELATIONS_ID = 'gpu-object-relations';

/** Bounds the dense table to 16,384 pairs and each stable sort domain to 128 rows. */
export const GPU_OBJECT_RELATIONS_MAXIMUM_OBJECT_COUNT = 128;

/** Keeps box differences, dot products and squared footprint distances in normal float32 range. */
export const OBJECT_RELATIONS_MAXIMUM_COORDINATE = 2 ** 24;

/** Includes destinations of rigid transforms with source components and translation bounded by 2^30. */
export const OBJECT_RELATIONS_MAXIMUM_LOCATION = 2 ** 32;

/** Allows a symmetric fused enclosure of source boxes at opposite rigid-frame limits. */
export const OBJECT_RELATIONS_MAXIMUM_EXTENT = 2 ** 36;

/** Matches the minimum full extent accepted by SP-OBJ3D-01. */
export const OBJECT_RELATIONS_MINIMUM_EXTENT = 2 ** -30;

/** Keeps normalization away from a vanishing up, camera or projected seed vector. */
export const OBJECT_RELATIONS_MINIMUM_FRAME_LENGTH = 2 ** -20;

/** Above this spread, float32 face subtraction can erase an entire support or overlap interval. */
export const OBJECT_RELATIONS_MAXIMUM_GRAVITY_EXTENT_RATIO = 2 ** 20;

export const OBJECT_RELATIONS_FRAME_TOLERANCE = 0.0001;

/** Keeps the common comparison plane close to both fitted gravity planes. */
const MAXIMUM_UP_ANGLE_DEGREES = 15;
export const OBJECT_RELATIONS_MAXIMUM_UP_SINE_SQUARED = Math.fround(
  Math.sin((MAXIMUM_UP_ANGLE_DEGREES * Math.PI) / 180) ** 2
);

export const GPU_OBJECT_RELATION_FLAGS = {
  valid: 1 << 0,
  above: 1 << 1,
  below: 1 << 2,
  on: 1 << 3,
  inside: 1 << 4,
  left: 1 << 5,
  right: 1 << 6,
  inFront: 1 << 7,
  behind: 1 << 8,
  nearestOfClass: 1 << 9,
  visible: 1 << 10,
  /** Gravity flags compare boxes leveled onto the mean up axis. Distance uses the original boxes. */
  approximation: 1 << 11
} as const;

export const GPU_OBJECT_RELATIONS_MISSING_ROW = GPU_BACKGROUND_LABEL;

/** Runtime settings. All vectors and distances use the box record's Cartesian frame and units. */
export type GPUObjectRelationsSettings = {
  /** Visibility ray origin. Defaults to the origin. */
  viewpoint?: GPUCameraPoint;
  /** Camera right vector, normalized by the packer. Defaults to +X. */
  cameraRight?: GPUCameraPoint;
  /** Camera forward vector, normalized by the packer. Defaults to +Z, away from the camera. */
  cameraForward?: GPUCameraPoint;
  /** Above and below require a strictly larger positive surface gap. Defaults to zero. */
  verticalGapThreshold?: number;
  /** Maximum absolute bottom-to-top gap for `on`. Defaults to 0.02. */
  contactTolerance?: number;
  /** Minimum fraction of the subject footprint supported by the reference. Defaults to 0.5. */
  minimumSupportFraction?: number;
  /** Minimum fraction of the subject volume inside the reference. Defaults to 0.99. */
  minimumContainmentFraction?: number;
  /** Camera-axis center displacement must exceed this absolute tolerance. Defaults to zero. */
  directionTolerance?: number;
  /** A blocker must enter the ray more than this far before the subject. Defaults to zero. */
  visibilityTolerance?: number;
  /** Inclusive angle between directed up vectors in degrees, in [0, 15]. Defaults to one. */
  maximumUpAngleDegrees?: number;
};

/** 16 float32 words, in the order declared by the layout below. */
export const GPU_OBJECT_RELATIONS_PARAMETER_LENGTH = 16;

export const OBJECT_RELATIONS_PARAMETER_LAYOUT = {
  viewpoint: 0,
  cameraRight: 3,
  cameraForward: 6,
  verticalGapThreshold: 9,
  contactTolerance: 10,
  minimumSupportFraction: 11,
  minimumContainmentFraction: 12,
  directionTolerance: 13,
  visibilityTolerance: 14,
  maximumUpSineSquared: 15
} as const;

/** Packs validated settings for a caller-owned float32 GPUParameterBuffer. */
export function getGPUObjectRelationsParameterValues(
  settings: GPUObjectRelationsSettings = {}
): Float32Array {
  return packObjectRelationsParameters(OBJECT_RELATIONS_ID, settings);
}

export function packObjectRelationsParameters(
  id: string,
  {
    viewpoint = [0, 0, 0],
    cameraRight = [1, 0, 0],
    cameraForward = [0, 0, 1],
    verticalGapThreshold = 0,
    contactTolerance = 0.02,
    minimumSupportFraction = 0.5,
    minimumContainmentFraction = 0.99,
    directionTolerance = 0,
    visibilityTolerance = 0,
    maximumUpAngleDegrees = 1
  }: GPUObjectRelationsSettings
): Float32Array {
  const values = new Float32Array(GPU_OBJECT_RELATIONS_PARAMETER_LENGTH);
  validateFiniteNumber(
    id,
    'maximumUpAngleDegrees',
    maximumUpAngleDegrees,
    0,
    MAXIMUM_UP_ANGLE_DEGREES
  );
  values[OBJECT_RELATIONS_PARAMETER_LAYOUT.maximumUpSineSquared] =
    Math.sin((Math.fround(maximumUpAngleDegrees) * Math.PI) / 180) ** 2;
  for (const [name, vector] of Object.entries({viewpoint, cameraRight, cameraForward})) {
    validateRequirement(id, vector?.length === 3, `${name} must contain three components`);
    for (let component = 0; component < 3; component++) {
      const maximum =
        name === 'viewpoint'
          ? OBJECT_RELATIONS_MAXIMUM_LOCATION
          : OBJECT_RELATIONS_MAXIMUM_COORDINATE;
      validateFiniteNumber(id, `${name}[${component}]`, vector[component], -maximum, maximum);
    }
  }
  values.set(viewpoint, OBJECT_RELATIONS_PARAMETER_LAYOUT.viewpoint);
  for (const name of ['cameraRight', 'cameraForward'] as const) {
    const direction = name === 'cameraRight' ? cameraRight : cameraForward;
    const magnitude = Math.hypot(...direction);
    validateFiniteNumber(id, `${name} length`, magnitude, OBJECT_RELATIONS_MINIMUM_FRAME_LENGTH);
    values.set(
      direction.map(component => component / magnitude),
      OBJECT_RELATIONS_PARAMETER_LAYOUT[name]
    );
  }
  const rightOffset = OBJECT_RELATIONS_PARAMETER_LAYOUT.cameraRight;
  const forwardOffset = OBJECT_RELATIONS_PARAMETER_LAYOUT.cameraForward;
  const cosine =
    values[rightOffset] * values[forwardOffset] +
    values[rightOffset + 1] * values[forwardOffset + 1] +
    values[rightOffset + 2] * values[forwardOffset + 2];
  validateRequirement(
    id,
    Math.abs(cosine) <= OBJECT_RELATIONS_FRAME_TOLERANCE / 2,
    `cameraRight and cameraForward must have absolute normalized dot product at most ${OBJECT_RELATIONS_FRAME_TOLERANCE / 2}`
  );
  const thresholds = {
    verticalGapThreshold,
    contactTolerance,
    minimumSupportFraction,
    minimumContainmentFraction,
    directionTolerance,
    visibilityTolerance
  };
  for (const name of Object.keys(thresholds) as (keyof typeof thresholds)[]) {
    const maximum =
      name === 'minimumSupportFraction' || name === 'minimumContainmentFraction'
        ? 1
        : OBJECT_RELATIONS_MAXIMUM_COORDINATE;
    validateFiniteNumber(id, name, thresholds[name], 0, maximum);
    values[OBJECT_RELATIONS_PARAMETER_LAYOUT[name]] = thresholds[name];
  }
  return values;
}
