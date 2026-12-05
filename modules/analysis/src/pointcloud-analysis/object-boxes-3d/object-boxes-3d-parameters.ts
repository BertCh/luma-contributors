// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCameraPoint} from '../../analysis-core/contracts/camera-geometry';
import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const OBJECT_BOXES_3D_ID = 'gpu-object-boxes-3d';

// 1080p fits. This also keeps striped signed normal sums within int32 after folding.
export const GPU_OBJECT_BOXES_3D_MAXIMUM_PIXELS = 2 ** 21;
// One set of bounded hull candidates is scored per slot, including empty slots.
export const GPU_OBJECT_BOXES_3D_MAXIMUM_OBJECTS = 256;
// Separately bounded lower and upper chains permit fixed-size merge and scoring work.
export const GPU_OBJECT_BOXES_3D_MAXIMUM_CHAIN_VERTICES = 128;
export const GPU_OBJECT_BOXES_3D_PARAMETER_LENGTH = 8;

// Bounds keep binary32 projection, hull cross products and rectangle areas far from overflow.
export const OBJECT_BOXES_3D_MAXIMUM_COMPONENT = 2 ** 20;
export const OBJECT_BOXES_3D_MINIMUM_NORMAL_COMPONENT = 2 ** -30;
export const OBJECT_BOXES_3D_MINIMUM_EXTENT = 2 ** -30;

export type GPUObjectBoxes3DSettings = {
  /** Camera-frame up; also orients the sign of a supplied plane or the normal hemisphere. */
  up?: GPUCameraPoint;
  /** Inclusive lower quantile in [0, 1]. Defaults to 0.02. */
  lowerPercentile?: number;
  /** Inclusive upper quantile in [0, 1]. Defaults to 0.98. */
  upperPercentile?: number;
  /** Partial when the invalid labeled fraction exceeds this value. Defaults to 0.25. */
  invalidFractionThreshold?: number;
  /** Minimum retained support, at least 3. Defaults to 4. */
  minimumPointCount?: number;
  /** A full extent smaller than this positive metric length is degenerate. Defaults to 1e-5. */
  minimumExtent?: number;
};

/** Packs eight float32 parameter words for a replayable GPUParameterBuffer. */
export function getGPUObjectBoxes3DParameterValues(
  settings: GPUObjectBoxes3DSettings = {},
  id = OBJECT_BOXES_3D_ID
): Float32Array {
  const suppliedUp = settings.up;
  validateRequirement(
    id,
    suppliedUp === undefined || (suppliedUp !== null && suppliedUp.length === 3),
    'up must contain exactly three camera-frame components'
  );
  const up = suppliedUp === undefined ? [0, -1, 0] : Array.from(suppliedUp);
  for (const [component, value] of up.entries()) {
    validateFiniteNumber(
      id,
      `up[${component}]`,
      value,
      -OBJECT_BOXES_3D_MAXIMUM_COMPONENT,
      OBJECT_BOXES_3D_MAXIMUM_COMPONENT
    );
  }
  validateRequirement(
    id,
    Math.max(...up.map(value => Math.abs(Math.fround(value)))) >=
      OBJECT_BOXES_3D_MINIMUM_NORMAL_COMPONENT,
    `up must have a component with magnitude at least ${OBJECT_BOXES_3D_MINIMUM_NORMAL_COMPONENT}`
  );
  const lowerPercentile = settings.lowerPercentile ?? 0.02;
  const upperPercentile = settings.upperPercentile ?? 0.98;
  const invalidFractionThreshold = settings.invalidFractionThreshold ?? 0.25;
  const minimumPointCount = settings.minimumPointCount ?? 4;
  const minimumExtent = settings.minimumExtent ?? 1e-5;
  validateFiniteNumber(id, 'lowerPercentile', lowerPercentile, 0, 1);
  validateFiniteNumber(id, 'upperPercentile', upperPercentile, 0, 1);
  validateRequirement(
    id,
    Math.fround(lowerPercentile) < Math.fround(upperPercentile),
    'upperPercentile must exceed lowerPercentile after float32 rounding'
  );
  validateFiniteNumber(id, 'invalidFractionThreshold', invalidFractionThreshold, 0, 1);
  validateCapacity(
    id,
    'minimumPointCount',
    minimumPointCount,
    3,
    GPU_OBJECT_BOXES_3D_MAXIMUM_PIXELS
  );
  validateFiniteNumber(
    id,
    'minimumExtent',
    minimumExtent,
    OBJECT_BOXES_3D_MINIMUM_EXTENT,
    OBJECT_BOXES_3D_MAXIMUM_COMPONENT
  );
  return new Float32Array([
    ...up,
    lowerPercentile,
    upperPercentile,
    invalidFractionThreshold,
    minimumPointCount,
    minimumExtent
  ]);
}
