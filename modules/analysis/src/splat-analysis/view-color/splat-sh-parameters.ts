// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Highest band present in each Gaussian's packed SH coefficients. */
export type GPUSplatSHDegree = 0 | 1 | 2 | 3;

/** Float32 words in a per-frame view colour parameter block. */
export const GPU_SPLAT_VIEW_COLOR_PARAMETER_LENGTH = 3;

/** Camera position in the same local Cartesian frame and units as the Gaussian centres. */
export type GPUSplatViewColorSettings = {
  cameraPosition: readonly [number, number, number];
};

/** Packs a camera position as [x, y, z] for a float32 GPUParameterBuffer. */
export function getGPUSplatViewColorParameterValues(
  settings: GPUSplatViewColorSettings
): Float32Array {
  return packSplatSHParameters(
    'gpu-splat-view-color',
    'cameraPosition',
    settings.cameraPosition,
    GPU_SPLAT_VIEW_COLOR_PARAMETER_LENGTH
  );
}

/** Float32 words in a per-frame SH rotation parameter block. */
export const GPU_SPLAT_SH_ROTATION_PARAMETER_LENGTH = 9;

/** Right-handed rotation mapping directions from the source frame to the destination frame. */
export type GPUSplatSHRotationSettings = {
  /** Nine column-major matrix elements, with no padding. */
  rotation: ArrayLike<number>;
};

/** Packs a column-major 3×3 matrix. The GPU checks that the encoded matrix is a proper rotation. */
export function getGPUSplatSHRotationParameterValues(
  settings: GPUSplatSHRotationSettings
): Float32Array {
  return packSplatSHParameters(
    'gpu-splat-sh-rotation',
    'rotation',
    settings.rotation,
    GPU_SPLAT_SH_ROTATION_PARAMETER_LENGTH
  );
}

function packSplatSHParameters(
  id: string,
  name: string,
  values: ArrayLike<number>,
  length: number
): Float32Array {
  validateRequirement(id, values?.length === length, `${name} must have ${length} components`);
  const packed = new Float32Array(length);
  for (let component = 0; component < length; component++) {
    const value = values[component];
    validateFiniteNumber(id, `${name}[${component}]`, value);
    packed[component] = value;
  }
  return packed;
}
