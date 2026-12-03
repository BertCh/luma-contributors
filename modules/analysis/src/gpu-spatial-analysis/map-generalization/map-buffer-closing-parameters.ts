// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateFiniteNumber} from '../../analysis-core/kernels/gpu-contributor-utils';

export const GPU_MAP_BUFFER_CLOSING_PARAMETER_LENGTH = 1;

// Keep the round offsets within the bounded planar generalization scale and above f32 underflow.
export const MINIMUM_MAP_BUFFER_CLOSING_RADIUS = 2 ** -20;
export const MAXIMUM_MAP_BUFFER_CLOSING_RADIUS = 2 ** 24;

export type GPUMapBufferClosingParameters = {
  /** Positive dilation and erosion radius in native planar position units. */
  radius: number;
};

/** Packs the one-row radius consumed on each submission. */
export function getGPUMapBufferClosingParameterValues({
  radius
}: GPUMapBufferClosingParameters): Float32Array {
  validateFiniteNumber(
    'map-buffer-closing',
    'radius',
    radius,
    MINIMUM_MAP_BUFFER_CLOSING_RADIUS,
    MAXIMUM_MAP_BUFFER_CLOSING_RADIUS
  );
  return Float32Array.of(radius);
}
