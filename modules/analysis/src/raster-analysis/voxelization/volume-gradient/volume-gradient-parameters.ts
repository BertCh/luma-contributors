// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateFiniteNumber,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import type {GPURepresentationVolumeGrid} from '../../../analysis-core/representation-contract/representation-descriptor';

export const VOLUME_GRADIENT_ID = 'gpu-volume-gradient';

/** Keeps the padded float32x4 gradient scratch within a 128 MiB storage binding. */
export const GPU_VOLUME_GRADIENT_MAXIMUM_SAMPLES = 2 ** 23;

/** Bounds the local reduction to at most 512 source samples per brick. */
export const GPU_VOLUME_GRADIENT_MAXIMUM_BRICK_AXIS = 8;

/** The three float32 words are the positive x, y and z sample spacings. */
export const GPU_VOLUME_GRADIENT_PARAMETER_LENGTH = 3;

/** The published 3D finite-difference operator requires this many samples on every axis. @internal */
export const VOLUME_GRADIENT_MINIMUM_UPSTREAM_AXIS = 4;

/** Positive normal float32 spacings remain nonzero on devices that flush subnormals. */
const MINIMUM_SPACING = 2 ** -126;
const MAXIMUM_SPACING = (2 - 2 ** -23) * 2 ** 127;

/** Sample counts and positive native spacings of a regular volume grid, by x, y and z axis. */
export type GPUVolumeGradientGrid = Pick<GPURepresentationVolumeGrid, 'dimensions' | 'spacing'>;

/** @internal Number of bricks on each axis, including the clipped high-edge bricks. */
export function getVolumeGradientBrickCounts(
  [width, height, depth]: GPUVolumeGradientGrid['dimensions'],
  [brickWidth, brickHeight, brickDepth]: GPUVolumeGradientGrid['dimensions']
): GPUVolumeGradientGrid['dimensions'] {
  return [
    Math.ceil(width / brickWidth),
    Math.ceil(height / brickHeight),
    Math.ceil(depth / brickDepth)
  ];
}

/** @internal */
export function packVolumeGradientSpacing(
  id: string,
  name: string,
  spacing: GPUVolumeGradientGrid['spacing']
): Float32Array {
  validateRequirement(
    id,
    (Array.isArray(spacing) || ArrayBuffer.isView(spacing)) &&
      spacing.length === GPU_VOLUME_GRADIENT_PARAMETER_LENGTH,
    `${name} must contain exactly three axis spacings`
  );
  const captured = [spacing[0], spacing[1], spacing[2]];
  for (const [axis, value] of captured.entries()) {
    validateFiniteNumber(id, `${name}[${axis}]`, value, MINIMUM_SPACING, MAXIMUM_SPACING);
  }
  return new Float32Array(captured);
}

/** Packs the physical axis spacings for a caller-owned float32 GPUParameterBuffer. */
export function getGPUVolumeGradientParameterValues(
  spacing: GPUVolumeGradientGrid['spacing']
): Float32Array {
  return packVolumeGradientSpacing(VOLUME_GRADIENT_ID, 'spacing', spacing);
}
