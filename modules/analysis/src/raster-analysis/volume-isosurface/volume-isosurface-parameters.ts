// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateFiniteNumber,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const VOLUME_ISOSURFACE_ID = 'gpu-volume-isosurface';

/** Bounds the vertex-slot scratch (three edge slots per sample plus one slot per cell) below
 * 128 MiB per scan binding and keeps the maximum of 12 triangles per cell below uint32 overflow. */
export const GPU_VOLUME_ISOSURFACE_MAXIMUM_SAMPLES = 2 ** 23;

/** Length of the packed origin xyz, spacing xyz and isovalue parameter view. */
export const GPU_VOLUME_ISOSURFACE_PARAMETER_LENGTH = 7;

/** Normal positive float32 spacing is needed for interpolation and gradient scaling. */
const MINIMUM_SPACING = 2 ** -126;
const MAXIMUM_FLOAT32 = (2 - 2 ** -23) * 2 ** 127;

/** A regular Cartesian sample grid in x-fastest order. Origin is the position of sample (0,0,0). */
export type GPUVolumeIsosurfaceGrid = {
  nx: number;
  ny: number;
  nz: number;
  origin: readonly [number, number, number];
  spacing: readonly [number, number, number];
};

/** @internal */
export function validateVolumeIsosurfaceDimensions(
  id: string,
  {nx, ny, nz}: Pick<GPUVolumeIsosurfaceGrid, 'nx' | 'ny' | 'nz'>
): number {
  for (const [axis, dimension] of Object.entries({nx, ny, nz})) {
    validateCapacity(
      id,
      `grid.${axis}`,
      dimension,
      2,
      GPU_VOLUME_ISOSURFACE_MAXIMUM_SAMPLES,
      'GPU_VOLUME_ISOSURFACE_MAXIMUM_SAMPLES'
    );
  }
  const sampleCount = nx * ny * nz;
  validateMaximumCount(
    id,
    'grid.nx * grid.ny * grid.nz',
    sampleCount,
    GPU_VOLUME_ISOSURFACE_MAXIMUM_SAMPLES,
    'GPU_VOLUME_ISOSURFACE_MAXIMUM_SAMPLES'
  );
  return sampleCount;
}

function snapshotAffineTuple(
  id: string,
  name: string,
  tuple: GPUVolumeIsosurfaceGrid['origin']
): GPUVolumeIsosurfaceGrid['origin'] {
  validateRequirement(
    id,
    (Array.isArray(tuple) || ArrayBuffer.isView(tuple)) && tuple.length === 3,
    `${name} must have three coordinates`
  );
  return [tuple[0], tuple[1], tuple[2]];
}

/** @internal */
export function packVolumeIsosurfaceParameters(
  id: string,
  grid: GPUVolumeIsosurfaceGrid,
  isovalue: number
): Float32Array {
  const {nx, ny, nz} = grid;
  const origin = snapshotAffineTuple(id, 'grid.origin', grid.origin);
  const spacing = snapshotAffineTuple(id, 'grid.spacing', grid.spacing);
  validateFiniteNumber(id, 'isovalue', isovalue);
  for (const [axis, dimension] of [nx, ny, nz].entries()) {
    validateFiniteNumber(id, `grid.origin[${axis}]`, origin[axis]);
    validateFiniteNumber(id, `grid.spacing[${axis}]`, spacing[axis], MINIMUM_SPACING);
    const displacement = (dimension - 1) * Math.fround(spacing[axis]);
    const positiveOrigin = Math.max(Math.fround(origin[axis]), 0);
    // The product of the 24-bit significand and the grid index is exact in binary64.
    // Subtract the larger term first so a small excess above the limit cannot round away.
    const larger = Math.max(displacement, positiveOrigin);
    const smaller = Math.min(displacement, positiveOrigin);
    validateRequirement(
      id,
      smaller <= MAXIMUM_FLOAT32 - larger,
      `grid.origin[${axis}] and grid.spacing[${axis}] must give finite float32 sample coordinates`
    );
  }
  return new Float32Array([...origin, ...spacing, isovalue]);
}

/** Packs the affine and isovalue for a float32 GPUParameterBuffer. Dimensions remain fixed. */
export function getGPUVolumeIsosurfaceParameterValues(
  grid: GPUVolumeIsosurfaceGrid,
  isovalue = 0
): Float32Array {
  validateRequirement(VOLUME_ISOSURFACE_ID, grid != null, 'grid must be given');
  validateVolumeIsosurfaceDimensions(VOLUME_ISOSURFACE_ID, grid);
  return packVolumeIsosurfaceParameters(VOLUME_ISOSURFACE_ID, grid, isovalue);
}

/** @internal */
export const VOLUME_ISOSURFACE_PARAMETERS_WGSL = /* wgsl */ `
fn getVolumeOrigin() -> vec3f {
  return vec3f(settings[settingsOffset], settings[settingsOffset + 1u], settings[settingsOffset + 2u]);
}
fn getVolumeSpacing() -> vec3f {
  return vec3f(
    settings[settingsOffset + 3u], settings[settingsOffset + 4u], settings[settingsOffset + 5u]
  );
}
fn getVolumeIsovalue() -> f32 {
  return settings[settingsOffset + 6u];
}
fn isVolumeAffineAxisValid(origin: f32, spacing: f32, steps: u32) -> bool {
  let spacingBits = bitcast<u32>(spacing);
  let originBits = bitcast<u32>(origin);
  if (spacingBits < 0x00800000u || spacingBits >= 0x7f800000u ||
      (originBits & 0x7fffffffu) >= 0x7f800000u) { return false; }
  let positiveOrigin = (originBits & VOLUME_SIGN_BIT) == 0u;
  let spacingExponent = spacingBits >> 23u;
  let stepBits = 32u - countLeadingZeros(steps);
  // Away from the upper end of binary32, both nonnegative contributions are below 2^126.
  if (spacingExponent + stepBits <= 252u && (!positiveOrigin || originBits < 0x7e800000u)) {
    return true;
  }
  // Compare the unrounded displacement and endpoint to the finite limit before doing any
  // affine arithmetic. A negative origin cannot overflow when a finite displacement is added.
  var remaining: array<u32, 19>;
  addVolumeProduct(&remaining, VOLUME_MAXIMUM_FINITE, 1.0, 1u, false);
  addVolumeProduct(&remaining, spacing, 1.0, steps, true);
  if (positiveOrigin) { addVolumeProduct(&remaining, origin, 1.0, 1u, true); }
  return !isVolumeIntegerNegative(&remaining);
}
fn hasValidVolumeSettings() -> bool {
  let spacing = getVolumeSpacing();
  let origin = getVolumeOrigin();
  return isFiniteValue(getVolumeIsovalue()) &&
    isVolumeAffineAxisValid(origin.x, spacing.x, VOLUME_COLUMNS - 1u) &&
    isVolumeAffineAxisValid(origin.y, spacing.y, VOLUME_ROWS - 1u) &&
    isVolumeAffineAxisValid(origin.z, spacing.z, VOLUME_LAYERS - 1u);
}
`;
