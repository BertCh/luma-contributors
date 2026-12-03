// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUSplatCameraParameterValues,
  type GPUSplatPerspectiveCamera
} from '../../splat-analysis/operations/splat-camera';
import {validateRasterGrid} from '../raster-band-utils';

export const IMAGE_HEIGHT_SURFACE_ID = 'gpu-image-height-surface';

/** Words in the packed float32 oblique camera and raster parameter record. */
export const GPU_IMAGE_HEIGHT_SURFACE_PARAMETER_LENGTH = 16;

/** Float32 words for per-frame band scale, offset, and raw nodata. */
export const GPU_IMAGE_HEIGHT_SURFACE_BAND_PARAMETER_LENGTH = 3;

/** Packs the optional live calibration for a prediction, terrain, or depth band. */
export function getGPUImageHeightSurfaceBandParameterValues({
  scale = 1,
  offset = 0,
  noDataValue = NaN
}: {
  scale?: number;
  offset?: number;
  noDataValue?: number;
} = {}): Float32Array {
  const id = IMAGE_HEIGHT_SURFACE_ID;
  validateFiniteNumber(id, 'calibration.scale', scale);
  validateFiniteNumber(id, 'calibration.offset', offset);
  if (!Number.isNaN(noDataValue)) validateFiniteNumber(id, 'calibration.noDataValue', noDataValue);
  return Float32Array.of(scale, offset, noDataValue);
}

/** Caps the single-invocation fit and its private 32-pair array. */
export const GPU_IMAGE_HEIGHT_SURFACE_MAXIMUM_ANCHOR_COUNT = 32;

/** Keeps every image pixel center (index plus 0.5) distinguishable in float32. */
const MAXIMUM_PIXEL_AXIS = 2 ** 23;
/** Keeps the accepted camera depths and their reciprocals normal in float32. */
const MINIMUM_CAMERA_DEPTH = 2 ** -126;
const MAXIMUM_CAMERA_DEPTH = 2 ** 126;

/** Validates the grid and returns the pixel-from-world linear transform in float64. @internal */
export function resolveHeightSurfaceGrid(id: string, grid: GPURasterMetadata) {
  const cellCount = validateRasterGrid(id, grid);
  validateCapacity(id, 'grid.width', grid.width, 1, MAXIMUM_PIXEL_AXIS, 'MAXIMUM_PIXEL_AXIS');
  validateCapacity(id, 'grid.height', grid.height, 1, MAXIMUM_PIXEL_AXIS, 'MAXIMUM_PIXEL_AXIS');
  validateRequirement(
    id,
    grid.pixelInterpretation === 'area' || grid.pixelInterpretation === 'point',
    "grid.pixelInterpretation must be 'area' or 'point'"
  );
  const [columnX, rowX, , columnY, rowY] = grid.affine;
  const determinant = columnX * rowY - rowX * columnY;
  validateRequirement(
    id,
    Number.isFinite(determinant) && determinant !== 0,
    'grid.affine must have a finite nonzero determinant'
  );
  const inverse = [
    rowY / determinant,
    -rowX / determinant,
    -columnY / determinant,
    columnX / determinant
  ];
  const packed = inverse.map(Math.fround);
  validateRequirement(
    id,
    packed.every(Number.isFinite) && packed[0] * packed[3] !== packed[1] * packed[2],
    'grid.affine inverse must be finite and nonsingular in float32'
  );
  return {cellCount, inverse};
}

/** Validates the dimension of one perspective image axis. @internal */
export function validateHeightSurfaceImageAxis(id: string, name: string, size: number): void {
  validateCapacity(id, name, size, 1, MAXIMUM_PIXEL_AXIS, 'MAXIMUM_PIXEL_AXIS');
}

/**
 * Packs the oblique pinhole camera and the inverse DEM affine for a caller-owned GPUParameterBuffer.
 * The scene-to-camera convention is x right, y down, z forward. The scene is planar and
 * right-handed with z up. All three scene axes and the DEM elevations use metres, with the
 * camera and DEM using the same vertical datum.
 *
 * The first four 3-word vectors are the eye, forward, right divided by fx, and down divided by
 * fy, in (cell-edge column, cell-edge row, elevation) coordinates. The last four words are
 * cx, cy, near, far. Localizing the eye and transforming the ray basis in float64 before
 * packing avoids subtracting two rounded projected coordinates in the shader.
 */
export function getGPUImageHeightSurfaceParameterValues(
  camera: GPUSplatPerspectiveCamera,
  grid: GPURasterMetadata
): Float32Array {
  const id = IMAGE_HEIGHT_SURFACE_ID;
  validateRequirement(id, camera?.kind === 'perspective', "camera.kind must be 'perspective'");
  const packedCamera = getGPUSplatCameraParameterValues(camera, id);
  validateFiniteNumber(id, 'camera.near', camera.near, MINIMUM_CAMERA_DEPTH, MAXIMUM_CAMERA_DEPTH);
  validateFiniteNumber(id, 'camera.far', camera.far, MINIMUM_CAMERA_DEPTH, MAXIMUM_CAMERA_DEPTH);
  const {inverse} = resolveHeightSurfaceGrid(id, grid);
  const rawMatrix = camera.viewMatrix;
  // Use the shared corrected basis when orthonormalization changes it. For an unchanged basis,
  // keep the original precision so localizing a large projected origin does not amplify rounding.
  const rotationWasCorrected = [0, 1, 2, 4, 5, 6, 8, 9, 10].some(
    word => packedCamera[word] !== Math.fround(rawMatrix[word])
  );
  const matrix = rotationWasCorrected ? packedCamera : rawMatrix;
  const translationX = rawMatrix[12];
  const translationY = rawMatrix[13];
  const translationZ = rawMatrix[14];
  // Apply the same transposed basis used to unproject rays, then subtract the DEM origin
  // before rounding. This avoids a second multiplication by the packed rotation.
  const eyeX =
    -(matrix[0] * translationX + matrix[1] * translationY + matrix[2] * translationZ) -
    grid.affine[2];
  const eyeY =
    -(matrix[4] * translationX + matrix[5] * translationY + matrix[6] * translationZ) -
    grid.affine[5];
  const eyeZ = -(matrix[8] * translationX + matrix[9] * translationY + matrix[10] * translationZ);
  const centerShift = grid.pixelInterpretation === 'point' ? 0.5 : 0;

  const [focalColumn, focalRow] = camera.focalLength;
  const [principalColumn, principalRow] = camera.principalPoint;
  const values = Float32Array.of(
    inverse[0] * eyeX + inverse[1] * eyeY + centerShift,
    inverse[2] * eyeX + inverse[3] * eyeY + centerShift,
    eyeZ,
    inverse[0] * matrix[2] + inverse[1] * matrix[6],
    inverse[2] * matrix[2] + inverse[3] * matrix[6],
    matrix[10],
    (inverse[0] * matrix[0] + inverse[1] * matrix[4]) / focalColumn,
    (inverse[2] * matrix[0] + inverse[3] * matrix[4]) / focalColumn,
    matrix[8] / focalColumn,
    (inverse[0] * matrix[1] + inverse[1] * matrix[5]) / focalRow,
    (inverse[2] * matrix[1] + inverse[3] * matrix[5]) / focalRow,
    matrix[9] / focalRow,
    principalColumn,
    principalRow,
    camera.near,
    camera.far
  );
  validateRequirement(
    id,
    values.every(Number.isFinite),
    'camera and grid.affine must produce finite float32 parameters'
  );
  return values;
}
