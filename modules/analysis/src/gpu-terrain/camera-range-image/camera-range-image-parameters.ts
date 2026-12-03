// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  validateCapacity,
  validateFiniteNumber,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateParameterTarget, validateRasterGrid} from '../../raster-analysis/raster-band-utils';
import {getGPUTerrainCurvatureCoefficient} from '../terrain-analysis/gpu-terrain-viewshed';

/** The default and maximum ground distance of the local curvature model, in meters. */
export const GPU_TERRAIN_CAMERA_RANGE_IMAGE_MAXIMUM_DISTANCE = 150_000;
/** Default per-ray quadtree traversal budget, counting visits and returns to a parent separately. */
export const GPU_TERRAIN_CAMERA_RANGE_IMAGE_DEFAULT_MAXIMUM_ITERATIONS = 16_384;

// Pixel-center offsets of half an integer must be representable in the camera calculation.
const CAMERA_RANGE_IMAGE_MAXIMUM_IMAGE_DIMENSION = 2 ** 23;
// Grid indices and block boundaries are converted to float32 in the ray/box test.
const CAMERA_RANGE_IMAGE_MAXIMUM_GRID_DIMENSION = 2 ** 24;
// Smallest positive normal float32, retained on devices that flush subnormals to zero.
const MINIMUM_POSITIVE_PARAMETER = 2 ** -126;
const ROTATION_TOLERANCE = 1e-5;

/** @internal */
export const CAMERA_RANGE_IMAGE_OPERATION = 'GPUTerrainCameraRangeImage';
/** @internal */
export const CAMERA_RANGE_IMAGE_MAXIMUM_ITERATIONS = 0xffffffff;

/** @internal */
export const CAMERA_RANGE_IMAGE_PARAMETER_SLOT = {
  eyeColumnInteger: 0,
  eyeRowInteger: 1,
  eyeUp: 2,
  eyeUpRemainder: 3,
  zero: 4,
  inverseAffine: 5,
  focalX: 9,
  focalY: 10,
  skew: 11,
  principalX: 12,
  principalY: 13,
  rotation: 14,
  maximumDistance: 23,
  curvatureCoefficient: 24,
  curved: 25,
  eyeColumnFraction: 26,
  eyeRowFraction: 27
} as const;

/** Number of float32 words consumed from the packed camera parameters. */
export const GPU_TERRAIN_CAMERA_RANGE_IMAGE_PARAMETER_LENGTH = 28;

type Matrix3 = readonly [number, number, number, number, number, number, number, number, number];
type Position3 = readonly [number, number, number];

/** Per-frame camera and curvature settings for the parameter packer. */
export type GPUTerrainCameraRangeImageSettings = {
  /** Row-major pinhole K: [focalX, skew, principalX, 0, focalY, principalY, 0, 0, 1]. */
  intrinsics: Matrix3;
  /** Row-major, proper rotation mapping camera right/down/forward to east/north/up. */
  cameraToEnu: Matrix3;
  /** Eye east/north in the grid's local metric frame, and absolute elevation in the DEM datum. */
  eye: Position3;
  /** Inclusive ground-distance limit in (0, 150000] meters. Vertical rays have zero ground distance. */
  maximumDistance?: number;
  /** Apply spherical curvature and refraction. Defaults to true. */
  earthCurvature?: boolean;
  /** Refraction coefficient in [0, 1]. Defaults to 0.13. */
  refractionCoefficient?: number;
};

/** @internal */
export function validateCameraRangeImageGrid(id: string, grid: GPURasterMetadata) {
  validateCapacity(id, 'grid.width', grid.width, 2, CAMERA_RANGE_IMAGE_MAXIMUM_GRID_DIMENSION);
  validateCapacity(id, 'grid.height', grid.height, 2, CAMERA_RANGE_IMAGE_MAXIMUM_GRID_DIMENSION);
  validateRasterGrid(id, grid);
  validateRequirement(
    id,
    grid.pixelInterpretation === 'area' || grid.pixelInterpretation === 'point',
    'grid.pixelInterpretation must be area or point'
  );
  const [eastColumn, eastRow, , northColumn, northRow] = grid.affine;
  const determinant = eastColumn * northRow - eastRow * northColumn;
  const inverse = [
    northRow / determinant,
    -eastRow / determinant,
    -northColumn / determinant,
    eastColumn / determinant
  ] as const;
  const [columnEast, columnNorth, rowEast, rowNorth] = inverse.map(Math.fround);
  const packedDeterminant = columnEast * rowNorth - columnNorth * rowEast;
  validateRequirement(
    id,
    Number.isFinite(determinant) &&
      determinant !== 0 &&
      inverse.every(value => Number.isFinite(Math.fround(value))) &&
      packedDeterminant !== 0,
    'grid.affine must have a finite, non-singular inverse in float32'
  );
  return inverse;
}

/** @internal */
export function getCameraRangeImageShape(
  id: string,
  imageWidth: number,
  imageHeight: number,
  stride: number
) {
  validateCapacity(id, 'imageWidth', imageWidth, 1, CAMERA_RANGE_IMAGE_MAXIMUM_IMAGE_DIMENSION);
  validateCapacity(id, 'imageHeight', imageHeight, 1, CAMERA_RANGE_IMAGE_MAXIMUM_IMAGE_DIMENSION);
  validateCapacity(id, 'stride', stride, 1, Math.min(imageWidth, imageHeight));
  const width = Math.floor(imageWidth / stride);
  const height = Math.floor(imageHeight / stride);
  const pixelCount = width * height;
  validateMaximumCount(id, 'strided image pixel count', pixelCount, 0xffffffff);
  return {width, height, pixelCount};
}

/**
 * Packs validated settings for a contributor constructed with the same grid. Image centers are
 * at (column + 0.5, row + 0.5) in the full-resolution image. The affine is inverted and the eye
 * is located relative to the raster origin in float64 before packing.
 */
export function getGPUTerrainCameraRangeImageParameterValues(
  settings: GPUTerrainCameraRangeImageSettings,
  grid: GPURasterMetadata,
  target = new Float32Array(GPU_TERRAIN_CAMERA_RANGE_IMAGE_PARAMETER_LENGTH)
): Float32Array {
  const id = CAMERA_RANGE_IMAGE_OPERATION;
  const inverse = validateCameraRangeImageGrid(id, grid);
  validateParameterTarget(id, target, GPU_TERRAIN_CAMERA_RANGE_IMAGE_PARAMETER_LENGTH);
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
  const [focalX, skew, principalX, , focalY, principalY] = intrinsics;
  validateFiniteNumber(id, 'intrinsics.focalX', focalX, MINIMUM_POSITIVE_PARAMETER);
  validateFiniteNumber(id, 'intrinsics.focalY', focalY, MINIMUM_POSITIVE_PARAMETER);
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
  ] = cameraToEnu;
  const rightLength = Math.hypot(rightEast, rightNorth, rightUp);
  const downLength = Math.hypot(downEast, downNorth, downUp);
  const crossEast = rightNorth * downUp - rightUp * downNorth;
  const crossNorth = rightUp * downEast - rightEast * downUp;
  const crossUp = rightEast * downNorth - rightNorth * downEast;
  validateRequirement(
    id,
    Math.abs(rightLength - 1) <= ROTATION_TOLERANCE &&
      Math.abs(downLength - 1) <= ROTATION_TOLERANCE &&
      Math.abs(rightEast * downEast + rightNorth * downNorth + rightUp * downUp) <=
        ROTATION_TOLERANCE &&
      Math.hypot(crossEast - forwardEast, crossNorth - forwardNorth, crossUp - forwardUp) <=
        ROTATION_TOLERANCE,
    'cameraToEnu must be a right-handed orthonormal rotation within 0.00001'
  );
  validateRequirement(
    id,
    eye?.length === 3 && Array.from(eye).every(value => Number.isFinite(Math.fround(value))),
    'eye must contain three finite float32 east, north and elevation values'
  );
  const maximumDistance =
    settings.maximumDistance ?? GPU_TERRAIN_CAMERA_RANGE_IMAGE_MAXIMUM_DISTANCE;
  validateFiniteNumber(
    id,
    'maximumDistance',
    maximumDistance,
    MINIMUM_POSITIVE_PARAMETER,
    GPU_TERRAIN_CAMERA_RANGE_IMAGE_MAXIMUM_DISTANCE
  );
  const earthCurvature = settings.earthCurvature ?? true;
  validateRequirement(id, typeof earthCurvature === 'boolean', 'earthCurvature must be boolean');
  const refractionCoefficient = settings.refractionCoefficient ?? 0.13;
  validateFiniteNumber(id, 'refractionCoefficient', refractionCoefficient, 0, 1);

  const [, , originEast, , , originNorth] = grid.affine;
  const eastOffset = eye[0] - originEast;
  const northOffset = eye[1] - originNorth;
  const centerOffset = grid.pixelInterpretation === 'area' ? 0.5 : 0;
  const eyeColumn = inverse[0] * eastOffset + inverse[1] * northOffset - centerOffset;
  const eyeRow = inverse[2] * eastOffset + inverse[3] * northOffset - centerOffset;
  validateFiniteNumber(id, 'eye grid column', eyeColumn);
  validateFiniteNumber(id, 'eye grid row', eyeRow);

  const packed = CAMERA_RANGE_IMAGE_PARAMETER_SLOT;
  // The nearest lattice integer leaves a signed fraction around each boundary. A fraction
  // just below an integer otherwise rounds to 1 when the lower integer is used as the base.
  const columnInteger = Math.fround(Math.round(eyeColumn));
  const rowInteger = Math.fround(Math.round(eyeRow));
  target.set([columnInteger, rowInteger, Math.fround(eye[2]), eye[2] - Math.fround(eye[2]), 0]);
  target.set(inverse, packed.inverseAffine);
  target.set([focalX, focalY, skew, principalX, principalY], packed.focalX);
  target.set(cameraToEnu, packed.rotation);
  target[packed.maximumDistance] = maximumDistance;
  target[packed.curvatureCoefficient] = earthCurvature
    ? getGPUTerrainCurvatureCoefficient(refractionCoefficient)
    : 0;
  target[packed.curved] = Number(earthCurvature);
  target[packed.eyeColumnFraction] = eyeColumn - columnInteger;
  target[packed.eyeRowFraction] = eyeRow - rowInteger;
  return target;
}
