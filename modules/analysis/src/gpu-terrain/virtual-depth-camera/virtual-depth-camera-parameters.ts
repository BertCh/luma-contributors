// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {resolveGPURasterContext} from '../../analysis-core/contracts/raster-grid';
import {
  validateCapacity,
  validateFiniteNumber,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const VIRTUAL_DEPTH_CAMERA_ID = 'virtual-depth-camera';

/** Keeps terrain indices and center coordinates exactly representable in float32. */
const MAXIMUM_GRID_DIMENSION = 32768;
/** Keeps each canonical raster plane at or below 64 MiB. */
const MAXIMUM_GRID_CELL_COUNT = 2 ** 24;
/** Bounds the size of an image row and the magnitude of pinhole sample coordinates. */
export const MAXIMUM_IMAGE_DIMENSION = 8192;
/** Keeps each image plane and the reduction input at or below 16 MiB. */
export const MAXIMUM_IMAGE_PIXEL_COUNT = 2 ** 22;
/** Caps the serial patch walk of a single pixel. */
export const MAXIMUM_RAY_ITERATIONS = 4096;
export const DEFAULT_RAY_ITERATIONS = 1024;
/** Native-unit height and depth bound, keeping plane and noise arithmetic in float32 range. */
export const MAXIMUM_DEPTH = 10_000_000;
/** Positive axial depth floor. Zero is reserved internally for a miss. */
export const MINIMUM_DEPTH = Math.fround(0.0001);
/** Bounds the camera's pixel-center position for float32 traversal. */
export const MAXIMUM_GRID_ORIGIN = 2 ** 20;
/** Bounds the inverse transform used in ray velocities and physical gradients. */
export const MAXIMUM_INVERSE_AXIS = 1_000_000;
/** Leave room for two rounded products when the shader checks inverse orientation and rank. */
export const INVERSE_DETERMINANT_RELATIVE_FLOOR = 8 * 2 ** -23;
/** Smallest normal float32. Subnormal determinants may round to zero on the device. */
export const MINIMUM_NORMAL_FLOAT32 = 2 ** -126;
/** Focal and principal bounds keep the pinhole slopes and their squared norms finite. */
export const MINIMUM_FOCAL_LENGTH = 0.125;
export const MAXIMUM_INTRINSIC = 32768;
/** Positive quantisation must have a finite reciprocal. Zero disables quantisation. */
export const MINIMUM_DEPTH_RESOLUTION = Math.fround(0.000001);
/** Guards orthogonalization when the normalized look and up inputs are nearly parallel. */
const MINIMUM_CAMERA_BASIS_SINE = 0.0001;

export const VIRTUAL_DEPTH_CAMERA_PARAMETER_WORD = {
  seed: 0,
  focalLength: 1,
  principalPoint: 3,
  gridPosition: 5,
  forward: 8,
  right: 11,
  inverseColumn: 14,
  inverseRow: 16,
  minimumDepth: 18,
  maximumDepth: 19,
  depthSigmaIntercept: 20,
  depthSigmaSlope: 21,
  depthResolution: 22,
  incidenceDropout: 23
} as const;

/** Number of uint32 words supplied to the camera each submission. */
export const GPU_VIRTUAL_DEPTH_CAMERA_PARAMETER_LENGTH = 24;

type CameraVector = readonly [number, number, number];
type ImagePosition = readonly [number, number];

/** Per-frame pinhole, pose, clipping interval and depth-noise calibration. */
export type GPUVirtualDepthCameraSettings = {
  /** Source affine and pixel interpretation. Use the contributor's grid dimensions. */
  grid: GPURasterMetadata;
  /** Positive horizontal and vertical focal lengths in pixels. */
  focalLength: ImagePosition;
  /** Principal point in image coordinates with the top-left pixel center at [0.5, 0.5]. */
  principalPoint: ImagePosition;
  /** World XYZ in the same planar linear frame and height datum as the terrain. */
  cameraPosition: CameraVector;
  /** World vector pointing along the optical axis. */
  cameraForward: CameraVector;
  /** World vector pointing toward the top of the image, projected orthogonal to cameraForward. */
  cameraUp: CameraVector;
  /** Inclusive near axial depth. Defaults to approximately 0.0001 in native units. */
  minimumDepth?: number;
  /** Inclusive far axial depth, strictly greater than minimumDepth. */
  maximumDepth: number;
  /** Gaussian standard deviation at depth zero in native units. Defaults to zero. */
  depthSigmaIntercept?: number;
  /** Gaussian standard deviation added per unit of clean axial depth, in [0, 1]. */
  depthSigmaSlope?: number;
  /** Round noisy depths to the nearest multiple, with half ties up. Zero disables quantisation. */
  depthResolution?: number;
  /** Dropout probability at grazing incidence, in [0, 1]. Defaults to zero. */
  incidenceDropout?: number;
  /** Full uint32 Philox seed. Defaults to zero. */
  seed?: number;
};

/** Validates the uniform grid and returns the two world-to-pixel linear rows. */
export function getVirtualDepthCameraGridInverse(id: string, grid: GPURasterMetadata) {
  validateRequirement(
    id,
    grid !== null && typeof grid === 'object',
    'grid must specify raster dimensions and affine'
  );
  validateCapacity(id, 'grid.width', grid.width, 2, MAXIMUM_GRID_DIMENSION);
  validateCapacity(id, 'grid.height', grid.height, 2, MAXIMUM_GRID_DIMENSION);
  validateMaximumCount(
    id,
    'grid.width * grid.height',
    grid.width * grid.height,
    MAXIMUM_GRID_CELL_COUNT
  );
  validateRequirement(id, grid.affine?.length === 6, 'grid.affine must contain six finite values');
  const {parameterValues} = resolveGPURasterContext(id, {
    grid,
    localOrigin: [grid.affine[2], grid.affine[5]]
  });
  const columnWorldX = parameterValues[2];
  const rowWorldX = parameterValues[3];
  const columnWorldY = parameterValues[4];
  const rowWorldY = parameterValues[5];
  // Use the same represented axes for both the inverse and its determinant.
  const determinant = columnWorldX * rowWorldY - rowWorldX * columnWorldY;
  const inverseColumn = [rowWorldY / determinant, -rowWorldX / determinant] as const;
  const inverseRow = [-columnWorldY / determinant, columnWorldX / determinant] as const;
  for (const value of [...inverseColumn, ...inverseRow]) {
    validateFiniteNumber(
      id,
      'grid.affine inverse coefficient',
      value,
      -MAXIMUM_INVERSE_AXIS,
      MAXIMUM_INVERSE_AXIS
    );
  }
  const mainProduct = Math.fround(Math.fround(inverseColumn[0]) * Math.fround(inverseRow[1]));
  const crossProduct = Math.fround(Math.fround(inverseColumn[1]) * Math.fround(inverseRow[0]));
  const productMagnitude = Math.abs(mainProduct) + Math.abs(crossProduct);
  const packedDeterminant = Math.fround(mainProduct - crossProduct);
  validateRequirement(
    id,
    Math.abs(packedDeterminant) > productMagnitude * INVERSE_DETERMINANT_RELATIVE_FLOOR &&
      Math.abs(packedDeterminant) >= MINIMUM_NORMAL_FLOAT32,
    'grid.affine inverse must have a normal float32 determinant greater than eight float32 epsilons times the sum of the product magnitudes'
  );
  return {inverseColumn, inverseRow};
}

function normalizeCameraVector(name: string, value: CameraVector): CameraVector {
  validateRequirement(
    VIRTUAL_DEPTH_CAMERA_ID,
    value?.length === 3 && value.every(Number.isFinite),
    `${name} must contain three finite coordinates`
  );
  const scale = Math.max(...value.map(Math.abs));
  validateRequirement(VIRTUAL_DEPTH_CAMERA_ID, scale > 0, `${name} must have nonzero length`);
  const [first, second, third] = value;
  const length = Math.hypot(first / scale, second / scale, third / scale);
  return [first / scale / length, second / scale / length, third / scale / length];
}

/** Packs camera and grid words for a caller-owned uint32 GPUParameterBuffer. */
export function getGPUVirtualDepthCameraParameterValues(
  settings: GPUVirtualDepthCameraSettings
): Uint32Array {
  const {
    grid,
    focalLength,
    principalPoint,
    cameraPosition,
    cameraForward,
    cameraUp,
    minimumDepth = MINIMUM_DEPTH,
    maximumDepth,
    depthSigmaIntercept = 0,
    depthSigmaSlope = 0,
    depthResolution = 0,
    incidenceDropout = 0,
    seed = 0
  } = settings;
  const id = VIRTUAL_DEPTH_CAMERA_ID;
  const {inverseColumn, inverseRow} = getVirtualDepthCameraGridInverse(id, grid);
  validateRequirement(id, focalLength?.length === 2, 'focalLength must contain two pixel values');
  validateRequirement(
    id,
    principalPoint?.length === 2,
    'principalPoint must contain two pixel values'
  );
  for (const axis of [0, 1] as const) {
    validateFiniteNumber(
      id,
      `focalLength[${axis}]`,
      focalLength[axis],
      MINIMUM_FOCAL_LENGTH,
      MAXIMUM_INTRINSIC
    );
    validateFiniteNumber(
      id,
      `principalPoint[${axis}]`,
      principalPoint[axis],
      -MAXIMUM_INTRINSIC,
      MAXIMUM_INTRINSIC
    );
  }
  validateRequirement(
    id,
    cameraPosition?.length === 3 && cameraPosition.every(Number.isFinite),
    'cameraPosition must contain three finite coordinates'
  );
  const shift = grid.pixelInterpretation === 'area' ? 0.5 : 0;
  const worldOffsetX = cameraPosition[0] - grid.affine[2];
  const worldOffsetY = cameraPosition[1] - grid.affine[5];
  const gridPosition = [
    inverseColumn[0] * worldOffsetX + inverseColumn[1] * worldOffsetY - shift,
    inverseRow[0] * worldOffsetX + inverseRow[1] * worldOffsetY - shift,
    cameraPosition[2]
  ] as const;
  validateFiniteNumber(
    id,
    'cameraPosition column',
    gridPosition[0],
    -MAXIMUM_GRID_ORIGIN,
    MAXIMUM_GRID_ORIGIN
  );
  validateFiniteNumber(
    id,
    'cameraPosition row',
    gridPosition[1],
    -MAXIMUM_GRID_ORIGIN,
    MAXIMUM_GRID_ORIGIN
  );
  validateFiniteNumber(id, 'cameraPosition height', gridPosition[2], -MAXIMUM_DEPTH, MAXIMUM_DEPTH);

  const forward = normalizeCameraVector('cameraForward', cameraForward);
  const up = normalizeCameraVector('cameraUp', cameraUp);
  const right = [
    forward[1] * up[2] - forward[2] * up[1],
    forward[2] * up[0] - forward[0] * up[2],
    forward[0] * up[1] - forward[1] * up[0]
  ] as const;
  const rightLength = Math.hypot(...right);
  validateRequirement(
    id,
    rightLength >= MINIMUM_CAMERA_BASIS_SINE,
    `cameraUp must form a sine of at least ${MINIMUM_CAMERA_BASIS_SINE} with cameraForward`
  );

  validateFiniteNumber(id, 'minimumDepth', minimumDepth, MINIMUM_DEPTH, MAXIMUM_DEPTH);
  validateFiniteNumber(id, 'maximumDepth', maximumDepth, MINIMUM_DEPTH, MAXIMUM_DEPTH);
  validateRequirement(
    id,
    Math.fround(maximumDepth) > Math.fround(minimumDepth),
    'maximumDepth must exceed minimumDepth in float32'
  );
  validateFiniteNumber(id, 'depthSigmaIntercept', depthSigmaIntercept, 0, MAXIMUM_DEPTH);
  validateFiniteNumber(id, 'depthSigmaSlope', depthSigmaSlope, 0, 1);
  validateFiniteNumber(id, 'depthResolution', depthResolution, 0, MAXIMUM_DEPTH);
  validateRequirement(
    id,
    depthResolution === 0 || Math.fround(depthResolution) >= MINIMUM_DEPTH_RESOLUTION,
    `depthResolution must be zero or at least ${MINIMUM_DEPTH_RESOLUTION}`
  );
  validateFiniteNumber(id, 'incidenceDropout', incidenceDropout, 0, 1);
  validateCapacity(id, 'seed', seed, 0);

  const word = VIRTUAL_DEPTH_CAMERA_PARAMETER_WORD;
  const values = new Float32Array(GPU_VIRTUAL_DEPTH_CAMERA_PARAMETER_LENGTH);
  values.set(focalLength, word.focalLength);
  values.set(principalPoint, word.principalPoint);
  values.set(gridPosition, word.gridPosition);
  values.set(forward, word.forward);
  values.set(
    right.map(component => component / rightLength),
    word.right
  );
  values.set(inverseColumn, word.inverseColumn);
  values.set(inverseRow, word.inverseRow);
  values[word.minimumDepth] = minimumDepth;
  values[word.maximumDepth] = maximumDepth;
  values[word.depthSigmaIntercept] = depthSigmaIntercept;
  values[word.depthSigmaSlope] = depthSigmaSlope;
  values[word.depthResolution] = depthResolution;
  values[word.incidenceDropout] = incidenceDropout;
  const words = new Uint32Array(values.buffer);
  words[word.seed] = seed;
  return words;
}
