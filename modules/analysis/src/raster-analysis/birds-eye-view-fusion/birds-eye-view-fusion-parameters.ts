// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  GPU_PINHOLE_RECORD_LAYOUT,
  GPU_POSE_RECORD_LAYOUT,
  packGPUPinholeRecord
} from '../../analysis-core/contracts/camera-geometry';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateFiniteNumber,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const BIRDS_EYE_VIEW_FUSION_ID = 'birds-eye-view-fusion';
// One coverage-mask bit per camera.
export const MAXIMUM_BIRDS_EYE_VIEW_CAMERAS = 32;
// The maximum lattice walk is width + height - 1, and one cell has at most 36 scratch words.
export const MAXIMUM_BIRDS_EYE_VIEW_GRID_AXIS = 1024;
export const MAXIMUM_BIRDS_EYE_VIEW_CELLS = 256 * 1024;
// Also bounds the length of the per-pixel WGSL probability loops and each scratch record.
export const MAXIMUM_BIRDS_EYE_VIEW_CLASSES = 32;
export const MAXIMUM_BIRDS_EYE_VIEW_IMAGE_AXIS = 8192;
// At 1024 mass units per class, the total quantized probability mass still fits in uint32.
export const MAXIMUM_BIRDS_EYE_VIEW_PIXELS = 2 * 1024 * 1024 - 1;
// Limits worst-case work even for rays that cross every admissible cell plane.
export const MAXIMUM_BIRDS_EYE_VIEW_CELL_VISITS = 256 * 1024 * 1024;
export const BIRDS_EYE_VIEW_PROBABILITY_SCALE = 1024;
export const BIRDS_EYE_VIEW_PROBABILITY_TOLERANCE_DENOMINATOR = 100;
export const BIRDS_EYE_VIEW_RIGID_TOLERANCE_DENOMINATOR = 1000;
export const MINIMUM_POSITIVE_NORMAL_FLOAT32 = 2 ** -126;

export const GPU_BIRDS_EYE_VIEW_FUSION_PARAMETER_LENGTH = 7;
export const GPU_BIRDS_EYE_VIEW_FUSION_RIG_POSE_LENGTH = GPU_POSE_RECORD_LAYOUT.wordCount;
export const GPU_BIRDS_EYE_VIEW_FUSION_CAMERA_PARAMETER_LENGTH =
  GPU_PINHOLE_RECORD_LAYOUT.wordCount + GPU_POSE_RECORD_LAYOUT.wordCount;
export const GPU_BIRDS_EYE_VIEW_FUSION_UNSEEN_FRAME = 0xffffffff;

export type GPUBirdsEyeViewFusionGrid = Pick<GPURasterMetadata, 'width' | 'height'>;

export type GPUBirdsEyeViewFusionPlacement = {
  /** World XY at the lower corner of cell (0, 0), in metres. */
  origin: readonly [number, number];
  /** Square cell edge in metres. Must encode as a positive normal float32. */
  cellSize: number;
};

export type GPUBirdsEyeViewFusionSettings = {
  /** Area raster in world XY metres with a positive, axis-aligned square-cell affine. */
  grid: GPURasterMetadata;
  /** Inclusive lower obstacle height in world Z metres. */
  minimumHeight: number;
  /** Inclusive upper obstacle height in world Z metres, strictly above minimumHeight. */
  maximumHeight: number;
  /** Legacy frame ordinal in [0, 0xfffffffe]. Omit when binding a shared frameStamp. */
  frameIndex?: number;
  /** Clear last-seen history. Set on the first submission unless history was initialized. */
  reset?: boolean;
};

export type GPUBirdsEyeViewFusionCalibration = {
  focalLengthX: number;
  focalLengthY: number;
  /** Principal point in the convention where the first pixel centre is (0, 0). */
  principalPointX: number;
  principalPointY: number;
  /** Row-major 3 × 4 proper rigid transform from camera coordinates to rig coordinates. */
  cameraToRig: readonly number[];
};

/** Packs placement, height band, frame ordinal and reset into a uint32 GPUParameterBuffer. */
export function getGPUBirdsEyeViewFusionParameterValues(
  settings: GPUBirdsEyeViewFusionSettings
): Uint32Array {
  const id = BIRDS_EYE_VIEW_FUSION_ID;
  validateRequirement(id, settings != null, 'settings must be given');
  const {grid, minimumHeight, maximumHeight, frameIndex, reset = false} = settings;
  captureBirdsEyeViewFusionGrid(id, grid);
  validateRequirement(id, grid.pixelInterpretation === 'area', 'grid must use area pixels');
  const {affine} = grid;
  validateRequirement(id, affine?.length === 6, 'grid.affine must have exactly 6 coefficients');
  const [cellSize, rowToX, originX, columnToY, rowSize, originY] = affine;
  validateFiniteNumber(id, 'grid.affine[0]', cellSize, MINIMUM_POSITIVE_NORMAL_FLOAT32);
  validateFiniteNumber(id, 'grid.affine[2]', originX);
  validateFiniteNumber(id, 'grid.affine[5]', originY);
  validateRequirement(
    id,
    columnToY === 0 && rowToX === 0 && rowSize === cellSize,
    'grid.affine must describe axis-aligned square cells'
  );
  validateFiniteNumber(id, 'minimumHeight', minimumHeight);
  validateFiniteNumber(id, 'maximumHeight', maximumHeight);
  validateRequirement(
    id,
    Math.fround(minimumHeight) < Math.fround(maximumHeight),
    'maximumHeight must be greater than minimumHeight in float32'
  );
  if (frameIndex !== undefined) {
    validateCapacity(id, 'frameIndex', frameIndex, 0, GPU_BIRDS_EYE_VIEW_FUSION_UNSEEN_FRAME - 1);
  }
  validateRequirement(id, typeof reset === 'boolean', 'reset must be a boolean');
  const values = new Uint32Array(GPU_BIRDS_EYE_VIEW_FUSION_PARAMETER_LENGTH);
  new Float32Array(values.buffer, 0, 5).set([
    originX,
    originY,
    cellSize,
    minimumHeight,
    maximumHeight
  ]);
  values[5] = frameIndex ?? GPU_BIRDS_EYE_VIEW_FUSION_UNSEEN_FRAME;
  values[6] = Number(reset);
  return values;
}

/** Packs intrinsics and the camera-to-rig transform into a float32 GPUParameterBuffer. */
export function getGPUBirdsEyeViewFusionCameraParameterValues(
  calibration: GPUBirdsEyeViewFusionCalibration
): Float32Array {
  const id = BIRDS_EYE_VIEW_FUSION_ID;
  validateRequirement(id, calibration != null, 'calibration must be given');
  const {focalLengthX, focalLengthY, principalPointX, principalPointY, cameraToRig} = calibration;
  const optics = packGPUPinholeRecord(
    {
      fx: focalLengthX,
      fy: focalLengthY,
      cx: principalPointX,
      cy: principalPointY
    },
    id
  );
  return Float32Array.from([...optics, ...packTransform('cameraToRig', cameraToRig)]);
}

/** Packs a row-major 3 × 4 rig-to-world transform into a float32 GPUParameterBuffer. */
export function getGPUBirdsEyeViewFusionRigPoseParameterValues(
  rigToWorld: readonly number[]
): Float32Array {
  return packTransform('rigToWorld', rigToWorld);
}

/** Makes area-pixel metadata from the same float32 placement used by fusion. */
export function getGPUBirdsEyeViewFusionRasterGrid(
  grid: GPUBirdsEyeViewFusionGrid,
  placement: GPUBirdsEyeViewFusionPlacement
): GPURasterMetadata {
  const {width, height} = captureBirdsEyeViewFusionGrid(BIRDS_EYE_VIEW_FUSION_ID, grid);
  const [originX, originY, cellSize] = getPackedPlacement(placement);
  return {
    width,
    height,
    affine: [cellSize, 0, originX, 0, cellSize, originY],
    pixelInterpretation: 'area'
  };
}

export function captureBirdsEyeViewFusionGrid(id: string, source: GPUBirdsEyeViewFusionGrid) {
  validateRequirement(id, source != null && typeof source === 'object', 'grid must be given');
  const grid = captureConstructionFields(source, ['width', 'height']);
  validateCapacity(id, 'grid.width', grid.width, 1, MAXIMUM_BIRDS_EYE_VIEW_GRID_AXIS);
  validateCapacity(id, 'grid.height', grid.height, 1, MAXIMUM_BIRDS_EYE_VIEW_GRID_AXIS);
  validateMaximumCount(
    id,
    'grid.width * grid.height',
    grid.width * grid.height,
    MAXIMUM_BIRDS_EYE_VIEW_CELLS
  );
  return grid;
}

function getPackedPlacement(
  placement: GPUBirdsEyeViewFusionPlacement
): readonly [number, number, number] {
  const id = BIRDS_EYE_VIEW_FUSION_ID;
  validateRequirement(id, placement != null, 'placement must be given');
  const {origin, cellSize} = placement;
  validateRequirement(id, origin?.length === 2, 'origin must have exactly 2 coordinates');
  validateFiniteNumber(id, 'origin[0]', origin[0]);
  validateFiniteNumber(id, 'origin[1]', origin[1]);
  validateFiniteNumber(id, 'cellSize', cellSize, MINIMUM_POSITIVE_NORMAL_FLOAT32);
  return [Math.fround(origin[0]), Math.fround(origin[1]), Math.fround(cellSize)];
}

function packTransform(name: string, transform: readonly number[]): Float32Array {
  const id = BIRDS_EYE_VIEW_FUSION_ID;
  validateRequirement(
    id,
    transform?.length === GPU_BIRDS_EYE_VIEW_FUSION_RIG_POSE_LENGTH,
    `${name} must have exactly 12 row-major components`
  );
  const values = Float32Array.from({length: transform.length}, (_, component) => {
    const value = transform[component];
    validateFiniteNumber(id, `${name}[${component}]`, value);
    return value;
  });
  const first = values.subarray(0, 3);
  const second = values.subarray(4, 7);
  const third = values.subarray(8, 11);
  // Every finite float32 word is an integer in units of 2^-149. Compare its exact
  // Gram products against 1/1000, the same rational bound as the shader.
  const words = new Uint32Array(values.buffer);
  const coefficients = Array.from(words, word => {
    const exponent = (word >>> 23) & 0xff;
    const significand = (word & 0x7fffff) | (exponent > 0 ? 0x800000 : 0);
    const magnitude = BigInt(significand) << BigInt(Math.max(exponent - 1, 0));
    return word >>> 31 ? -magnitude : magnitude;
  });
  const productUnit = 1n << 298n;
  const denominator = BigInt(BIRDS_EYE_VIEW_RIGID_TOLERANCE_DENOMINATOR);
  function hasValidGramEntry(left: number, right: number): boolean {
    const product =
      coefficients[left] * coefficients[right] +
      coefficients[left + 1] * coefficients[right + 1] +
      coefficients[left + 2] * coefficients[right + 2];
    const expected = left === right ? productUnit : 0n;
    const scaledError = (product - expected) * denominator;
    return scaledError >= -productUnit && scaledError <= productUnit;
  }
  const determinant =
    first[0] * (second[1] * third[2] - second[2] * third[1]) +
    first[1] * (second[2] * third[0] - second[0] * third[2]) +
    first[2] * (second[0] * third[1] - second[1] * third[0]);
  const tolerance = 1 / BIRDS_EYE_VIEW_RIGID_TOLERANCE_DENOMINATOR;
  validateRequirement(
    id,
    determinant > 0 &&
      hasValidGramEntry(0, 0) &&
      hasValidGramEntry(4, 4) &&
      hasValidGramEntry(8, 8) &&
      hasValidGramEntry(0, 4) &&
      hasValidGramEntry(0, 8) &&
      hasValidGramEntry(4, 8),
    `${name} rotation must have positive determinant and Gram error per component at most ${tolerance}`
  );
  return values;
}
