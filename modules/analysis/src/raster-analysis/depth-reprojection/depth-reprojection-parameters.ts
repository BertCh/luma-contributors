// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  GPU_PINHOLE_RECORD_LAYOUT,
  GPU_POSE_RECORD_LAYOUT,
  packGPUPinholeRecord,
  pixelEdgeToCentre,
  type GPUPinholeIntrinsics
} from '../../analysis-core/contracts/camera-geometry';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const DEPTH_REPROJECTION_ID = 'depth-reprojection';
export const DEPTH_REPROJECTION_THRESHOLD_INDEX = 2 * GPU_PINHOLE_RECORD_LAYOUT.wordCount;
export const DEPTH_REPROJECTION_PARAMETER_COUNT = DEPTH_REPROJECTION_THRESHOLD_INDEX + 1;
export const DEPTH_REPROJECTION_TRANSFORM_LENGTH = GPU_POSE_RECORD_LAYOUT.wordCount;
export const DEPTH_REPROJECTION_MISSING_AGE = 0xffffffff;
export const DEPTH_REPROJECTION_MAXIMUM_AGE = DEPTH_REPROJECTION_MISSING_AGE - 1;

/** Per-pixel codes. Read validity separately to distinguish filled holes from missing depth. */
export const DEPTH_REPROJECTION_PIXEL_STATUS = Object.freeze({
  valid: 0,
  hole: 1,
  disocclusion: 2,
  outside: 3
});

// Keeps pixel and half-pixel coordinates exact and bounds the parallel edge rasterizer.
export const MAXIMUM_DEPTH_REPROJECTION_AXIS = 4096;
// Fits UHD video and keeps the largest scratch binding (three words per pixel) at most 96 MiB.
export const MAXIMUM_DEPTH_REPROJECTION_PIXELS = 2 ** 23;
// Each hole searches at most a 9-by-9 window, clipped to a disk.
export const MAXIMUM_DEPTH_REPROJECTION_FILL_RADIUS = 4;
export const DEPTH_REPROJECTION_APPROXIMATION_FIELDS = ['approximation'] as const;
// Restrict extreme calibration and metric inputs so unprojection, pose and projection fit in f32.
export const MINIMUM_DEPTH_REPROJECTION_FOCAL_LENGTH = 2 ** -16;
export const MAXIMUM_DEPTH_REPROJECTION_INTRINSIC = 2 ** 16;
export const MINIMUM_DEPTH_REPROJECTION_DEPTH = 2 ** -32;
export const MAXIMUM_DEPTH_REPROJECTION_DEPTH = 2 ** 32;

export type DepthReprojectionGrid = Pick<GPURasterMetadata, 'width' | 'height'>;

/** Shared zero-skew pinhole shape. The packed records always use integer pixel centres. */
export type GPUDepthReprojectionIntrinsics = GPUPinholeIntrinsics;

export type GPUDepthReprojectionParameters = {
  previous: GPUDepthReprojectionIntrinsics;
  current: GPUDepthReprojectionIntrinsics;
  /** Origin of both supplied principal points. Defaults to integer centres at (0, 0). */
  pixelOrigin?: 'pixel-centre' | 'pixel-edge';
  /** Strict absolute axial-depth jump in metres used to mark exposed gaps. Defaults to 0.1. */
  depthDiscontinuityThreshold?: number;
};

/** Packs two shared integer-centre pinhole records and the threshold for the caller-owned view. */
export function getGPUDepthReprojectionParameterValues(
  parameters: GPUDepthReprojectionParameters
): Float32Array {
  validateRequirement(
    DEPTH_REPROJECTION_ID,
    parameters !== null && typeof parameters === 'object',
    'parameters must supply previous and current pinhole intrinsics'
  );
  const {pixelOrigin = 'pixel-centre'} = parameters;
  validateRequirement(
    DEPTH_REPROJECTION_ID,
    pixelOrigin === 'pixel-centre' || pixelOrigin === 'pixel-edge',
    "parameters.pixelOrigin must be 'pixel-centre' or 'pixel-edge'"
  );
  const values = new Float32Array(DEPTH_REPROJECTION_PARAMETER_COUNT);
  for (const [cameraIndex, camera] of (['previous', 'current'] as const).entries()) {
    const intrinsics = parameters[camera];
    validateRequirement(
      DEPTH_REPROJECTION_ID,
      intrinsics !== null && typeof intrinsics === 'object',
      `parameters.${camera} must supply fx, fy, cx and cy`
    );
    const {fx, fy, cx, cy} = intrinsics;
    const centered = {
      fx,
      fy,
      cx: pixelOrigin === 'pixel-edge' && typeof cx === 'number' ? pixelEdgeToCentre(cx) : cx,
      cy: pixelOrigin === 'pixel-edge' && typeof cy === 'number' ? pixelEdgeToCentre(cy) : cy
    };
    for (const name of ['fx', 'fy', 'cx', 'cy'] as const) {
      validateFiniteNumber(
        DEPTH_REPROJECTION_ID,
        `parameters.${camera}.${name}`,
        centered[name],
        name === 'fx' || name === 'fy'
          ? MINIMUM_DEPTH_REPROJECTION_FOCAL_LENGTH
          : -MAXIMUM_DEPTH_REPROJECTION_INTRINSIC,
        MAXIMUM_DEPTH_REPROJECTION_INTRINSIC
      );
    }
    values.set(
      packGPUPinholeRecord(centered, DEPTH_REPROJECTION_ID),
      GPU_PINHOLE_RECORD_LAYOUT.wordCount * cameraIndex
    );
  }
  const threshold = parameters.depthDiscontinuityThreshold ?? 0.1;
  validateFiniteNumber(
    DEPTH_REPROJECTION_ID,
    'parameters.depthDiscontinuityThreshold',
    threshold,
    0,
    MAXIMUM_DEPTH_REPROJECTION_DEPTH
  );
  values[DEPTH_REPROJECTION_THRESHOLD_INDEX] = threshold;
  return values;
}

export function resolveDepthReprojectionGrid(
  id: string,
  name: string,
  grid: DepthReprojectionGrid
) {
  validateRequirement(
    id,
    grid !== null && typeof grid === 'object',
    `${name} must declare width and height`
  );
  const {width, height} = captureConstructionFields(grid, ['width', 'height']);
  validateCapacity(id, `${name}.width`, width, 1, MAXIMUM_DEPTH_REPROJECTION_AXIS);
  validateCapacity(id, `${name}.height`, height, 1, MAXIMUM_DEPTH_REPROJECTION_AXIS);
  const pixelCount = width * height;
  validateCapacity(id, `${name} pixel count`, pixelCount, 1, MAXIMUM_DEPTH_REPROJECTION_PIXELS);
  return {width, height, pixelCount};
}

export function resolveDepthReprojectionFillRadius(id: string, radius: number | undefined): number {
  const fillRadius = radius === undefined ? 0 : radius;
  validateCapacity(id, 'fillRadius', fillRadius, 0, MAXIMUM_DEPTH_REPROJECTION_FILL_RADIUS);
  return fillRadius;
}

export function resolveDepthReprojectionSpatialContext(
  id: string,
  spatialContext: GPUSpatialContext | undefined
): GPUSpatialContext {
  const context = resolveGPUSpatialContext(`${id} spatialContext`, spatialContext, {
    coordinateSpaces: ['planar'],
    metrics: ['native'],
    units: ['native', 'meters']
  });
  validateRequirement(
    id,
    !context.frame && !context.datum,
    'spatialContext must describe a local camera with no projected frame or datum'
  );
  return context;
}
