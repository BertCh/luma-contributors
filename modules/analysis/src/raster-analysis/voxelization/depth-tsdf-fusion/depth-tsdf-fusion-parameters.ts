// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GraphDataView} from '@luma.gl/graph/gpu-core';
import type {GPUVectorFormat} from '@luma.gl/graph/gpu-data';
import {
  GPU_PINHOLE_RECORD_LAYOUT,
  GPU_POSE_RECORD_LAYOUT,
  GPU_POSE_RIGIDITY_TOLERANCE,
  packGPUPinholeRecord,
  packGPUPoseRecord
} from '../../../analysis-core/contracts/camera-geometry';
import {
  validateCapacity,
  validateFiniteNumber,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {captureConstructionFields} from '../../../analysis-core/kernels/construction-snapshot';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../../analysis-core/contracts/spatial-context';
import {getKnownGPUSpatialFrameUnit} from '../../../analysis-core/contracts/spatial-frame';
import {
  getGPUVolumeVoxelizationParameterValues,
  GPU_VOLUME_VOXELIZATION_MAXIMUM_AXIS_CELLS,
  type GPUVolumeVoxelizationGrid,
  type GPUVolumeVoxelizationPlacement
} from '../voxelization-parameters';
import type {GPUVolumeIsosurfaceGrid} from '../../volume-isosurface/index';

export const DEPTH_TSDF_ID = 'depth-tsdf-fusion';

/** Keeps the optional four-word colour field within a 64 MiB binding. */
export const GPU_DEPTH_TSDF_MAXIMUM_CELLS = 4 * 1024 * 1024;
/** Keeps the optional three-word RGB input within a 48 MiB binding. */
export const GPU_DEPTH_TSDF_MAXIMUM_PIXELS = 4 * 1024 * 1024;
/** Keeps integer and half-integer pixel addresses exact in float32. */
export const MAXIMUM_IMAGE_AXIS = 8192;
/** Keeps unit observations significant in the sum of weights even at the cap. */
export const MAXIMUM_WEIGHT = 2 ** 23;
/** Positive float32 values below this magnitude can flush to zero on the device. */
export const MINIMUM_NORMAL = 2 ** -126;
/** Leaves arithmetic headroom for voxel offsets, rotated positions and depth differences. */
export const MAXIMUM_METRIC_VALUE = 2 ** 60;
/** Bounds both projection and inverse projection of the admitted image. */
const MINIMUM_FOCAL_LENGTH = 2 ** -20;
const MAXIMUM_PIXEL_PARAMETER = 2 ** 20;

export type GPUDepthTSDFFusionSettings = {
  /** Positive truncation distance in metres along camera Z. */
  truncation: number;
  /** Cap on the stored geometric and colour weights, applied after each average. At least one. */
  maximumWeight: number;
};

/** Float32 words in the independent fusion settings view. */
export const GPU_DEPTH_TSDF_FUSION_PARAMETER_LENGTH = 2;

/** Packs [truncation, maximumWeight] for a float32 GPUParameterBuffer. */
export function getGPUDepthTSDFFusionParameterValues(
  settings: GPUDepthTSDFFusionSettings
): Float32Array {
  return packDepthTSDFSettings(DEPTH_TSDF_ID, settings);
}

/** @internal */
export function packDepthTSDFSettings(
  id: string,
  settings: GPUDepthTSDFFusionSettings
): Float32Array {
  validateRequirement(id, settings != null, 'settings must be given');
  const {truncation, maximumWeight} = settings;
  validateFiniteNumber(id, 'truncation', truncation, MINIMUM_NORMAL, MAXIMUM_METRIC_VALUE);
  validateFiniteNumber(id, 'maximumWeight', maximumWeight, 1, MAXIMUM_WEIGHT);
  return Float32Array.of(truncation, maximumWeight);
}

/** @internal Validate and capture the canonical row-major pose. */
export function packDepthTSDFPose(id: string, input: ArrayLike<number>): Float32Array {
  validateRequirement(
    id,
    input?.length === GPU_POSE_RECORD_LAYOUT.wordCount,
    'cameraToWorld must have 12 row-major values'
  );
  const pose = packGPUPoseRecord(input, id);
  const {translationX, translationY, translationZ} = GPU_POSE_RECORD_LAYOUT;
  for (const word of [translationX, translationY, translationZ]) {
    validateFiniteNumber(
      id,
      `cameraToWorld[${word}]`,
      pose[word],
      -MAXIMUM_METRIC_VALUE,
      MAXIMUM_METRIC_VALUE
    );
  }
  return pose;
}

/** @internal Validate and capture intrinsics with the bounded TSDF projection domain. */
export function packDepthTSDFIntrinsics(id: string, input: ArrayLike<number>): Float32Array {
  validateRequirement(
    id,
    input?.length === GPU_PINHOLE_RECORD_LAYOUT.wordCount,
    'intrinsics must have four values [fx, fy, cx, cy]'
  );
  const layout = GPU_PINHOLE_RECORD_LAYOUT;
  const pinhole = packGPUPinholeRecord(
    {
      fx: input[layout.fx],
      fy: input[layout.fy],
      cx: input[layout.cx],
      cy: input[layout.cy]
    },
    id
  );
  validateFiniteNumber(
    id,
    'intrinsics.fx',
    pinhole[layout.fx],
    MINIMUM_FOCAL_LENGTH,
    MAXIMUM_PIXEL_PARAMETER
  );
  validateFiniteNumber(
    id,
    'intrinsics.fy',
    pinhole[layout.fy],
    MINIMUM_FOCAL_LENGTH,
    MAXIMUM_PIXEL_PARAMETER
  );
  validateFiniteNumber(
    id,
    'intrinsics.cx',
    pinhole[layout.cx],
    -MAXIMUM_PIXEL_PARAMETER,
    MAXIMUM_PIXEL_PARAMETER
  );
  validateFiniteNumber(
    id,
    'intrinsics.cy',
    pinhole[layout.cy],
    -MAXIMUM_PIXEL_PARAMETER,
    MAXIMUM_PIXEL_PARAMETER
  );
  return pinhole;
}

export function validateDepthTSDFView<Format extends GPUVectorFormat>(
  id: string,
  path: string,
  view: GraphDataView,
  format: Format,
  length: number
): asserts view is GraphDataView<Format> {
  validateSinglePackedView(view, [format], `${id} ${path}`, id);
  validateViewLength(id, path, view, length);
}

function getGridCellCount(id: string, dimensions: GPUVolumeVoxelizationGrid['dimensions']): number {
  validateRequirement(id, dimensions?.length === 3, 'grid.dimensions must have exactly 3 axes');
  for (let axis = 0; axis < 3; axis++) {
    validateCapacity(
      id,
      `grid.dimensions[${axis}]`,
      dimensions[axis],
      1,
      GPU_VOLUME_VOXELIZATION_MAXIMUM_AXIS_CELLS
    );
  }
  const count = dimensions[0] * dimensions[1] * dimensions[2];
  validateMaximumCount(id, 'grid cell count', count, GPU_DEPTH_TSDF_MAXIMUM_CELLS);
  return count;
}

export function captureDepthTSDFGrid(id: string, grid: GPUVolumeVoxelizationGrid) {
  validateRequirement(id, grid != null, 'grid must be given');
  const {dimensions, parameters} = captureConstructionFields(grid, ['dimensions', 'parameters']);
  validateRequirement(id, dimensions?.length === 3, 'grid.dimensions must have exactly 3 axes');
  const dimensionsSnapshot = [dimensions[0], dimensions[1], dimensions[2]] as const;
  const cellCount = getGridCellCount(id, dimensionsSnapshot);
  validateDepthTSDFView(id, 'grid.parameters', parameters, 'float32', 4);
  return {grid: {dimensions: dimensionsSnapshot, parameters}, cellCount};
}

/** @internal Resolve the Cartesian frame and refuse declared scales other than metres. */
export function resolveDepthTSDFSpatialContext(
  id: string,
  spatialContext: GPUSpatialContext | undefined
): GPUSpatialContext {
  const context = resolveGPUSpatialContext(id, spatialContext, {
    coordinateSpaces: ['planar'],
    metrics: ['native'],
    units: ['native', 'meters']
  });
  const frame = context.frame;
  const unit =
    frame?.unit ??
    (frame?.crs ? getKnownGPUSpatialFrameUnit(frame.crs.trim().toUpperCase()) : undefined);
  validateRequirement(
    id,
    unit?.metersPerUnit === undefined || unit.metersPerUnit === 1,
    'spatialContext.frame.unit.metersPerUnit must be 1 for a metre grid'
  );
  return context;
}

/**
 * Maps minimum-corner voxel placement to the voxel-centre lattice for GPUVolumeIsosurface.
 * Each dimension must be at least two. Use the same placement for fusion and meshing.
 * A corner-to-centre shift must be exactly representable. Rebase to a local origin otherwise.
 */
export function getGPUDepthTSDFSurfaceGrid(
  dimensions: GPUVolumeVoxelizationGrid['dimensions'],
  placement: GPUVolumeVoxelizationPlacement
): GPUVolumeIsosurfaceGrid {
  getGridCellCount(DEPTH_TSDF_ID, dimensions);
  validateRequirement(
    DEPTH_TSDF_ID,
    dimensions.every(length => length >= 2),
    'grid.dimensions must be at least 2 on each surface axis'
  );
  const [originColumn, originRow, originLayer, voxelSize] =
    getGPUVolumeVoxelizationParameterValues(placement);
  const [nx, ny, nz] = dimensions;
  validateFiniteNumber(DEPTH_TSDF_ID, 'voxelSize', voxelSize, MINIMUM_NORMAL, MAXIMUM_METRIC_VALUE);
  const halfSize = voxelSize / 2;
  function getSurfaceOrigin(coordinate: number, axis: number): number {
    validateFiniteNumber(
      DEPTH_TSDF_ID,
      `origin[${axis}]`,
      coordinate,
      -MAXIMUM_METRIC_VALUE,
      MAXIMUM_METRIC_VALUE
    );
    const centre = Math.fround(coordinate + halfSize);
    // Subtract the larger term so a tiny shift cannot disappear in the host-side check.
    const exact =
      Math.abs(coordinate) >= halfSize
        ? centre - coordinate === halfSize
        : centre - halfSize === coordinate;
    validateRequirement(
      DEPTH_TSDF_ID,
      exact,
      `origin[${axis}] and voxelSize must give an exact float32 half-voxel shift; use a local origin`
    );
    return centre;
  }
  return {
    nx,
    ny,
    nz,
    origin: [
      getSurfaceOrigin(originColumn, 0),
      getSurfaceOrigin(originRow, 1),
      getSurfaceOrigin(originLayer, 2)
    ],
    spacing: [voxelSize, voxelSize, voxelSize]
  };
}

export const DEPTH_TSDF_GRID_LIMITS_WGSL = /* wgsl */ `
const TSDF_MINIMUM_NORMAL: f32 = ${MINIMUM_NORMAL};
const TSDF_MAXIMUM_METRIC: f32 = ${MAXIMUM_METRIC_VALUE}.0;
fn hasUsableTSDFPlacement() -> bool {
  let origin = getOrigin();
  let size = getVoxelSize();
  return isFinitePosition(origin) && all(abs(origin) <= vec3f(TSDF_MAXIMUM_METRIC)) &&
    isFiniteValue(size) && size >= TSDF_MINIMUM_NORMAL && size <= TSDF_MAXIMUM_METRIC;
}
`;

export const DEPTH_TSDF_CAMERA_LIMITS_WGSL = /* wgsl */ `
const TSDF_MAXIMUM_WEIGHT: f32 = ${MAXIMUM_WEIGHT}.0;
fn hasUsableTSDFIntrinsics(focal: vec2f, principal: vec2f) -> bool {
  return isFinitePosition(vec3f(focal, principal.x)) && isFiniteValue(principal.y) &&
    all(focal >= vec2f(${MINIMUM_FOCAL_LENGTH})) && all(focal <= vec2f(${MAXIMUM_PIXEL_PARAMETER}.0)) &&
    all(abs(principal) <= vec2f(${MAXIMUM_PIXEL_PARAMETER}.0));
}
fn hasUsableTSDFBasis(first: vec3f, second: vec3f, third: vec3f) -> bool {
  if (!isFinitePosition(first) || !isFinitePosition(second) || !isFinitePosition(third) ||
      any(abs(first) > vec3f(2.0)) || any(abs(second) > vec3f(2.0)) || any(abs(third) > vec3f(2.0))) {
    return false;
  }
  // Include packed dot-product rounding above the tolerance used by the float64 packer.
  let tolerance = ${GPU_POSE_RIGIDITY_TOLERANCE + 2 ** -20};
  return abs(dot(first, first) - 1.0) <= tolerance && abs(dot(second, second) - 1.0) <= tolerance &&
    abs(dot(third, third) - 1.0) <= tolerance && abs(dot(first, second)) <= tolerance &&
    abs(dot(first, third)) <= tolerance && abs(dot(second, third)) <= tolerance &&
    abs(dot(cross(first, second), third) - 1.0) <= tolerance;
}
fn hasUsableTSDFRotation(rotation: mat3x3f) -> bool {
  let rows = transpose(rotation);
  return hasUsableTSDFBasis(rows[0], rows[1], rows[2]) &&
    hasUsableTSDFBasis(rotation[0], rotation[1], rotation[2]);
}
`;
