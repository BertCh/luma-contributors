// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  packGPUPoseRecord,
  transformPosePoint
} from '../../../../modules/analysis/src/analysis-core/contracts/camera-geometry';
import {validateRequirement} from '../../../../modules/analysis/src/analysis-core/index';
import type {
  MolmoBox3D,
  SpatialVector3
} from '../../../../modules/analysis/src/gpu-spatial-analysis/spatial-perception-query/index';
import {
  getGPUObjectBoxAxes,
  GPU_OBJECT_BOX_RECORD_LAYOUT,
  GPU_OBJECT_BOX_STATUS
} from '../../../../modules/analysis/src/pointcloud-analysis/object-boxes-3d/index';
import {
  OBJECT_BOX_YAW_MAXIMUM,
  OBJECT_BOX_YAW_MINIMUM
} from '../../../../modules/analysis/src/pointcloud-analysis/object-boxes-3d/object-box-record';
import {MAXIMUM_PERCEPTION_BOX_HORIZONTAL_ASPECT_RATIO} from '../../../../modules/analysis/src/raster-analysis/perception-metrics/index';

const ID = 'ap3d-box-adapter';
// Allow rounding in rotation matrices and binary32 up vectors. AP3D represents yaw only.
export const AP3D_MAXIMUM_TILT_RADIANS = 1e-4;
const MAXIMUM_ROTATION_ERROR = 1e-5;

/** A common metric frame expressed as an origin and orthonormal axes in one camera. */
export type AP3DGravityFrame = {
  readonly origin: SpatialVector3;
  readonly horizontalX: SpatialVector3;
  readonly horizontalY: SpatialVector3;
  readonly up: SpatialVector3;
};

/** The resident comparison's frame input. Both routes share the physical CPU frame. */
export type AP3DScoringRoute = 'cameraToGravity' | 'parameters';

/** One row of each GPUPerceptionBoxRows geometry view, rounded to binary32. */
export type AP3DBox = {
  readonly centerYaw: readonly [number, number, number, number];
  readonly size: SpatialVector3;
};

export type AP3DBoxAdaptation =
  | {readonly status: 'usable'; readonly box: AP3DBox}
  | {readonly status: 'unusableFit' | 'missingCenter' | 'invalidGeometry' | 'unsupportedTilt'};

function dot(left: SpatialVector3, right: SpatialVector3): number {
  return left[0] * right[0] + left[1] * right[1] + left[2] * right[2];
}

function cross(left: SpatialVector3, right: SpatialVector3): SpatialVector3 {
  return [
    left[1] * right[2] - left[2] * right[1],
    left[2] * right[0] - left[0] * right[2],
    left[0] * right[1] - left[1] * right[0]
  ];
}

function normalize(direction: SpatialVector3): SpatialVector3 | undefined {
  const length = Math.hypot(...direction);
  if (!(length > 0 && Number.isFinite(length))) return undefined;
  return [direction[0] / length, direction[1] / length, direction[2] / length];
}

function projectHorizontal(
  direction: SpatialVector3,
  up: SpatialVector3
): SpatialVector3 | undefined {
  const perpendicular = cross(up, direction);
  return normalize(cross(perpendicular, up));
}

/**
 * Use the same frame for both sources in one camera. Across cameras, supply that
 * scene frame's origin, +Z direction and +X direction expressed in each camera.
 */
export function createAP3DGravityFrame(
  cameraUp: SpatialVector3,
  origin: SpatialVector3 = [0, 0, 0],
  cameraHorizontalX?: SpatialVector3
): AP3DGravityFrame {
  const up = normalize(cameraUp);
  validateRequirement(ID, up !== undefined, 'cameraUp must be a finite nonzero direction');
  validateRequirement(ID, origin.every(Number.isFinite), 'origin must be finite');
  const reference =
    cameraHorizontalX === undefined ? getGPUObjectBoxAxes(up)[0] : normalize(cameraHorizontalX);
  validateRequirement(
    ID,
    reference !== undefined && Math.abs(dot(reference, up)) < 1 - 1e-10,
    'cameraHorizontalX must be finite, nonzero and nonparallel to cameraUp'
  );
  const horizontalX = projectHorizontal(reference, up);
  validateRequirement(
    ID,
    horizontalX !== undefined,
    'cameraHorizontalX must have a horizontal projection'
  );
  return {origin: [...origin], horizontalX, horizontalY: cross(up, horizontalX), up};
}

function getCameraToGravity(frame: AP3DGravityFrame): readonly number[] {
  const {horizontalX, horizontalY, up, origin} = frame;
  return [
    ...horizontalX,
    -dot(horizontalX, origin),
    ...horizontalY,
    -dot(horizontalY, origin),
    ...up,
    -dot(up, origin)
  ];
}

/** Camera to scoring frame. Use the shared row-major pose record on the GPU. */
export function packAP3DCameraToGravity(frame: AP3DGravityFrame): Float32Array {
  return packGPUPoseRecord(getCameraToGravity(frame), ID);
}

function adaptBox(
  center: SpatialVector3,
  heading: SpatialVector3,
  vertical: SpatialVector3,
  size: SpatialVector3,
  frame: AP3DGravityFrame
): AP3DBoxAdaptation {
  const tilt = Math.hypot(dot(vertical, frame.horizontalX), dot(vertical, frame.horizontalY));
  if (tilt > Math.sin(AP3D_MAXIMUM_TILT_RADIANS)) return {status: 'unsupportedTilt'};
  // Compute physical scoring coordinates before rounding the output row to binary32.
  const gravityCenter = transformPosePoint(getCameraToGravity(frame), center);
  const yaw = Math.atan2(dot(heading, frame.horizontalY), dot(heading, frame.horizontalX));
  const centerYaw = [
    Math.fround(gravityCenter[0]),
    Math.fround(gravityCenter[1]),
    Math.fround(gravityCenter[2]),
    Math.fround(yaw)
  ] as const;
  const extents: SpatialVector3 = [
    Math.fround(size[0]),
    Math.fround(size[2]),
    Math.fround(size[1])
  ];
  if (
    !centerYaw.every(Number.isFinite) ||
    !extents.every(value => value > 0 && Number.isFinite(value)) ||
    Math.max(extents[0], extents[1]) >
      Math.min(extents[0], extents[1]) * MAXIMUM_PERCEPTION_BOX_HORIZONTAL_ASPECT_RATIO
  )
    return {status: 'invalidGeometry'};
  return {status: 'usable', box: {centerYaw, size: extents}};
}

/** Adapt one packed v1 fitter row. The uint32 view can itself be a subview. */
export function adaptObjectBoxForAP3D(
  records: Uint32Array,
  rowIndex: number,
  frame: AP3DGravityFrame,
  _route: AP3DScoringRoute = 'cameraToGravity'
): AP3DBoxAdaptation {
  const layout = GPU_OBJECT_BOX_RECORD_LAYOUT;
  validateRequirement(
    ID,
    records.length % layout.strideWords === 0,
    'records must contain whole v1 rows'
  );
  validateRequirement(
    ID,
    Number.isSafeInteger(rowIndex) &&
      rowIndex >= 0 &&
      rowIndex < records.length / layout.strideWords,
    'rowIndex must identify a packed v1 row'
  );
  const offset = rowIndex * layout.strideWords;
  const status = records[offset + layout.status];
  if (status !== GPU_OBJECT_BOX_STATUS.ok && status !== GPU_OBJECT_BOX_STATUS.partial) {
    return {status: 'unusableFit'};
  }
  const values = new Float32Array(
    records.buffer,
    records.byteOffset + rowIndex * layout.strideBytes,
    layout.strideWords
  );
  const recordedUp = readVector(values, layout.up);
  const yaw = values[layout.yaw];
  const confidence = values[layout.confidence];
  if (
    !recordedUp.every(Number.isFinite) ||
    !recordedUp.some(value => value !== 0) ||
    !(
      yaw >= Math.fround(OBJECT_BOX_YAW_MINIMUM) &&
      yaw <= OBJECT_BOX_YAW_MAXIMUM &&
      confidence >= 0 &&
      confidence <= 1
    )
  ) {
    return {status: 'invalidGeometry'};
  }
  const [heading, up] = getGPUObjectBoxAxes(recordedUp, yaw);
  return adaptBox(
    readVector(values, layout.center),
    heading,
    up,
    readVector(values, layout.size),
    frame
  );
}

function readVector(values: Float32Array, offset: number): SpatialVector3 {
  return [values[offset], values[offset + 1], values[offset + 2]];
}

/** Adapt one SP-QUERY-01-validated Molmo 3D box in the supplied camera's frame. */
export function adaptMolmoBoxForAP3D(
  box: MolmoBox3D,
  frame: AP3DGravityFrame,
  _route: AP3DScoringRoute = 'cameraToGravity'
): AP3DBoxAdaptation {
  const center = box.center === undefined ? box.camera_center : box.center;
  if (center == null) return {status: 'missingCenter'};

  // Molmo stores a row-major local-to-camera rotation. The columns are width, height and length.
  const [firstRow, secondRow, thirdRow] = box.rotation;
  const heading: SpatialVector3 = [firstRow[0], secondRow[0], thirdRow[0]];
  const vertical: SpatialVector3 = [firstRow[1], secondRow[1], thirdRow[1]];
  const across: SpatialVector3 = [firstRow[2], secondRow[2], thirdRow[2]];
  const rotationErrors = [
    dot(heading, heading) - 1,
    dot(vertical, vertical) - 1,
    dot(across, across) - 1,
    dot(heading, vertical),
    dot(heading, across),
    dot(vertical, across),
    dot(cross(heading, vertical), across) - 1
  ];
  if (!rotationErrors.every(value => Math.abs(value) <= MAXIMUM_ROTATION_ERROR)) {
    return {status: 'invalidGeometry'};
  }
  return adaptBox(center, heading, vertical, box.size, frame);
}
