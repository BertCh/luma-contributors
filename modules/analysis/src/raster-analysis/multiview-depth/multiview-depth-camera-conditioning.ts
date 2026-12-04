// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  getTypedArrayName,
  validateCapacity,
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  MULTIVIEW_DEPTH_CAMERA_POSE_WIDTH,
  MULTIVIEW_DEPTH_ID,
  validateMultiviewDepthGrid
} from './multiview-depth-parameters';

export type MultiviewDepthCameraConditioning = {
  /** Row-major [viewCount, 3, 3] zero-skew pinhole intrinsics with integer centers on the processed grid. */
  intrinsics: readonly number[] | Float32Array;
  /** Row-major [viewCount, 3, 4] rigid OpenCV transforms in the caller's model frame. */
  extrinsics: readonly number[] | Float32Array;
  /** Direction of the supplied transform rows. Defaults to world-to-camera. */
  extrinsicDirection?: 'world-to-camera' | 'camera-to-world';
  /** One uint32 per view. Nonzero supplies a camera. A zero entry ignores both matrices. */
  mask?: readonly number[] | Uint32Array;
};

// Allows float32 rounding of calibrated rotations while rejecting scale, shear and reflection.
const ROTATION_TOLERANCE = 1e-4;
const UNCONDITIONED_VIEW = 0xffffffff;

/**
 * Validate calibrated cameras and pack one float32 row per enabled view, in input order.
 * Each row contains center XYZ, quaternion XYZW and vertical then horizontal FOV in radians.
 * For replay, keep the same enabled views as the contributor and write the rows to its
 * caller-owned cameraPoseParameters buffer.
 */
export function packMultiviewDepthCameraPoses(
  conditioning: MultiviewDepthCameraConditioning,
  grid: {width: number; height: number},
  viewCount: number
): Float32Array {
  const id = MULTIVIEW_DEPTH_ID;
  const {width, height} = validateMultiviewDepthGrid(id, grid, viewCount);
  return resolveMultiviewDepthCameraConditioning(id, conditioning, viewCount, width, height).poses;
}

export function resolveMultiviewDepthCameraConditioning(
  id: string,
  conditioning: MultiviewDepthCameraConditioning,
  viewCount: number,
  width: number,
  height: number
) {
  validateRequirement(
    id,
    conditioning !== null && typeof conditioning === 'object',
    'cameraConditioning must supply intrinsics and extrinsics'
  );
  const {
    intrinsics,
    extrinsics,
    extrinsicDirection = 'world-to-camera',
    mask
  } = captureConstructionFields(conditioning, [
    'intrinsics',
    'extrinsics',
    'extrinsicDirection',
    'mask'
  ]);
  validateRequirement(
    id,
    extrinsicDirection === 'world-to-camera' || extrinsicDirection === 'camera-to-world',
    'cameraConditioning.extrinsicDirection must be world-to-camera or camera-to-world'
  );
  validateRequirement(
    id,
    Array.isArray(intrinsics) || getTypedArrayName(intrinsics) === 'Float32Array',
    'cameraConditioning.intrinsics must be a number array or Float32Array'
  );
  validateRequirement(
    id,
    Array.isArray(extrinsics) || getTypedArrayName(extrinsics) === 'Float32Array',
    'cameraConditioning.extrinsics must be a number array or Float32Array'
  );
  validateViewLength(id, 'cameraConditioning.intrinsics', intrinsics, viewCount * 9);
  validateViewLength(id, 'cameraConditioning.extrinsics', extrinsics, viewCount * 12);
  if (mask !== undefined) {
    validateRequirement(
      id,
      Array.isArray(mask) || getTypedArrayName(mask) === 'Uint32Array',
      'cameraConditioning.mask must be a number array or Uint32Array'
    );
    validateViewLength(id, 'cameraConditioning.mask', mask, viewCount);
  }
  const snapshot = {
    intrinsics: Array.from(intrinsics),
    extrinsics: Array.from(extrinsics),
    extrinsicDirection,
    mask: mask === undefined ? undefined : Array.from(mask)
  };
  const poses: number[] = [];
  const slots = Array.from({length: viewCount}, (_, viewIndex) => {
    const keep = snapshot.mask === undefined ? 1 : snapshot.mask[viewIndex];
    validateCapacity(id, `cameraConditioning.mask[${viewIndex}]`, keep, 0, 0xffffffff);
    if (keep === 0) return UNCONDITIONED_VIEW;

    const intrinsicName = `cameraConditioning.intrinsics[${viewIndex}]`;
    const intrinsicStart = viewIndex * 9;
    const intrinsic = snapshot.intrinsics.slice(intrinsicStart, intrinsicStart + 9);
    validateRequirement(
      id,
      intrinsic.every(isFiniteFloat32),
      `${intrinsicName} must contain finite float32 values`
    );
    const [focalLengthX, , , , focalLengthY] = intrinsic;
    validateRequirement(
      id,
      Math.fround(focalLengthX) > 0 && Math.fround(focalLengthY) > 0,
      `${intrinsicName} focal lengths must be positive in float32`
    );
    validateRequirement(
      id,
      intrinsic[1] === 0 &&
        intrinsic[3] === 0 &&
        intrinsic[6] === 0 &&
        intrinsic[7] === 0 &&
        intrinsic[8] === 1,
      `${intrinsicName} must be zero-skew with homogeneous row [0, 0, 1]`
    );

    const extrinsicName = `cameraConditioning.extrinsics[${viewIndex}]`;
    const extrinsicStart = viewIndex * 12;
    const extrinsic = snapshot.extrinsics.slice(extrinsicStart, extrinsicStart + 12);
    validateRequirement(
      id,
      extrinsic.every(isFiniteFloat32),
      `${extrinsicName} must contain finite float32 values`
    );
    const rows = [extrinsic.slice(0, 3), extrinsic.slice(4, 7), extrinsic.slice(8, 11)];
    validateRotation(id, extrinsicName, rows);
    const translation = [extrinsic[3], extrinsic[7], extrinsic[11]];
    // For p_camera = R p_world + t, the inverse is p_world = R^T p_camera - R^T t.
    const inverse = extrinsicDirection === 'world-to-camera';
    const rotation = inverse ? rows.map((_, column) => rows.map(row => row[column])) : rows;
    const center = inverse ? rotation.map(row => -dot(row, translation)) : translation;
    validateRequirement(
      id,
      center.every(isFiniteFloat32),
      `${extrinsicName} camera center must be finite in float32`
    );
    const slot = poses.length / MULTIVIEW_DEPTH_CAMERA_POSE_WIDTH;
    poses.push(
      ...center,
      ...rotationToQuaternion(rotation),
      2 * Math.atan2(height / 2, focalLengthY),
      2 * Math.atan2(width / 2, focalLengthX)
    );
    return slot;
  });
  return {snapshot, poses: Float32Array.from(poses), slots};
}

function isFiniteFloat32(value: number): boolean {
  return Number.isFinite(value) && Number.isFinite(Math.fround(value));
}

function dot(first: number[], second: number[]): number {
  return first[0] * second[0] + first[1] * second[1] + first[2] * second[2];
}

function validateRotation(id: string, name: string, rows: number[][]): void {
  const [first, second, third] = rows;
  const cross = [
    first[1] * second[2] - first[2] * second[1],
    first[2] * second[0] - first[0] * second[2],
    first[0] * second[1] - first[1] * second[0]
  ];
  validateRequirement(
    id,
    rows.every(row => Math.abs(dot(row, row) - 1) <= ROTATION_TOLERANCE) &&
      Math.abs(dot(first, second)) <= ROTATION_TOLERANCE &&
      Math.abs(dot(first, third)) <= ROTATION_TOLERANCE &&
      Math.abs(dot(second, third)) <= ROTATION_TOLERANCE &&
      Math.abs(dot(cross, third) - 1) <= ROTATION_TOLERANCE,
    `${name} rotation must be orthonormal with determinant +1 within ${ROTATION_TOLERANCE}`
  );
}

/** Solve using the largest quaternion component so half turns remain well conditioned. */
function rotationToQuaternion(rows: number[][]): number[] {
  const round = Math.fround;
  const [first, second, third] = rows.map(row => row.map(round));
  // Match the checkpoint encoder's float32 arithmetic and first maximum, including ties
  // introduced by rounding the square roots. The sign at a half turn reaches the pose MLP.
  const magnitudes = [
    round(round(1 + first[0]) + second[1]) + third[2],
    round(round(1 + first[0]) - second[1]) - third[2],
    round(round(1 - first[0]) + second[1]) - third[2],
    round(round(1 - first[0]) - second[1]) + third[2]
  ].map(value => round(Math.sqrt(Math.max(0, round(value)))));
  const largest = magnitudes.indexOf(Math.max(...magnitudes));
  const magnitude = magnitudes[largest];
  const divisor = round(2 * Math.max(magnitude, round(0.1)));
  const component = round(magnitude * magnitude);
  const sumFirstSecond = round(first[1] + second[0]);
  const sumFirstThird = round(first[2] + third[0]);
  const sumSecondThird = round(second[2] + third[1]);
  const differenceFirstSecond = round(second[0] - first[1]);
  const differenceFirstThird = round(first[2] - third[0]);
  const differenceSecondThird = round(third[1] - second[2]);
  const quaternion = [
    [differenceSecondThird, differenceFirstThird, differenceFirstSecond, component],
    [component, sumFirstSecond, sumFirstThird, differenceSecondThird],
    [sumFirstSecond, component, sumSecondThird, differenceFirstThird],
    [sumFirstThird, sumSecondThird, component, differenceFirstSecond]
  ][largest].map(value => round(value / divisor));
  // DA3 expects XYZW with a nonnegative scalar part.
  return quaternion[3] < 0 ? quaternion.map(value => -value) : quaternion;
}
