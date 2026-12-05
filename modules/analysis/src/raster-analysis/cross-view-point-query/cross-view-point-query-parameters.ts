// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_PINHOLE_RECORD_LAYOUT,
  GPU_POSE_RECORD_LAYOUT,
  packGPUPinholeRecord,
  type GPUPinholeIntrinsics
} from '../../analysis-core/contracts/camera-geometry';
import {
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const CROSS_VIEW_POINT_QUERY_ID = 'cross-view-point-query';
export const CROSS_VIEW_DEPTH_TOLERANCE_WORD = 2 * GPU_PINHOLE_RECORD_LAYOUT.wordCount;
export const CROSS_VIEW_POINT_QUERY_PARAMETER_LENGTH = CROSS_VIEW_DEPTH_TOLERANCE_WORD + 1;
export const CROSS_VIEW_POINT_QUERY_CALIBRATION_LENGTH =
  1 + CROSS_VIEW_POINT_QUERY_PARAMETER_LENGTH + GPU_POSE_RECORD_LAYOUT.wordCount;

// Keep each packed depth or validity plane at most 64 MiB with exact pixel-centre indices.
export const MAXIMUM_CROSS_VIEW_IMAGE_AXIS = 4096;
// Keep packed query and result bindings at most 12 MiB each.
export const MAXIMUM_CROSS_VIEW_QUERY_COUNT = 2 ** 20;

// Together these leave float32 headroom for axial lift, rotation and focal multiplication.
export const MINIMUM_CROSS_VIEW_FOCAL_LENGTH = 2 ** -16;
export const MAXIMUM_CROSS_VIEW_INTRINSIC_MAGNITUDE = 2 ** 24;
export const MAXIMUM_CROSS_VIEW_METRIC_MAGNITUDE = 2 ** 60;
// Keep projection division in the normal float32 range and leave headroom to add the principal point.
export const MINIMUM_CROSS_VIEW_PROJECTION_DEPTH = 2 ** -126;
export const MAXIMUM_CROSS_VIEW_PROJECTED_OFFSET = 2 ** 127;
// Norm floor on the cross product of baseline and ray after each is scaled to unit max norm.
export const MINIMUM_CROSS_VIEW_EPIPOLAR_NORMAL = 1e-6;

export const CROSS_VIEW_STATUS_FIELDS = ['complete', 'approximation'] as const;

/** Mutually exclusive per-query codes in output.rowStatus. */
export const GPU_CROSS_VIEW_POINT_QUERY_ROW_STATUS = Object.freeze({
  /** Usable depth was unavailable at the queried A pixel or projected B pixel. */
  unavailable: 0,
  /** The projected point lies in front of, or within tolerance of, the sampled B surface. */
  visible: 1,
  /** The projected point lies behind the sampled B surface by more than the tolerance. */
  hidden: 2,
  /** The A query or finite B projection is outside its image, or the B point has Z <= 0. */
  outsideImage: 3,
  /** A finite in-image prediction in B, with no B depth band supplied. */
  predicted: 4,
  /** Rejected frame calibration, nonfinite query pixel or unrepresentable B projection. */
  invalidInput: 5
} as const);

/** Zero-skew pinhole calibration in integer pixel-centre coordinates. */
export type GPUCrossViewPointQueryIntrinsics = GPUPinholeIntrinsics;

export type GPUCrossViewPointQueryParameters = {
  first: GPUCrossViewPointQueryIntrinsics;
  second: GPUCrossViewPointQueryIntrinsics;
  /** Allowed excess axial Z as a fraction of measured B depth, in [0, 1]. Defaults to 0.02. */
  relativeDepthTolerance?: number;
};

/** Packs first intrinsics, second intrinsics and tolerance for a caller-owned GPUParameterBuffer. */
export function getGPUCrossViewPointQueryParameterValues(
  parameters: GPUCrossViewPointQueryParameters
): Float32Array {
  const values = new Float32Array(CROSS_VIEW_POINT_QUERY_PARAMETER_LENGTH);
  const layout = GPU_PINHOLE_RECORD_LAYOUT;
  const fields = ['fx', 'fy', 'cx', 'cy'] as const;
  for (const [cameraIndex, camera] of (['first', 'second'] as const).entries()) {
    const intrinsics = parameters?.[camera];
    validateRequirement(
      CROSS_VIEW_POINT_QUERY_ID,
      typeof intrinsics === 'object' && intrinsics !== null,
      `parameters.${camera} must supply a pinhole record with fx, fy, cx and cy`
    );
    const record = packGPUPinholeRecord(
      intrinsics,
      `${CROSS_VIEW_POINT_QUERY_ID} parameters.${camera}`
    );
    for (const field of fields) {
      validateFiniteNumber(
        CROSS_VIEW_POINT_QUERY_ID,
        `parameters.${camera}.${field}`,
        record[layout[field]],
        field === 'fx' || field === 'fy'
          ? MINIMUM_CROSS_VIEW_FOCAL_LENGTH
          : -MAXIMUM_CROSS_VIEW_INTRINSIC_MAGNITUDE,
        MAXIMUM_CROSS_VIEW_INTRINSIC_MAGNITUDE
      );
    }
    values.set(record, cameraIndex * layout.wordCount);
  }
  const {relativeDepthTolerance = 0.02} = parameters;
  validateFiniteNumber(
    CROSS_VIEW_POINT_QUERY_ID,
    'parameters.relativeDepthTolerance',
    relativeDepthTolerance,
    0,
    1
  );
  values[CROSS_VIEW_DEPTH_TOLERANCE_WORD] = relativeDepthTolerance;
  return values;
}
