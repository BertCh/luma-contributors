// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {SEGMENT_WORKGROUP_SIZE} from '../../analysis-core/kernels/sorted-segment-sums';

export const ABSOLUTE_POSE_CONSENSUS_ID = 'absolute-pose-consensus';
export const ABSOLUTE_POSE_TRANSFORM_LENGTH = 13;
export const ABSOLUTE_POSE_PARAMETER_LENGTH = 11;
export const ABSOLUTE_POSE_WORKGROUP_SIZE = 64;
// The largest linear index must fit the graph's uint32 invocation space.
export const MAXIMUM_ABSOLUTE_POSE_INVOCATION_COUNT = 0xffffffff;
export const POSE_STATISTIC_COUNT = 35;
// Reserve rounding headroom for the fixed-order tree of up to 32 floating-point additions.
export const MAXIMUM_ABSOLUTE_POSE_TOTAL_COST = Math.fround(3.4028234663852886e38 * (1 - 2 ** -18));
// The covariance or Jacobian statistics dispatch must fit uint32 linear indexing.
const MAXIMUM_STATISTIC_TILE_COUNT = Math.floor(
  MAXIMUM_ABSOLUTE_POSE_INVOCATION_COUNT / (SEGMENT_WORKGROUP_SIZE * POSE_STATISTIC_COUNT)
);
export const MAXIMUM_ABSOLUTE_POSE_CORRESPONDENCE_COUNT =
  MAXIMUM_STATISTIC_TILE_COUNT * SEGMENT_WORKGROUP_SIZE;
export const DEFAULT_ABSOLUTE_POSE_HYPOTHESIS_BATCH_SIZE = 256;
// Each complete refinement round adds commands. The command-node limit further bounds the total.
export const DEFAULT_ABSOLUTE_POSE_ITERATIONS = 24;

export type GPUAbsolutePoseConsensusMode = 'p3p' | 'dlt' | 'rigid';

export type GPUAbsolutePoseConsensusParameters = {
  /** Pixels for cameras. Native coordinate units for rigid registration. */
  inlierThreshold: number;
  /** Row count for the threshold bound. Omit to pack for any supported row count. */
  correspondenceCount?: number;
  /** Counter stream key. */
  seed?: number;
  /** Counter stream scenario key. Assign distinct scenarios to independent uses. */
  scenario?: number;
  /** Relative objective and absolute step tolerance for refinement. Default 1e-5. */
  tolerance?: number;
  /** OpenCV pixel intrinsics. Required for P3P and DLT. DLT fits one common focal multiplier. */
  camera?: {
    focalLengthX: number;
    focalLengthY: number;
    principalPointX: number;
    principalPointY: number;
  };
  /** Inclusive bounds on the DLT focal multiplier, also enforced during LM. Default [0.2, 5]. */
  focalScaleRange?: readonly [number, number];
};

/** Largest accepted float32 threshold for a frame with this many correspondences. */
export function getGPUAbsolutePoseConsensusMaximumInlierThreshold(
  correspondenceCount: number
): number {
  validateCapacity(
    ABSOLUTE_POSE_CONSENSUS_ID,
    'correspondenceCount',
    correspondenceCount,
    1,
    MAXIMUM_ABSOLUTE_POSE_CORRESPONDENCE_COUNT
  );
  const threshold = Float32Array.of(
    Math.min(2 ** 63, Math.sqrt(MAXIMUM_ABSOLUTE_POSE_TOTAL_COST / correspondenceCount))
  );
  const bits = new Uint32Array(threshold.buffer);
  const inRange = () =>
    threshold[0] <= 2 ** 63 &&
    Math.fround(Math.fround(threshold[0] ** 2) * Math.fround(correspondenceCount)) <=
      MAXIMUM_ABSOLUTE_POSE_TOTAL_COST;
  // Round outward to the last accepted float32 word, including intermediate rounding.
  if (inRange()) {
    do {
      bits[0]++;
    } while (inRange());
  }
  while (!inRange()) {
    bits[0]--;
  }
  return threshold[0];
}

/** Packs uint32 parameter words for upload to the caller's parameter view. */
export function getGPUAbsolutePoseConsensusParameterValues(
  mode: GPUAbsolutePoseConsensusMode,
  parameters: GPUAbsolutePoseConsensusParameters,
  target = new Uint32Array(ABSOLUTE_POSE_PARAMETER_LENGTH)
): Uint32Array {
  const id = ABSOLUTE_POSE_CONSENSUS_ID;
  validateAbsolutePoseMode(id, mode);
  const {inlierThreshold, seed = 0, scenario = 0, tolerance = 1e-5, camera} = parameters;
  const [minimumFocalScale, maximumFocalScale] = parameters.focalScaleRange ?? [0.2, 5];
  validateCapacity(id, 'seed', seed, 0, 0xffffffff);
  validateCapacity(id, 'scenario', scenario, 0, 0xffffffff);
  validateFiniteNumber(id, 'tolerance', tolerance, 2 ** -126, 1);
  // Both the threshold square and the final Cauchy scale square must be normal float32.
  const maximumThreshold = getGPUAbsolutePoseConsensusMaximumInlierThreshold(
    parameters.correspondenceCount ?? MAXIMUM_ABSOLUTE_POSE_CORRESPONDENCE_COUNT
  );
  validateFiniteNumber(id, 'inlierThreshold', inlierThreshold, 2 ** -62, maximumThreshold);
  validateRequirement(
    id,
    mode === 'rigid' || camera != null,
    'camera must supply pixel intrinsics in p3p or dlt mode'
  );
  const {focalLengthX, focalLengthY, principalPointX, principalPointY} = camera ?? {
    focalLengthX: 1,
    focalLengthY: 1,
    principalPointX: 0,
    principalPointY: 0
  };
  validateFiniteNumber(id, 'camera.focalLengthX', focalLengthX, 2 ** -126, 2 ** 127);
  validateFiniteNumber(id, 'camera.focalLengthY', focalLengthY, 2 ** -126, 2 ** 127);
  validateFiniteNumber(id, 'camera.principalPointX', principalPointX, -(2 ** 127), 2 ** 127);
  validateFiniteNumber(id, 'camera.principalPointY', principalPointY, -(2 ** 127), 2 ** 127);
  validateFiniteNumber(id, 'focalScaleRange[0]', minimumFocalScale, 2 ** -126, 2 ** 127);
  validateFiniteNumber(id, 'focalScaleRange[1]', maximumFocalScale, 2 ** -126, 2 ** 127);
  validateRequirement(
    id,
    minimumFocalScale <= maximumFocalScale,
    'focalScaleRange must be ordered [minimum, maximum]'
  );
  validateRequirement(
    id,
    target.length >= ABSOLUTE_POSE_PARAMETER_LENGTH,
    `target.length must be at least ${ABSOLUTE_POSE_PARAMETER_LENGTH}`
  );
  const words = new Float32Array([
    inlierThreshold,
    tolerance,
    focalLengthX,
    focalLengthY,
    principalPointX,
    principalPointY,
    minimumFocalScale,
    maximumFocalScale,
    0,
    0,
    0
  ]);
  target.set(new Uint32Array(words.buffer));
  target[8] = seed;
  target[9] = scenario;
  // A tag detects parameters uploaded for a different mode.
  target[10] = getAbsolutePoseModeCode(mode);
  return target;
}

export function validateAbsolutePoseMode(id: string, mode: GPUAbsolutePoseConsensusMode): void {
  validateRequirement(
    id,
    mode === 'p3p' || mode === 'dlt' || mode === 'rigid',
    'mode must be p3p, dlt or rigid'
  );
}

export function getAbsolutePoseModeCode(mode: GPUAbsolutePoseConsensusMode): number {
  return mode === 'p3p' ? 1 : mode === 'dlt' ? 2 : 3;
}

export function getPoseLocalIterationBudget(maximumIterations: number): number {
  return maximumIterations === 1 ? 1 : Math.floor(maximumIterations / 2);
}
