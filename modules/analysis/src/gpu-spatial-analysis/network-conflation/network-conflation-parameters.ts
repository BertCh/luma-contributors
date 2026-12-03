// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';

export const NETWORK_CONFLATION_OPERATION = 'GPULinearNetworkConflation';
export const NETWORK_CONFLATION_ID = 'linear-network-conflation';
export const NETWORK_CONFLATION_PARAMETER_COUNT = 3;
// Keep squared segment deltas and total line lengths below overflow at the row cap.
export const NETWORK_CONFLATION_MAXIMUM_COORDINATE = 2 ** 50;
// One axis delta of this size guarantees a normal float32 squared length.
export const NETWORK_CONFLATION_MINIMUM_SEGMENT_AXIS_DELTA = 2 ** -63;
const MINIMUM_NORMAL_FLOAT32 = 2 ** -126;
const MAXIMUM_DIRECTION_ANGLE = Math.PI / 2;

/** Per-frame linear network conflation options in the planar coordinate frame and in radians. */
export type GPULinearNetworkConflationParameters = {
  /** Maximum perpendicular distance. Zero allows coincident projections only. */
  bufferDistance: number;
  /** Strict maximum angle in radians, in (0, pi/2). Defaults to pi/4. */
  maximumDirectionAngle?: number;
  /** Compare undirected orientations, treating a reversed segment as aligned. Defaults to false. */
  ignoreDirection?: boolean;
};

/** Pack three float32 words for a caller-owned GPUParameterBuffer. */
export function getGPULinearNetworkConflationParameterValues(
  parameters: GPULinearNetworkConflationParameters
): Float32Array {
  const {bufferDistance, maximumDirectionAngle = Math.PI / 4, ignoreDirection = false} = parameters;
  validateFiniteNumber(
    NETWORK_CONFLATION_ID,
    'bufferDistance',
    bufferDistance,
    0,
    NETWORK_CONFLATION_MAXIMUM_COORDINATE
  );
  validateRequirement(
    NETWORK_CONFLATION_ID,
    bufferDistance >= 0,
    'bufferDistance must be nonnegative before float32 conversion'
  );
  const directionTangent =
    typeof maximumDirectionAngle === 'number' ? Math.fround(Math.tan(maximumDirectionAngle)) : NaN;
  validateRequirement(
    NETWORK_CONFLATION_ID,
    directionTangent >= MINIMUM_NORMAL_FLOAT32 &&
      maximumDirectionAngle > 0 &&
      maximumDirectionAngle < MAXIMUM_DIRECTION_ANGLE,
    'maximumDirectionAngle must be in (0, pi/2) radians with a normal float32 tangent'
  );
  validateRequirement(
    NETWORK_CONFLATION_ID,
    typeof ignoreDirection === 'boolean',
    'ignoreDirection must be a boolean'
  );
  return new Float32Array([
    bufferDistance === 0 ? 0 : bufferDistance,
    directionTangent,
    Number(ignoreDirection)
  ]);
}

export const NETWORK_CONFLATION_PARAMETER_WGSL = /* wgsl */ `
const MAXIMUM_COORDINATE: f32 = ${NETWORK_CONFLATION_MAXIMUM_COORDINATE}.0;
${IS_FINITE_VALUE_WGSL}
fn validConflationParameters() -> bool {
  let distanceLimit = parameters[parametersOffset];
  let directionTangent = parameters[parametersOffset + 1u];
  let ignoreDirection = parameters[parametersOffset + 2u];
  return isFiniteValue(distanceLimit) && isFiniteValue(directionTangent) &&
    isFiniteValue(ignoreDirection) && distanceLimit >= 0.0 && distanceLimit <= MAXIMUM_COORDINATE &&
    directionTangent >= ${MINIMUM_NORMAL_FLOAT32} && directionTangent <= 3.4028234e38 &&
    (ignoreDirection == 0.0 || ignoreDirection == 1.0);
}
`;
