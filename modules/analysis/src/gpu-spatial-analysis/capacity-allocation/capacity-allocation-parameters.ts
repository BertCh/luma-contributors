// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateFiniteNumber,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const CAPACITY_ALLOCATION_ID = 'capacity-constrained-allocation';

/** Bounds exhaustive power-distance scoring and the dense facility status pass. */
export const GPU_CAPACITY_ALLOCATION_MAXIMUM_FACILITY_COUNT = 64;
/** Bounds each round's demand scoring and grouped-reduction scratch. */
export const GPU_CAPACITY_ALLOCATION_MAXIMUM_POINT_COUNT = 262144;
/** Bounds the number of unrolled gradient updates. */
export const GPU_CAPACITY_ALLOCATION_MAXIMUM_ITERATIONS = 128;
export const CAPACITY_ALLOCATION_PARAMETER_LENGTH = 2;
export const CAPACITY_ALLOCATION_MINIMUM_NORMAL = 2 ** -126;
/** Keeps squared point-site differences and accumulated weight updates in float32 range. */
export const CAPACITY_ALLOCATION_MAXIMUM_COORDINATE = 2 ** 50;
export const CAPACITY_ALLOCATION_MAXIMUM_STEP_SIZE = 2 ** 100;
/** Keeps even the sum of all maximum-size demand contributions finite in float32. */
export const CAPACITY_ALLOCATION_MAXIMUM_MASS = 2 ** 100;

/**
 * Packs the two float32 rows for a caller-owned GPUParameterBuffer.
 * stepSize is the first update's scale in squared native coordinate units. A squared
 * length representative of the study region is a starting value. relativeTolerance
 * is the stopping threshold on maximum relative error among positive-capacity sites.
 */
export function getGPUCapacityConstrainedAllocationParameterValues(
  stepSize: number,
  relativeTolerance = 1e-3,
  target = new Float32Array(CAPACITY_ALLOCATION_PARAMETER_LENGTH)
): Float32Array {
  validateFiniteNumber(
    CAPACITY_ALLOCATION_ID,
    'stepSize',
    stepSize,
    CAPACITY_ALLOCATION_MINIMUM_NORMAL,
    CAPACITY_ALLOCATION_MAXIMUM_STEP_SIZE
  );
  validateFiniteNumber(CAPACITY_ALLOCATION_ID, 'relativeTolerance', relativeTolerance, 0, 1);
  validateViewLength(
    CAPACITY_ALLOCATION_ID,
    'target',
    target,
    CAPACITY_ALLOCATION_PARAMETER_LENGTH
  );
  target[0] = stepSize;
  target[1] = relativeTolerance;
  return target;
}
