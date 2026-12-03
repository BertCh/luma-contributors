// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUApproximationStatusPort,
  GPUIterationStatusPort
} from '../../analysis-core/contracts/status';
import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getHierarchicalMaximumFoldSize,
  validateHierarchicalMaximumFoldFraction
} from './spatial-block-design-parameters';

/** Caller-owned uint32 scalar results for the range search. */
export type GPUSpatialBlockRangeSearchStatus = GPUIterationStatusPort & GPUApproximationStatusPort;

/** The fitted variogram informs the bounds, which are in native planar distance units. */
export type GPUSpatialBlockRangeSearchOptions = {
  minimumRange: number;
  maximumRange: number;
  /** Target nominal gap between sampled ranges. Defaults to one thirty-second of the span. */
  rangeTolerance?: number;
  /** Range evaluations, including both endpoints for a nonzero span. Default 33. */
  maximumIterations?: number;
};

/** Bounds the reference-tier square block census and candidate nearest-neighbor scan. */
const MAXIMUM_RANGE_ROW_COUNT = 64;
/** Bounds the reference-tier fold load table. */
const MAXIMUM_RANGE_FOLD_COUNT = 16;
/** Bounds the exact conditional KS calculation and the pooled ECDF walk. */
export const MAXIMUM_RANGE_PREDICTION_ROW_COUNT = 256;
/** Five complete bisection levels by default; the hard cap permits seven. */
const DEFAULT_RANGE_ITERATION_COUNT = 33;
const MAXIMUM_RANGE_ITERATION_COUNT = 129;
/** The packed iteration diagnostic must remain an exact float32 integer. */
const MAXIMUM_CPU_RANGE_ITERATION_COUNT = 2 ** 24;
/** Keeps range, default spacing and inverse range well within normal float32 arithmetic. */
export const MINIMUM_BLOCK_RANGE = 2 ** -100;
/** Consistent with the native-planar distance bound of the spatial validation family. */
export const MAXIMUM_BLOCK_RANGE = Math.fround(1e18);
/** Float32 represents every integer cell ordinal strictly below this bound. */
export const RANGE_CELL_ORDINAL_LIMIT = 2 ** 24;
/** The KS fallback includes equality at the exact threshold 1/20. */
export const RANGE_KS_TAIL_DENOMINATOR = 20;

export const RANGE_DIAGNOSTIC_LENGTH = 6;
export const GPU_SPATIAL_BLOCK_RANGE_PARAMETER_LENGTH = 5;
export const RANGE_SEARCH_STATUS_FIELDS = [
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'approximation'
] as const;
export const RANGE_STATE_WORD = {
  outcome: 0,
  iterationCount: 1,
  objective: 2,
  range: 3,
  ksStatistic: 4,
  ksPValue: 5,
  converged: 6,
  iterationLimitReached: 7,
  approximation: 8
} as const;
export const RANGE_STATE_LENGTH = 9;

export function validateSpatialBlockRangeSearch(
  id: string,
  options: GPUSpatialBlockRangeSearchOptions | undefined,
  rowCount: number,
  foldCount: number,
  maximumFoldFraction: number | undefined,
  hasCandidates: boolean,
  candidateCount: number | undefined
): void {
  validateRequirement(
    id,
    !hasCandidates && candidateCount === undefined,
    'design.candidates and design.candidateCount must be omitted with design.candidateMethod continuous-range'
  );
  validateCapacity(id, 'design rows', rowCount, 2);
  validateCapacity(id, 'foldCount', foldCount, 2, rowCount);
  validateHierarchicalMaximumFoldFraction(id, foldCount, maximumFoldFraction);
  validateRequirement(
    id,
    Boolean(options),
    'design.rangeSearch must supply minimumRange and maximumRange with design.candidateMethod continuous-range'
  );
  validateSpatialBlockRangeBounds(id, options!);
  validateCapacity(
    id,
    'design.rangeSearch.maximumIterations',
    options!.maximumIterations ?? DEFAULT_RANGE_ITERATION_COUNT,
    2,
    MAXIMUM_CPU_RANGE_ITERATION_COUNT
  );
}

function validateSpatialBlockRangeBounds(
  id: string,
  {minimumRange, maximumRange, rangeTolerance}: GPUSpatialBlockRangeSearchOptions
): void {
  validateFiniteNumber(
    id,
    'design.rangeSearch.minimumRange',
    minimumRange,
    MINIMUM_BLOCK_RANGE,
    MAXIMUM_BLOCK_RANGE
  );
  validateFiniteNumber(
    id,
    'design.rangeSearch.maximumRange',
    maximumRange,
    MINIMUM_BLOCK_RANGE,
    MAXIMUM_BLOCK_RANGE
  );
  validateRequirement(
    id,
    maximumRange >= minimumRange,
    'design.rangeSearch.maximumRange must be greater than or equal to design.rangeSearch.minimumRange'
  );
  if (rangeTolerance !== undefined) {
    validateFiniteNumber(
      id,
      'design.rangeSearch.rangeTolerance',
      rangeTolerance,
      MINIMUM_BLOCK_RANGE,
      MAXIMUM_BLOCK_RANGE
    );
  }
}

export function validateGPUSpatialBlockRangeCapacity(
  id: string,
  rowCount: number,
  foldCount: number,
  maximumIterations: number | undefined
): void {
  validateCapacity(id, 'design rows', rowCount, 2, MAXIMUM_RANGE_ROW_COUNT);
  validateCapacity(id, 'foldCount', foldCount, 2, Math.min(rowCount, MAXIMUM_RANGE_FOLD_COUNT));
  validateCapacity(
    id,
    'design.rangeSearch.maximumIterations',
    maximumIterations ?? DEFAULT_RANGE_ITERATION_COUNT,
    2,
    MAXIMUM_RANGE_ITERATION_COUNT
  );
}

export function getSpatialBlockRangeSearchParameters(
  options: GPUSpatialBlockRangeSearchOptions,
  rowCount: number,
  seed: number,
  maximumFoldFraction?: number
) {
  const minimumRange = Math.fround(options.minimumRange);
  const maximumRange = Math.fround(options.maximumRange);
  const rangeTolerance = Math.fround(
    options.rangeTolerance ??
      Math.max(MINIMUM_BLOCK_RANGE, Math.fround(maximumRange - minimumRange) / 32)
  );
  return {
    minimumRange,
    maximumRange,
    rangeTolerance,
    seed,
    maximumFoldSize: getHierarchicalMaximumFoldSize(rowCount, maximumFoldFraction),
    maximumIterations: options.maximumIterations ?? DEFAULT_RANGE_ITERATION_COUNT
  };
}

export type SpatialBlockRangeSearchParameters = ReturnType<
  typeof getSpatialBlockRangeSearchParameters
>;

/** WGSL reads three float32 bit patterns, a uint32 seed and a uint32 maximum fold size. */
export function getSpatialBlockRangeParameterValues(
  parameters: SpatialBlockRangeSearchParameters
): Uint32Array {
  const values = new Uint32Array(GPU_SPATIAL_BLOCK_RANGE_PARAMETER_LENGTH);
  new Float32Array(values.buffer, 0, 3).set([
    parameters.minimumRange,
    parameters.maximumRange,
    parameters.rangeTolerance
  ]);
  values[3] = parameters.seed;
  values[4] = parameters.maximumFoldSize;
  return values;
}

/** Pack the five per-frame words for a continuous-range design's `parameters` port. */
export function getGPUSpatialBlockRangeParameterValues(
  options: GPUSpatialBlockRangeSearchOptions,
  rowCount: number,
  seed = 0,
  maximumFoldFraction?: number
): Uint32Array {
  const id = 'getGPUSpatialBlockRangeParameterValues';
  validateCapacity(id, 'rowCount', rowCount, 2);
  validateCapacity(id, 'seed', seed, 0);
  validateSpatialBlockRangeBounds(id, options);
  const settings = getSpatialBlockRangeSearchParameters(
    options,
    rowCount,
    seed,
    maximumFoldFraction
  );
  validateCapacity(
    id,
    'maximumFoldFraction times rowCount (floored)',
    settings.maximumFoldSize,
    1,
    rowCount - 1
  );
  return getSpatialBlockRangeParameterValues(settings);
}

/** Decode a caller-provided frame. An out-of-range word invalidates the frame. */
export function decodeSpatialBlockRangeParameters(
  values: Uint32Array,
  rowCount: number,
  maximumIterations: number
): SpatialBlockRangeSearchParameters | undefined {
  const [minimumRange, maximumRange, rangeTolerance] = new Float32Array(
    values.buffer,
    values.byteOffset,
    3
  );
  const maximumFoldSize = values[4];
  const valid =
    [minimumRange, maximumRange, rangeTolerance].every(
      value => value >= MINIMUM_BLOCK_RANGE && value <= MAXIMUM_BLOCK_RANGE
    ) &&
    minimumRange <= maximumRange &&
    maximumFoldSize >= 1 &&
    maximumFoldSize < rowCount;
  return valid
    ? {
        minimumRange,
        maximumRange,
        rangeTolerance,
        seed: values[3],
        maximumFoldSize,
        maximumIterations
      }
    : undefined;
}
