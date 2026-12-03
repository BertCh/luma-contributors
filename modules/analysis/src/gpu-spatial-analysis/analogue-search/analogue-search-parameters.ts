// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Keeps per-pair weighting and explanation loops small. */
export const GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_BLOCK_COUNT = 8;
/** Bounds per-row block work and dense feature scratch. */
export const GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_COLUMN_COUNT = 256;
/** Bounds the source population seen by each segmented column reduction. */
export const GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_ROW_COUNT = 65536;
/** Bounds query metadata and per-query result publication. */
export const GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_QUERY_COUNT = 4096;
/** Bounds the work needed to publish and explain each query's result. */
export const GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_RESULT_CAPACITY = 256;
/** Bounds each dense pair sort and its graph-owned scratch. */
export const GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_PAIR_COUNT = 1048576;
/** Bounds the feature components visited by the exhaustive pair scoring pass. */
export const GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_PAIR_COLUMN_COUNT = 67108864;

/** First positive normal float32 value, shared by the host parameter packer and shader. */
export const MINIMUM_NORMAL_FLOAT32 = 2 ** -126;

/** Per-frame settings of {@link GPUMultimodalAnalogueSearch}. */
export type GPUMultimodalAnalogueSearchSettings = {
  /** Inclusive exclusion radius in spatial context units. Zero disables the radius test. */
  exclusionRadius?: number;
  /** One non-negative weight per block. Defaults to 1. Zero disables that block. */
  weights?: ArrayLike<number>;
};

/** Returns the parameter view length for a given number of feature blocks. */
export function getGPUMultimodalAnalogueSearchParameterLength(blockCount: number): number {
  validateCapacity(
    'GPUMultimodalAnalogueSearch',
    'blockCount',
    blockCount,
    1,
    GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_BLOCK_COUNT
  );
  return 1 + blockCount;
}

/** Packs the exclusion radius followed by the block weights, in block order. */
export function getGPUMultimodalAnalogueSearchParameterValues(
  settings: GPUMultimodalAnalogueSearchSettings,
  blockCount: number,
  destination?: Float32Array
): Float32Array {
  const id = 'GPUMultimodalAnalogueSearch';
  const length = getGPUMultimodalAnalogueSearchParameterLength(blockCount);
  const values = destination ?? new Float32Array(length);
  validateRequirement(
    id,
    values.length >= length,
    `destination must hold at least ${length} float32 values`
  );
  const {weights, exclusionRadius = 0} = settings;
  validateRequirement(
    id,
    weights === undefined || weights.length === blockCount,
    `weights must have ${blockCount} entries`
  );
  const controls = [
    exclusionRadius,
    ...Array.from({length: blockCount}, (_, block) => (weights === undefined ? 1 : weights[block]))
  ];
  for (const [index, value] of controls.entries()) {
    const name = index === 0 ? 'exclusionRadius' : `weights[${index - 1}]`;
    validateFiniteNumber(id, name, value, 0);
    validateRequirement(
      id,
      value === 0 || (value > 0 && Math.fround(value) >= MINIMUM_NORMAL_FLOAT32),
      `${name} must be zero or positive normal float32`
    );
  }
  values.set(controls);
  return values;
}
