// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity} from '../../analysis-core/kernels/gpu-contributor-utils';

export const RASTER_TRAINING_SAMPLES_ID = 'raster-training-samples';
export const RASTER_TRAINING_SAMPLES_OPERATION = 'GPURasterTrainingSamples';

/** Bounds the row-sized sort scratch and the work of a maximum-radius neighborhood pass. */
export const MAXIMUM_TRAINING_SAMPLE_CELL_COUNT = 2 ** 20;
/** Bounds one footprint walk to 225 cells. */
export const MAXIMUM_TRAINING_SAMPLE_PATCH_RADIUS = 7;
/** Bounds per-band validation and extraction dispatches. */
export const MAXIMUM_TRAINING_SAMPLE_BAND_COUNT = 32;
/** Bounds the dense class domain and the size of the fold-class tables. */
export const MAXIMUM_TRAINING_SAMPLE_CLASS_COUNT = 256;
/** Matches the supported block holdouts in GPUSpatialCrossValidation. */
export const MAXIMUM_TRAINING_SAMPLE_FOLD_COUNT = 64;
/** Matches the row limit of GPUSpatialCrossValidation's default block design. */
export const MAXIMUM_TRAINING_SAMPLE_BLOCK_COUNT = 65536;
/** Keeps the flattened feature table within a 64 MiB storage binding. */
export const MAXIMUM_TRAINING_SAMPLE_FEATURE_WORD_COUNT = 2 ** 24;
/** Upper bound per published packed radix sort, including digit scans at the maximum cell count. */
export const TRAINING_SAMPLE_SORT_NODE_ALLOWANCE = 128;
/** Upper bound for the published packed quota scan of at most 16,384 groups. */
export const TRAINING_SAMPLE_SCAN_NODE_ALLOWANCE = 8;

export const GPU_RASTER_TRAINING_SAMPLES_PARAMETER_LENGTH = 3;
export const TRAINING_SAMPLE_PARAMETER_WORDS = {seed: 0, scenario: 1, samplesPerClass: 2} as const;
export const MISSING_TRAINING_SAMPLE_ID = 0xffffffff;

export type GPURasterTrainingSamplesParameters = {
  /** First key word of the counter random stream. */
  seed: number;
  /** Second key word. Allocate distinct scenarios for independent draws with the same seed. */
  scenario: number;
  /** Maximum draws without replacement per class in each fold. Zero requests an empty table. */
  samplesPerClass: number;
};

/** Packs the three uint32 words for a caller-owned GPUParameterBuffer. */
export function getGPURasterTrainingSamplesParameterValues(
  parameters: GPURasterTrainingSamplesParameters
): Uint32Array {
  const {seed, scenario, samplesPerClass} = parameters;
  validateCapacity(RASTER_TRAINING_SAMPLES_ID, 'seed', seed, 0, 0xffffffff);
  validateCapacity(RASTER_TRAINING_SAMPLES_ID, 'scenario', scenario, 0, 0xffffffff);
  validateCapacity(
    RASTER_TRAINING_SAMPLES_ID,
    'samplesPerClass',
    samplesPerClass,
    0,
    MAXIMUM_TRAINING_SAMPLE_CELL_COUNT
  );
  return Uint32Array.of(seed, scenario, samplesPerClass);
}
