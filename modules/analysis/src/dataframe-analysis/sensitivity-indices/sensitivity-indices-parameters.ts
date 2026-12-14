// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  validateCapacity,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {PHILOX_PURPOSES} from '../../analysis-core/kernels/philox-random';

export const SENSITIVITY_INDICES_ID = 'GPUSensitivityIndices';

/** Bounds the dimensions in each input design row and the Morris permutation. */
export const GPU_SENSITIVITY_MAXIMUM_PARAMETER_COUNT = 64;
/** Bounds the length of one base design or set of trajectories. */
export const GPU_SENSITIVITY_MAXIMUM_REPLICATE_COUNT = 262_144;
/** Bounds the number of bootstrap estimate rows per parameter and output column. */
export const GPU_SENSITIVITY_MAXIMUM_RESAMPLE_COUNT = 256;
/** Bounds packed model input and host design matrix sizes (64 MiB float32, 128 MiB float64). */
export const GPU_SENSITIVITY_MAXIMUM_MATRIX_ELEMENT_COUNT = 16_777_216;
/** Bounds the status reduction and the number of simultaneous result series. */
export const GPU_SENSITIVITY_MAXIMUM_RESULT_COUNT = 262_144;
/** Bounds the total replicate contributions in one analysis, including bootstrap. */
export const GPU_SENSITIVITY_MAXIMUM_CONTRIBUTION_COUNT = 33_554_432;

export const SENSITIVITY_WORKGROUP_SIZE = 64;
export const SENSITIVITY_SUMMARY_WORD_COUNT = 8;
export const SENSITIVITY_CONFIDENCE_MULTIPLIER = 1.959963984540054;

// Domain separation within the registered fitting counter purpose. Fitting uses word 2 = 0
// and permutation importance uses [1, 256]. These disjoint substreams use word 2 >= 65536.
export const SENSITIVITY_RANDOM_PURPOSE = PHILOX_PURPOSES.fittingMinibatchOrder.id;
export const SENSITIVITY_SALTELLI_COUNTER_OFFSET = 65536;
export const SENSITIVITY_MORRIS_COUNTER_OFFSET = 65537;
export const SENSITIVITY_BOOTSTRAP_COUNTER_OFFSET = 65538;

export type GPUSensitivitySeed = readonly [number, number];

/** Packs the per-frame Philox seed as two uint32 words. */
export function getGPUSensitivitySobolParameterValues(seed: GPUSensitivitySeed): Uint32Array {
  const [seedLow, seedHigh] = seed;
  validateCapacity(SENSITIVITY_INDICES_ID, 'seed[0]', seedLow, 0, 0xffffffff);
  validateCapacity(SENSITIVITY_INDICES_ID, 'seed[1]', seedHigh, 0, 0xffffffff);
  return Uint32Array.of(seedLow, seedHigh);
}

/** Packs the per-frame Morris step size in normalized parameter space. */
export function getGPUSensitivityMorrisParameterValues(delta: number): Float32Array {
  const step = Math.fround(delta);
  validateRequirement(
    SENSITIVITY_INDICES_ID,
    Number.isFinite(delta) && delta <= 1 && step > 0,
    'delta must be in (0, 1] and positive in float32'
  );
  return Float32Array.of(step);
}

export function validateSensitivityView(
  id: string,
  name: string,
  view: GraphDataView,
  format: 'float32' | 'uint32' | 'sint32',
  length: number
): void {
  validateViewLength(id, name, view, length);
  validateSinglePackedView(view, [format], `${id} ${name}`);
}

/** Tile counts of each fixed-tree level, from row contributions to one summary per series. */
export function getSensitivityReductionLevels(rowCount: number): number[] {
  const levels = [Math.ceil(rowCount / SENSITIVITY_WORKGROUP_SIZE)];
  while (levels[levels.length - 1] > 1) {
    levels.push(Math.ceil(levels[levels.length - 1] / SENSITIVITY_WORKGROUP_SIZE));
  }
  return levels;
}
