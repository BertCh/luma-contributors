// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const WAVE_FUNCTION_COLLAPSE_ID = 'wave-function-collapse';
export const WAVE_FUNCTION_COLLAPSE_MISSING_TILE_ID = 0xffffffff;

/** Domain and adjacency sets occupy one uint32. */
export const MAXIMUM_WAVE_FUNCTION_COLLAPSE_TILE_COUNT = 32;
/** The low 16 bits of the observation key are the row-major cell index. */
export const MAXIMUM_WAVE_FUNCTION_COLLAPSE_CELL_COUNT = 65536;
/** Bounds the unrolled solver to at most 9,216 round nodes. */
export const MAXIMUM_WAVE_FUNCTION_COLLAPSE_ITERATIONS = 1024;
/** Bounds the number of additional seeded attempts within one submission. */
export const MAXIMUM_WAVE_FUNCTION_COLLAPSE_RESTARTS = 32;

export type GPUWaveFunctionCollapseParameterOptions = {
  tileCount: number;
  /** Unsigned 32-bit Philox seed. Defaults to zero. */
  seed?: number;
  /** east[tile] contains the allowed tiles in the next column. */
  east: ArrayLike<number>;
  /** south[tile] contains the allowed tiles in the next row. */
  south: ArrayLike<number>;
};

export function getWaveFunctionCollapseParameterWordCount(tileCount: number): number {
  return 1 + 2 * tileCount;
}

/** Packs [seed, east(0), south(0), east(1), south(1), ...] for a uint32 parameter view. */
export function getGPUWaveFunctionCollapseParameterValues(
  options: GPUWaveFunctionCollapseParameterOptions
): Uint32Array {
  const {tileCount, seed = 0, east, south} = options;
  const id = WAVE_FUNCTION_COLLAPSE_ID;
  validateCapacity(id, 'tileCount', tileCount, 1, MAXIMUM_WAVE_FUNCTION_COLLAPSE_TILE_COUNT);
  validateCapacity(id, 'seed', seed, 0, 0xffffffff);
  for (const [name, masks] of Object.entries({east, south})) {
    validateRequirement(id, masks?.length === tileCount, `${name} must contain ${tileCount} masks`);
  }
  const maximumMask = 2 ** tileCount - 1;
  const values = new Uint32Array(getWaveFunctionCollapseParameterWordCount(tileCount));
  values[0] = seed;
  for (let tile = 0; tile < tileCount; tile++) {
    const eastMask = east[tile];
    const southMask = south[tile];
    validateCapacity(id, `east[${tile}]`, eastMask, 0, maximumMask);
    validateCapacity(id, `south[${tile}]`, southMask, 0, maximumMask);
    values[1 + 2 * tile] = eastMask;
    values[2 + 2 * tile] = southMask;
  }
  return values;
}
