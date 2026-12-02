// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {validateCapacity, validateFiniteNumber} from '@luma-contributors/analysis/analysis-core';

/** The last image height at which every interior half-pixel row is representable in float32. */
export const MAXIMUM_IMAGE_SKYLINE_HEIGHT = 0x7fffff;
/** Scalar float32 words in the per-frame parameter view. */
export const GPU_IMAGE_SKYLINE_PARAMETER_LENGTH = 7;
export const SKYLINE_FIT_WORKGROUP_SIZE = 64;
export const SKYLINE_FIT_SAMPLE_STEP = 4;
// Upper triangle of the 8 by 8 normal matrix, three 8-term right sides, weight and residual totals.
export const SKYLINE_FIT_STATISTIC_COUNT = 62;
// Follow this many dependent links per backtracking command to bound serial work.
export const SKYLINE_BACKTRACK_COLUMNS = 64;
// The simple transition inspects at most 129 rows. Wider windows use parallel range minima.
export const SKYLINE_DIRECT_MAXIMUM_ROW_STEP = 64;
// Each fit round's indirect arguments start at a WebGPU-aligned storage binding.
export const SKYLINE_FIT_DISPATCH_STRIDE_WORDS = 64;

/** Classifier and boundary coefficients that can change between submissions. */
export type GPUImageSkylineParameterOptions = {
  /** Rows below a candidate in which sky probability is penalized. */
  belowBand?: number;
  /** Rows above a candidate in which non-sky probability is fully penalized. */
  aboveBand?: number;
  /** Multiplier of the vertical colour edge reward. */
  edgeWeight?: number;
  /** Cost per row of vertical change within the admissible Viterbi step. */
  jumpCost?: number;
  /** Maximum transition penalty within the admissible Viterbi step. */
  jumpCap?: number;
  /** Columns below this confidence publish NaN and zero. */
  minimumConfidence?: number;
  /** Relative coefficient and scale tolerance for the robust fit. */
  fitTolerance?: number;
};

/** Packs a GPUParameterBuffer float32 view. Reuse the grid dimensions of GPUImageSkyline. */
export function getGPUImageSkylineParameterValues(
  grid: {width: number; height: number},
  options: GPUImageSkylineParameterOptions = {}
): Float32Array {
  const id = 'image-skyline';
  const {width, height} = grid;
  validateCapacity(id, 'grid.width', width, 1, 0xffffffff);
  validateCapacity(id, 'grid.height', height, 1, MAXIMUM_IMAGE_SKYLINE_HEIGHT);
  const {
    belowBand = Math.min(height, Math.max(8, Math.round(height * 0.15))),
    aboveBand = Math.min(height, Math.max(8, Math.round(height * 0.2))),
    edgeWeight = 60,
    jumpCost = 2,
    jumpCap = 80,
    minimumConfidence = 0.1,
    fitTolerance = 1e-5
  } = options;
  validateCapacity(id, 'parameters.belowBand', belowBand, 0, height);
  validateCapacity(id, 'parameters.aboveBand', aboveBand, 0, height);
  // Leave room for height-scaled transitions and width-many accumulated unary costs in float32.
  const maximumCost = 2 ** 125 / (width * height);
  validateFiniteNumber(id, 'parameters.edgeWeight', edgeWeight, 0, maximumCost);
  validateFiniteNumber(id, 'parameters.jumpCost', jumpCost, 0, maximumCost);
  validateFiniteNumber(id, 'parameters.jumpCap', jumpCap, 0, maximumCost);
  validateFiniteNumber(id, 'parameters.minimumConfidence', minimumConfidence, 0, 1);
  validateFiniteNumber(id, 'parameters.fitTolerance', fitTolerance, 0, 1);
  return Float32Array.of(
    belowBand,
    aboveBand,
    edgeWeight,
    jumpCost,
    jumpCap,
    minimumConfidence,
    fitTolerance
  );
}
