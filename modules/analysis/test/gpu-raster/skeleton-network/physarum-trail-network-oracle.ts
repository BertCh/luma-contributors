// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {makeSkeletonGrid, traceSkeletonOnCPU} from './skeleton-network-oracle';

export const TRAIL_GRID: GPURasterMetadata = {
  width: 15,
  height: 11,
  affine: [3, 1, 100, -1, -2, 200],
  pixelInterpretation: 'area'
};
export const TRAIL_LOCAL_ORIGIN = [100, 200] as const;
export const TRAIL_THRESHOLD = 2;
export const BRANCH_AND_LOOP_CELLS = [
  49, 56, 64, 70, 72, 79, 84, 88, 93, 95, 100, 102, 107, 111, 116
];
export const THICK_BLOCK_CELLS = [147, 148, 162, 163];
const MASKED_TRAIL_CELL = 34;
const EQUAL_THRESHOLD_CELL = 124;
const NONFINITE_TRAIL_CELL = 89;

export function makePhysarumTrailFixture() {
  const cellCount = TRAIL_GRID.width * TRAIL_GRID.height;
  const concentrations = new Float32Array(cellCount);
  const validity = new Uint32Array(cellCount).fill(3);
  for (const cell of [...BRANCH_AND_LOOP_CELLS, ...THICK_BLOCK_CELLS]) concentrations[cell] = 5;
  concentrations[MASKED_TRAIL_CELL] = 25;
  validity[MASKED_TRAIL_CELL] = 0;
  concentrations[EQUAL_THRESHOLD_CELL] = TRAIL_THRESHOLD;
  concentrations[NONFINITE_TRAIL_CELL] = Infinity;
  return {concentrations, validity};
}

export function classifyTrailOnCPU(
  concentrations: Float32Array,
  validity: Uint32Array,
  threshold: number
) {
  const foreground = new Set<number>();
  if (!Number.isFinite(threshold)) return foreground;
  for (const [cell, concentration] of concentrations.entries()) {
    if (validity[cell] && Number.isFinite(concentration) && concentration > threshold) {
      foreground.add(cell);
    }
  }
  return foreground;
}

/** The separated 2 × 2 patch thins away. The one-pixel branch and diamond are already stable. */
export function tracePhysarumTrailFixtureOnCPU(threshold = TRAIL_THRESHOLD) {
  const {concentrations, validity} = makePhysarumTrailFixture();
  const foreground = classifyTrailOnCPU(concentrations, validity, threshold);
  for (const cell of THICK_BLOCK_CELLS) foreground.delete(cell);
  return traceSkeletonOnCPU(
    Array.from(concentrations, (_, cell) => Number(foreground.has(cell))),
    TRAIL_GRID
  );
}

/** The five junction cells form one node with representative 17 and distinct attachments. */
export function makeContractedTrailFixture() {
  const grid = makeSkeletonGrid(7, 7);
  const foreground = Array.from({length: 49}, (_, cell) =>
    Number(cell % grid.width === 3 || Math.floor(cell / grid.width) === 3)
  );
  return {grid, foreground};
}
