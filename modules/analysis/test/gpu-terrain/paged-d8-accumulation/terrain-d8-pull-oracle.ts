// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {makeD8Grid} from './terrain-paged-d8-accumulation-fixture';

const NONE = 0xffffffff;
const BASIN_COUNT = 16_777_216;
// Receiver-relative donor positions paired with the literal ESRI direction that leads back.
const DONOR_POSITIONS = [
  [1, 0, 16],
  [1, 1, 32],
  [0, 1, 64],
  [-1, 1, 128],
  [-1, 0, 1],
  [-1, -1, 2],
  [0, -1, 4],
  [1, -1, 8]
] as const;

/** Recursive per-cell oracle for tiny, acyclic fixtures. Optional runoff can stand in for a basin. */
export function interpretD8Pull(
  grid: GPURasterMetadata,
  flowDirections: Uint32Array,
  runoff?: Float32Array
) {
  const cellCount = new Uint32Array(flowDirections.length);
  const accumulationWords = new Uint32Array(flowDirections.length).fill(NONE);
  const accumulation = new Float32Array(accumulationWords.buffer);
  const receivers = new Uint32Array(flowDirections.length).fill(NONE);
  function visit(cell: number): void {
    if (flowDirections[cell] === NONE || accumulationWords[cell] !== NONE) return;
    const column = cell % grid.width;
    const row = Math.floor(cell / grid.width);
    let sum = runoff?.[cell] ?? 1;
    let count = sum;
    for (const [columnOffset, rowOffset, code] of DONOR_POSITIONS) {
      const donorColumn = column + columnOffset;
      const donorRow = row + rowOffset;
      if (donorColumn < 0 || donorColumn >= grid.width || donorRow < 0 || donorRow >= grid.height) {
        continue;
      }
      const donor = donorRow * grid.width + donorColumn;
      if (flowDirections[donor] === code) {
        receivers[donor] = cell;
        visit(donor);
        count += cellCount[donor];
        sum = Math.fround(sum + accumulation[donor]);
      }
    }
    cellCount[cell] = count;
    accumulation[cell] = sum;
  }
  flowDirections.forEach((_, cell) => visit(cell));
  return {cellCount, accumulationWords, receivers};
}

/** The retained two-seam case, with the original 2^24-cell basin compressed to one leaf. */
export function makeSeededD8Chain() {
  return {
    grid: makeD8Grid(3, 1),
    flowDirections: Uint32Array.of(1, 1, 0),
    runoff: Float32Array.of(BASIN_COUNT, 1, 1),
    tileSize: 1
  };
}

/** Mix local and diagonal seam donors where the large route returns to a tile. */
export function makeSeededD8Reentry(mirrored: boolean) {
  const flowDirections = new Uint32Array(16).fill(NONE);
  const runoff = new Float32Array(16).fill(1);
  const cells = mirrored ? [3, 2, 1, 5, 6, 10, 14, 7, 9] : [0, 1, 2, 6, 5, 9, 13, 4, 10];
  const directions = mirrored ? [16, 16, 4, 1, 4, 4, 0, 16, 128] : [1, 1, 4, 16, 4, 4, 0, 1, 32];
  cells.forEach((cell, index) => {
    flowDirections[cell] = directions[index];
  });
  runoff[cells[0]] = BASIN_COUNT;
  return {
    grid: makeD8Grid(4, 4),
    flowDirections,
    runoff,
    tileSize: 2,
    merge: cells[4],
    outlet: cells[6]
  };
}
