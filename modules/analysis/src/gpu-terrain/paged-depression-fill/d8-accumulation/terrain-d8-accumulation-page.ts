// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {validateRequirement} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {GPU_TERRAIN_FLOW_NONE} from '../../hydrology/gpu-terrain-flow';
import type {TerrainDepressionTile} from '../terrain-depression-page';

// The public raster direction records are mutable. Private ESRI offsets also protect
// a pager imported after a caller has already edited those records.
const DIRECTIONS_BY_CODE = new Map<number, readonly [columnOffset: number, rowOffset: number]>([
  [1, [1, 0]],
  [2, [1, 1]],
  [4, [0, 1]],
  [8, [-1, 1]],
  [16, [-1, 0]],
  [32, [-1, -1]],
  [64, [0, -1]],
  [128, [1, -1]]
]);
// The resident D8 cell-count tour stores this NaN payload through a uint32 binding.
const INVALID_ACCUMULATION_WORD = 0xffffffff;

export type TerrainD8AccumulationTileInput = {
  /** Packed ESRI D8 directions, 0 for terminals, 0xffffffff for no-data. */
  flowDirections: Uint32Array;
};

export type TerrainD8AccumulationTileOutput = {
  /** Exact contributing cell count including this cell, or 0 on no-data. */
  cellCount: Uint32Array;
  /**
   * Exact counts rounded once to float32, with 0xffffffff on no-data. Bit parity with
   * GPUTerrainFlow's D8 cell-count mode applies to its Euler-tour path. The resident float32
   * pull fallback rounds each addition and can diverge for counts above 2^24.
   */
  accumulation: Float32Array;
  /** 1 for valid cells and 0 for no-data. */
  validity: Uint32Array;
};

export type TerrainD8Page = {
  receivers: Uint32Array;
  seamReceivers: Map<number, number>;
  /** Valid local cells in donor-before-receiver order, excluding all cross-tile edges. */
  order: Uint32Array;
  cellCount: Uint32Array;
};

export function getTerrainD8GlobalCell(
  grid: GPURasterMetadata,
  tile: TerrainDepressionTile,
  cell: number
): number {
  return (
    (tile.row + Math.floor(cell / tile.width)) * grid.width + tile.column + (cell % tile.width)
  );
}

/** Cut cross-tile edges and order the remaining forest with a Kahn queue. */
export function buildTerrainD8Page(
  id: string,
  grid: GPURasterMetadata,
  tile: TerrainDepressionTile,
  flowDirections: Uint32Array
): TerrainD8Page {
  const {width, height} = tile;
  const receivers = new Uint32Array(flowDirections.length).fill(GPU_TERRAIN_FLOW_NONE);
  const seamReceivers = new Map<number, number>();
  // A local receiver has at most eight donors, one per adjacent position.
  const donorCount = new Uint8Array(flowDirections.length);
  const cellCount = new Uint32Array(flowDirections.length);

  let validCount = 0;
  for (let cell = 0; cell < flowDirections.length; cell++) {
    const code = flowDirections[cell];
    if (code === GPU_TERRAIN_FLOW_NONE) continue;
    validCount++;
    cellCount[cell] = 1;
    if (code === 0) continue;
    const direction = DIRECTIONS_BY_CODE.get(code);
    validateRequirement(
      id,
      direction !== undefined,
      'readTile flowDirections cells must be 0, an ESRI D8 code, or 0xffffffff (no-data)'
    );
    const [columnOffset, rowOffset] = direction;
    const receiverColumn = (cell % width) + columnOffset;
    const receiverRow = Math.floor(cell / width) + rowOffset;
    if (
      receiverColumn >= 0 &&
      receiverColumn < width &&
      receiverRow >= 0 &&
      receiverRow < height
    ) {
      const receiver = receiverRow * width + receiverColumn;
      validateRequirement(
        id,
        flowDirections[receiver] !== GPU_TERRAIN_FLOW_NONE,
        'readTile flowDirections must route only to valid cells (local receiver is no-data)'
      );
      receivers[cell] = receiver;
      donorCount[receiver]++;
    } else {
      const globalColumn = tile.column + receiverColumn;
      const globalRow = tile.row + receiverRow;
      validateRequirement(
        id,
        globalColumn >= 0 && globalColumn < grid.width && globalRow >= 0 && globalRow < grid.height,
        'readTile flowDirections must route within grid dimensions'
      );
      seamReceivers.set(cell, globalRow * grid.width + globalColumn);
    }
  }

  const order = new Uint32Array(validCount);
  let readyCount = 0;
  for (let cell = 0; cell < flowDirections.length; cell++) {
    if (cellCount[cell] && donorCount[cell] === 0) order[readyCount++] = cell;
  }
  for (let head = 0; head < readyCount; head++) {
    const receiver = receivers[order[head]];
    if (receiver !== GPU_TERRAIN_FLOW_NONE && --donorCount[receiver] === 0) {
      order[readyCount++] = receiver;
    }
  }
  validateRequirement(
    id,
    readyCount === validCount,
    'readTile flowDirections must be acyclic within each tile'
  );
  return {receivers, seamReceivers, order, cellCount};
}

/** Propagate each local contribution once, after any incoming seam counts have been seeded. */
export function accumulateTerrainD8Page(page: TerrainD8Page): void {
  for (const cell of page.order) {
    const receiver = page.receivers[cell];
    if (receiver !== GPU_TERRAIN_FLOW_NONE) page.cellCount[receiver] += page.cellCount[cell];
  }
}

export function publishTerrainD8Page(cellCount: Uint32Array): TerrainD8AccumulationTileOutput {
  const accumulation = new Float32Array(cellCount);
  const words = new Uint32Array(accumulation.buffer);
  const validity = new Uint32Array(cellCount.length);
  for (let cell = 0; cell < cellCount.length; cell++) {
    if (cellCount[cell]) validity[cell] = 1;
    else words[cell] = INVALID_ACCUMULATION_WORD;
  }
  return {cellCount, accumulation, validity};
}
