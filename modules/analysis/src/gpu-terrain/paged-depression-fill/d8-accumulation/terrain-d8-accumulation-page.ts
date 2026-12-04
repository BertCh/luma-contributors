// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {validateRequirement} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {GPU_TERRAIN_FLOW_NONE} from '../../hydrology/gpu-terrain-flow';
import type {TerrainDepressionTile} from '../terrain-depression-page';
import {getTerrainTilePerimeterCells} from '../terrain-depression-spill-graph';

// The public raster direction records are mutable. Private ESRI offsets also protect
// a pager imported after a caller has already edited those records.
// The resident pull visits donor positions in this order, clockwise from east.
const D8_NEIGHBOR_OFFSETS = [
  [1, 0],
  [1, 1],
  [0, 1],
  [-1, 1],
  [-1, 0],
  [-1, -1],
  [0, -1],
  [1, -1]
] as const;
const DIRECTIONS_BY_CODE = new Map(
  D8_NEIGHBOR_OFFSETS.map((offset, direction) => [1 << direction, offset] as const)
);
// Both resident D8 paths store this NaN payload through a uint32 binding.
const INVALID_ACCUMULATION_WORD = 0xffffffff;
/** All unit-weight partial sums for a subtree of this size or smaller are exact in float32. */
export const TERRAIN_D8_MAXIMUM_EXACT_FLOAT32_COUNT = 2 ** 24;

export type TerrainD8AccumulationTileInput = {
  /** Packed ESRI D8 directions, 0 for terminals, 0xffffffff for no-data. */
  flowDirections: Uint32Array;
};

export type TerrainD8AccumulationTileOutput = {
  /** Exact contributing cell count including this cell, or 0 on no-data. */
  cellCount: Uint32Array;
  /**
   * Float32 cell accumulation, with word 0xffffffff on no-data. Euler-tour mode rounds the exact
   * count once. Pull mode rounds each addition to nearest, ties to even, in the resident D8
   * neighbor order. Above 2^24 contributing cells, resident WebGPU words can depend on the backend.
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
    if (receiverColumn >= 0 && receiverColumn < width && receiverRow >= 0 && receiverRow < height) {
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

/** Seed whole-raster seam counts before propagating through this page's local edges only. */
export function accumulateTerrainD8PageWithSeams(
  id: string,
  grid: GPURasterMetadata,
  tile: TerrainDepressionTile,
  page: TerrainD8Page,
  incomingCounts: ReadonlyMap<number, number>
): void {
  for (const cell of getTerrainTilePerimeterCells(tile)) {
    const contribution = incomingCounts.get(getTerrainD8GlobalCell(grid, tile, cell));
    if (contribution === undefined) continue;
    validateRequirement(
      id,
      page.cellCount[cell] !== 0,
      'readTile must preserve valid cross-tile receivers on both passes'
    );
    page.cellCount[cell] += contribution;
  }
  accumulateTerrainD8Page(page);
}

/** Evaluate host pull sums in resident neighbor order after populating exact counts. */
export function accumulateTerrainD8PullPage(
  grid: GPURasterMetadata,
  tile: TerrainDepressionTile,
  page: TerrainD8Page,
  getSeamContribution: (donor: number, receiver: number) => number | undefined,
  exitCell?: number
): Float32Array {
  const accumulation = new Float32Array(page.cellCount);
  // A replay needs only one exit. Other subtrees on the page can still have unsolved seams.
  const needed = exitCell === undefined ? undefined : new Uint8Array(page.cellCount.length);
  if (needed && exitCell !== undefined) {
    needed[exitCell] = 1;
    for (let position = page.order.length - 1; position >= 0; position--) {
      const cell = page.order[position];
      const receiver = page.receivers[cell];
      if (receiver !== GPU_TERRAIN_FLOW_NONE && needed[receiver]) needed[cell] = 1;
    }
  }

  for (const cell of page.order) {
    // With nonnegative unit weights, every upstream partial sum is exact up through 2^24.
    if (
      page.cellCount[cell] <= TERRAIN_D8_MAXIMUM_EXACT_FLOAT32_COUNT ||
      (needed && !needed[cell])
    ) {
      continue;
    }
    const column = cell % tile.width;
    const row = Math.floor(cell / tile.width);
    const globalCell = (tile.row + row) * grid.width + tile.column + column;
    let sum = 1;
    for (const [columnOffset, rowOffset] of D8_NEIGHBOR_OFFSETS) {
      const donorColumn = column + columnOffset;
      const donorRow = row + rowOffset;
      let contribution: number | undefined;
      if (donorColumn >= 0 && donorColumn < tile.width && donorRow >= 0 && donorRow < tile.height) {
        const donor = donorRow * tile.width + donorColumn;
        if (page.receivers[donor] === cell) contribution = accumulation[donor];
      } else {
        const globalColumn = tile.column + donorColumn;
        const globalRow = tile.row + donorRow;
        if (
          globalColumn >= 0 &&
          globalColumn < grid.width &&
          globalRow >= 0 &&
          globalRow < grid.height
        ) {
          contribution = getSeamContribution(globalRow * grid.width + globalColumn, globalCell);
        }
      }
      if (contribution !== undefined) sum = Math.fround(sum + contribution);
    }
    accumulation[cell] = sum;
    if (cell === exitCell) break;
  }
  return accumulation;
}

export function publishTerrainD8Page(
  cellCount: Uint32Array,
  accumulation: Float32Array = new Float32Array(cellCount)
): TerrainD8AccumulationTileOutput {
  const words = new Uint32Array(accumulation.buffer, accumulation.byteOffset, accumulation.length);
  const validity = new Uint32Array(cellCount.length);
  for (let cell = 0; cell < cellCount.length; cell++) {
    if (cellCount[cell]) validity[cell] = 1;
    else words[cell] = INVALID_ACCUMULATION_WORD;
  }
  return {cellCount, accumulation, validity};
}
