// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {TerrainDepressionTile} from '../../../src/gpu-terrain/index';
import {computeTerrainBranchingFlowOnCPU} from '../../../src/gpu-terrain/terrain-processing/cpu-terrain-branching-flow-operation';
import type {
  TerrainBranchingFlowTileInput,
  TerrainBranchingFlowTileOutput
} from '../../../src/gpu-terrain/terrain-processing/branching-flow-paging/index';

export function makeBranchingPageGrid(width: number, height: number): GPURasterMetadata {
  return {width, height, affine: [2, 1, 73, 0, -3, 21], pixelInterpretation: 'area'};
}

export function makeSplitAndRejoinBasin() {
  const grid = makeBranchingPageGrid(5, 3);
  const fractions = new Float32Array(15 * 8);
  const values = new Float32Array(15);
  const source = 6;
  const east = 7;
  const south = 11;
  const southeast = 12;
  const confluence = 13;
  const returnNorth = 8;
  const outlet = 14;
  // At size two, the source splits across three different tiles, including a diagonal tile.
  fractions[source * 8] = 0.5;
  fractions[source * 8 + 1] = 0.25;
  fractions[source * 8 + 2] = 0.25;
  fractions[east * 8 + 1] = 1;
  fractions[south * 8] = 1;
  fractions[southeast * 8] = 1;
  fractions[confluence * 8 + 6] = 1;
  fractions[returnNorth * 8 + 1] = 1;
  values[source] = 16;
  values[east] = 2;
  values[south] = 1;
  values[southeast] = 3;
  values[confluence] = 4;
  values[outlet] = 5;
  return {grid, fractions, values};
}

// 16 splits into 8, 4, 4. After local injection: east 10, south 5, southeast 3+4+5=12.
// Confluence collects 4+10+12=26, returns north with 26, and delivers 26+5=31 at the outlet.
export const SPLIT_AND_REJOIN_VALUES = [
  0, 0, 0, 0, 0,
  0, 16, 10, 26, 0,
  0, 5, 12, 26, 31
];

export function computeMonolithicBranchingTransport(
  grid: GPURasterMetadata,
  input: TerrainBranchingFlowTileInput
) {
  return computeTerrainBranchingFlowOnCPU(input, {grid, mode: 'transport'});
}

export function cropBranchingPage(
  grid: GPURasterMetadata,
  input: TerrainBranchingFlowTileInput,
  tile: TerrainDepressionTile
): TerrainBranchingFlowTileInput {
  const values = new Float32Array(tile.width * tile.height);
  const fractions = new Float32Array(values.length * 8);
  const validity = input.validity ? new Uint32Array(values.length) : undefined;
  for (let row = 0; row < tile.height; row++) {
    const firstCell = (tile.row + row) * grid.width + tile.column;
    const lastCell = firstCell + tile.width;
    values.set(input.values.subarray(firstCell, lastCell), row * tile.width);
    fractions.set(input.fractions.subarray(firstCell * 8, lastCell * 8), row * tile.width * 8);
    if (input.validity) validity?.set(input.validity.subarray(firstCell, lastCell), row * tile.width);
  }
  return {fractions, values, validity};
}

export function collectBranchingPages(grid: GPURasterMetadata) {
  const values = new Float32Array(grid.width * grid.height).fill(NaN);
  const status = new Uint32Array(values.length).fill(99);
  const tiles: TerrainDepressionTile[] = [];
  const writeTile = (tile: TerrainDepressionTile, page: TerrainBranchingFlowTileOutput) => {
    tiles.push(tile);
    for (let row = 0; row < tile.height; row++) {
      const source = row * tile.width;
      const destination = (tile.row + row) * grid.width + tile.column;
      values.set(page.values.subarray(source, source + tile.width), destination);
      status.set(page.status.subarray(source, source + tile.width), destination);
    }
  };
  return {values, status, tiles, writeTile};
}
