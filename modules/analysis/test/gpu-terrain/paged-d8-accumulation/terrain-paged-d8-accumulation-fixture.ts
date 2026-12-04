// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  TerrainPagedD8Accumulation,
  type TerrainPagedD8AccumulationProps
} from '../../../src/gpu-terrain/paged-depression-fill/d8-accumulation/index';
import {
  accumulateTerrainD8PageWithSeams,
  accumulateTerrainD8PullPage,
  buildTerrainD8Page,
  getTerrainD8GlobalCell,
  publishTerrainD8Page
} from '../../../src/gpu-terrain/paged-depression-fill/d8-accumulation/terrain-d8-accumulation-page';
import {TerrainD8PullSeams} from '../../../src/gpu-terrain/paged-depression-fill/d8-accumulation/terrain-d8-pull-seams';
import {TerrainD8TransferGraph} from '../../../src/gpu-terrain/paged-depression-fill/d8-accumulation/terrain-d8-transfer-graph';
import type {TerrainDepressionTile} from '../../../src/gpu-terrain/paged-depression-fill/terrain-depression-page';
import {getDepressionTiles} from '../../../src/gpu-terrain/paged-depression-fill/terrain-depression-spill-graph';

// Literal resident wire words and offsets keep this oracle independent of the pager.
const NO_DATA = 0xffffffff;
const OFFSETS = new Map([
  [1, [1, 0]],
  [2, [1, 1]],
  [4, [0, 1]],
  [8, [-1, 1]],
  [16, [-1, 0]],
  [32, [-1, -1]],
  [64, [0, -1]],
  [128, [1, -1]]
]);

export function makeD8Grid(width: number, height: number): GPURasterMetadata {
  return {width, height, affine: [1, 0, 100, 0, -1, 200], pixelInterpretation: 'area'};
}

export function makeD8ReentryFixture() {
  const grid = makeD8Grid(7, 6);
  const elevation = new Float32Array(42).fill(NaN);
  const flowDirections = new Uint32Array(42).fill(NO_DATA);
  // With tile side four, cells 3 and 25 leave their tiles, cell 24 re-enters the
  // original tile and receives a second cross-tile donor from cell 31.
  const chain = [1, 2, 3, 4, 12, 19, 25, 24, 23, 22, 28, 35];
  const directions = [1, 1, 1, 2, 4, 8, 16, 16, 16, 8, 4, 0];
  for (let index = 0; index < chain.length; index++) {
    elevation[chain[index]] = chain.length - index;
    flowDirections[chain[index]] = directions[index];
  }
  elevation[31] = 40;
  flowDirections[31] = 64;
  elevation[41] = 99;
  flowDirections[41] = 0;
  return {grid, elevation, flowDirections, chain, outlets: [35, 41], pits: [] as number[]};
}

export function makeD8PitFixture() {
  const grid = makeD8Grid(3, 3);
  const elevation = Float32Array.of(5, 5, 5, 5, 1, 5, 5, 5, 5);
  const flowDirections = Uint32Array.of(2, 4, 8, 1, 0, 16, 128, 64, 32);
  return {grid, elevation, flowDirections, outlets: [] as number[], pits: [4]};
}

/** Trace each source's entire downstream path independently, on small fixtures only. */
export function traceTerrainD8Sources(grid: GPURasterMetadata, flowDirections: Uint32Array) {
  const cellCount = new Uint32Array(flowDirections.length);
  const terminals: number[] = [];
  for (let source = 0; source < flowDirections.length; source++) {
    if (flowDirections[source] === NO_DATA) continue;
    if (flowDirections[source] === 0) terminals.push(source);
    let cell = source;
    for (let step = 0; ; step++) {
      cellCount[cell]++;
      const code = flowDirections[cell];
      if (code === 0) break;
      const offset = OFFSETS.get(code);
      if (!offset || step >= flowDirections.length) throw new Error('Invalid D8 oracle fixture');
      const column = (cell % grid.width) + offset[0];
      const row = Math.floor(cell / grid.width) + offset[1];
      if (column < 0 || column >= grid.width || row < 0 || row >= grid.height) {
        throw new Error('D8 oracle fixture points outside its grid');
      }
      cell = row * grid.width + column;
    }
  }
  const accumulation = new Float32Array(cellCount);
  const accumulationWords = new Uint32Array(accumulation.buffer);
  const validity = cellCount.map(count => Number(count !== 0));
  for (let cell = 0; cell < cellCount.length; cell++) {
    if (!validity[cell]) accumulationWords[cell] = NO_DATA;
  }
  return {cellCount, accumulationWords, validity, terminals};
}

function packD8Tile(grid: GPURasterMetadata, directions: Uint32Array, tile: TerrainDepressionTile) {
  const flowDirections = new Uint32Array(tile.width * tile.height);
  for (let row = 0; row < tile.height; row++) {
    const start = (tile.row + row) * grid.width + tile.column;
    flowDirections.set(directions.subarray(start, start + tile.width), row * tile.width);
  }
  return flowDirections;
}

export async function runTerrainD8FixturePaged(
  grid: GPURasterMetadata,
  flowDirections: Uint32Array,
  tileSize: number,
  accumulationMode?: TerrainPagedD8AccumulationProps['accumulationMode']
) {
  const cellCount = new Uint32Array(flowDirections.length);
  const accumulationWords = new Uint32Array(flowDirections.length);
  const validity = new Uint32Array(flowDirections.length);
  const pager = new TerrainPagedD8Accumulation({
    grid,
    tileSize,
    accumulationMode,
    readTile(tile) {
      return {flowDirections: packD8Tile(grid, flowDirections, tile)};
    },
    output: {
      writeTile(tile, page) {
        const words = new Uint32Array(page.accumulation.buffer, page.accumulation.byteOffset);
        for (let row = 0; row < tile.height; row++) {
          const source = row * tile.width;
          const destination = (tile.row + row) * grid.width + tile.column;
          cellCount.set(page.cellCount.subarray(source, source + tile.width), destination);
          accumulationWords.set(words.subarray(source, source + tile.width), destination);
          validity.set(page.validity.subarray(source, source + tile.width), destination);
        }
      }
    }
  });
  return {cellCount, accumulationWords, validity, status: await pager.run()};
}

/** Run both pager passes and seam replays with a synthetic, exact basin count at a leaf. */
export async function runSeededD8Pages(fixture: {
  grid: GPURasterMetadata;
  flowDirections: Uint32Array;
  runoff: Float32Array;
  tileSize: number;
}) {
  const {grid, flowDirections, runoff, tileSize} = fixture;
  const id = 'seeded-d8-pull';
  function readPage(tile: TerrainDepressionTile) {
    const page = buildTerrainD8Page(id, grid, tile, packD8Tile(grid, flowDirections, tile));
    for (const cell of page.order) {
      page.cellCount[cell] = runoff[getTerrainD8GlobalCell(grid, tile, cell)];
    }
    return page;
  }

  const graph = new TerrainD8TransferGraph(id, grid);
  const pullSeams = new TerrainD8PullSeams(id, grid);
  for (const {tile} of getDepressionTiles(grid, tileSize)) graph.addTile(tile, readPage(tile));
  const incomingCounts = graph.solve(pullSeams.recordTransfer);
  await pullSeams.resolve(tileSize, incomingCounts, readPage);
  const cellCount = new Uint32Array(flowDirections.length);
  const accumulationWords = new Uint32Array(flowDirections.length);
  for (const {tile} of getDepressionTiles(grid, tileSize)) {
    const page = readPage(tile);
    accumulateTerrainD8PageWithSeams(id, grid, tile, page, incomingCounts);
    const result = publishTerrainD8Page(
      page.cellCount,
      accumulateTerrainD8PullPage(grid, tile, page, pullSeams.getContribution)
    );
    const words = new Uint32Array(result.accumulation.buffer);
    for (let row = 0; row < tile.height; row++) {
      const start = row * tile.width;
      const destination = (tile.row + row) * grid.width + tile.column;
      cellCount.set(result.cellCount.subarray(start, start + tile.width), destination);
      accumulationWords.set(words.subarray(start, start + tile.width), destination);
    }
  }
  return {cellCount, accumulationWords};
}
