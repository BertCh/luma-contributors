// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it, vi} from 'vitest';
import {
  TerrainPagedD8Accumulation,
  type TerrainPagedD8AccumulationProps
} from '../../../src/gpu-terrain/paged-depression-fill/d8-accumulation/index';
import {interpretD8Pull, makeSeededD8Reentry} from './terrain-d8-pull-oracle';
import {
  makeD8Grid,
  makeD8PitFixture,
  makeD8ReentryFixture,
  runSeededD8Pages,
  runTerrainD8FixturePaged
} from './terrain-paged-d8-accumulation-fixture';

it('validates and captures the accumulation mode at construction', () => {
  const props: TerrainPagedD8AccumulationProps = {
    id: 'd8-test',
    grid: makeD8Grid(1, 1),
    readTile: () => ({flowDirections: Uint32Array.of(0)}),
    output: {writeTile: () => {}}
  };
  expect(new TerrainPagedD8Accumulation(props).accumulationMode).toBe('euler-tour');
  for (const mode of ['auto', null, 1]) {
    const accumulationMode = mode as TerrainPagedD8AccumulationProps['accumulationMode'];
    expect(() => new TerrainPagedD8Accumulation({...props, accumulationMode})).toThrow(
      'd8-test accumulationMode must be euler-tour or pull'
    );
  }
  props.accumulationMode = 'pull';
  const pager = new TerrainPagedD8Accumulation(props);
  props.accumulationMode = 'euler-tour';
  expect(pager.accumulationMode).toBe('pull');
});

it('matches the per-cell pull oracle across cuts and at an eight-donor pit', async () => {
  const reentry = makeD8ReentryFixture();
  const reentryOracle = interpretD8Pull(reentry.grid, reentry.flowDirections);
  expect(reentry.chain.map(cell => reentryOracle.cellCount[cell])).toEqual([
    1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13
  ]);
  const pit = makeD8PitFixture();
  const pitOracle = interpretD8Pull(pit.grid, pit.flowDirections);
  expect(pitOracle.cellCount).toEqual(Uint32Array.of(1, 1, 1, 1, 9, 1, 1, 1, 1));
  for (const {grid, flowDirections} of [reentry, pit]) {
    const expected = interpretD8Pull(grid, flowDirections);
    for (const tileSize of [1, 2, 3, 4, 8]) {
      const paged = await runTerrainD8FixturePaged(grid, flowDirections, tileSize, 'pull');
      expect(paged.cellCount).toEqual(expected.cellCount);
      expect(paged.accumulationWords).toEqual(expected.accumulationWords);
      expect(paged.validity).toEqual(expected.cellCount.map(count => Number(count !== 0)));
    }
  }
});

it.each([
  false,
  true
])('keeps local and seam donor order at a re-entry (mirrored %s)', async mirrored => {
  const fixture = makeSeededD8Reentry(mirrored);
  const expected = interpretD8Pull(fixture.grid, fixture.flowDirections, fixture.runoff);
  const result = await runSeededD8Pages(fixture);
  const word = mirrored ? 0x4b800002 : 0x4b800000;
  expect(result.cellCount[fixture.merge]).toBe(16_777_222);
  expect(result.cellCount[fixture.outlet]).toBe(16_777_224);
  expect(result.accumulationWords[fixture.merge]).toBe(word);
  expect(result.accumulationWords[fixture.outlet]).toBe(word);
  expect(result.cellCount).toEqual(expected.cellCount);
  expect(result.accumulationWords).toEqual(expected.accumulationWords);
});

it.each([
  {
    name: 'pull',
    modeProps: {accumulationMode: 'pull' as const},
    expectedReads: 3,
    expectedWords: [0x4b800000, 0x4b800000, 0x4b800000, 0x4b800000]
  },
  {
    name: 'default',
    modeProps: {},
    expectedReads: 2,
    expectedWords: [0x4b800000, 0x4b800000, 0x4b800001, 0x4b800002]
  }
])('publishes exact counts and $name words beyond the replayed seam donor', async ({
  modeProps,
  expectedReads,
  expectedWords
}) => {
  const basinSide = 4096;
  const tileSize = 1024;
  const grid = makeD8Grid(basinSide + 1, basinSide + 1);
  const counts: number[] = [];
  const words: number[] = [];
  const sampleCells = [
    [basinSide - 1, basinSide - 1],
    [basinSide, basinSide - 1],
    [basinSide, basinSide],
    [basinSide - 1, basinSide]
  ];
  const seamTileReads = [0, 0];
  const pager = new TerrainPagedD8Accumulation({
    grid,
    tileSize,
    ...modeProps,
    readTile(tile) {
      const flowDirections = new Uint32Array(tile.width * tile.height);
      if (tile.column < basinSide && tile.row < basinSide) {
        // Every row drains east into the last basin column, which drains south.
        flowDirections.fill(1);
        if (tile.column + tile.width === basinSide) {
          for (let row = 0; row < tile.height; row++) {
            if (tile.row + row < basinSide - 1) flowDirections[(row + 1) * tile.width - 1] = 4;
          }
        }
      } else {
        flowDirections.fill(0xffffffff);
        if (tile.column === basinSide && tile.row + tile.height === basinSide) {
          seamTileReads[0]++;
          flowDirections[flowDirections.length - 1] = 4;
        }
        if (tile.row === basinSide) {
          if (tile.column === basinSide) {
            seamTileReads[1]++;
            // This seam donor carries 16,777,218 exactly and 16,777,216 in pull mode.
            flowDirections[0] = 16;
          } else if (tile.column + tile.width === basinSide) {
            flowDirections[tile.width - 1] = 0;
          }
        }
      }
      return {flowDirections};
    },
    output: {
      writeTile(tile, result) {
        const pageWords = new Uint32Array(result.accumulation.buffer);
        for (const [index, [column, row]] of sampleCells.entries()) {
          const localColumn = column - tile.column;
          const localRow = row - tile.row;
          if (
            localColumn >= 0 &&
            localColumn < tile.width &&
            localRow >= 0 &&
            localRow < tile.height
          ) {
            const cell = localRow * tile.width + localColumn;
            counts[index] = result.cellCount[cell];
            words[index] = pageWords[cell];
          }
        }
      }
    }
  });
  await expect(pager.run()).resolves.toEqual({complete: 1, invalidCount: 8190});
  expect(seamTileReads).toEqual([expectedReads, expectedReads]);
  expect(counts).toEqual([16_777_216, 16_777_217, 16_777_218, 16_777_219]);
  expect(words).toEqual(expectedWords);
}, 30_000);

it.each([
  {flowDirections: Uint32Array.of(1, 16), message: 'flowDirections must be acyclic across tiles'},
  {
    flowDirections: Uint32Array.of(1, 0xffffffff),
    message: 'flowDirections must route only to valid cells (cross-tile receiver is no-data)'
  }
])('rejects an invalid seam before publishing in pull mode ($message)', async ({
  flowDirections,
  message
}) => {
  const writeTile = vi.fn();
  const pager = new TerrainPagedD8Accumulation({
    grid: makeD8Grid(2, 1),
    tileSize: 1,
    accumulationMode: 'pull',
    readTile: tile => ({flowDirections: flowDirections.subarray(tile.column, tile.column + 1)}),
    output: {writeTile}
  });
  await expect(pager.run()).rejects.toThrow(`terrain-paged-d8-accumulation readTile ${message}`);
  expect(writeTile).not.toHaveBeenCalled();
});
