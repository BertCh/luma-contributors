// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it, vi} from 'vitest';
import {
  TerrainPagedD8Accumulation,
  type TerrainD8AccumulationTileOutput,
  type TerrainPagedD8AccumulationProps
} from '../../../src/gpu-terrain/paged-depression-fill/d8-accumulation/index';
import {
  buildTerrainD8Page,
  publishTerrainD8Page
} from '../../../src/gpu-terrain/paged-depression-fill/d8-accumulation/terrain-d8-accumulation-page';
import {TerrainD8TransferGraph} from '../../../src/gpu-terrain/paged-depression-fill/d8-accumulation/terrain-d8-transfer-graph';
import {getTerrainTilePerimeterCells} from '../../../src/gpu-terrain/paged-depression-fill/terrain-depression-spill-graph';
import {GPU_RASTER_D8_DIRECTIONS} from '../../../src/raster-analysis/cost-distance/raster-grid-utils';
import {interpretD8Pull, makeSeededD8Chain} from './terrain-d8-pull-oracle';
import {
  makeD8Grid,
  makeD8PitFixture,
  makeD8ReentryFixture,
  runSeededD8Pages,
  runTerrainD8FixturePaged,
  traceTerrainD8Sources
} from './terrain-paged-d8-accumulation-fixture';

function makeProps(): TerrainPagedD8AccumulationProps {
  return {
    id: 'test-d8',
    grid: makeD8Grid(1, 1),
    readTile: () => ({flowDirections: Uint32Array.of(0)}),
    output: {writeTile: () => {}}
  };
}

it('validates the grid, paging limits and callbacks at construction', () => {
  const props = makeProps();
  const invalidProps: [Partial<TerrainPagedD8AccumulationProps>, string][] = [
    [{grid: makeD8Grid(0, 1)}, 'grid dimensions must be positive integers'],
    [{grid: makeD8Grid(65536, 65536)}, 'grid cell count (4294967296) must be at most 4294967295'],
    [
      {grid: {...props.grid, affine: [1, 0, 0, 0, Infinity, 0]}},
      'grid affine must be six finite values'
    ],
    [{tileSize: 0}, 'tileSize must be an integer in [1, 1024]'],
    [{tileSize: 1025}, 'tileSize must be an integer in [1, 1024]'],
    [
      {grid: makeD8Grid(1025, 1024), tileSize: 1},
      'sum of tile perimeter cell counts must be at most 1048576'
    ],
    [{readTile: undefined}, 'readTile must be a function'],
    [{output: undefined}, 'output.writeTile must be a function']
  ];
  for (const [overrides, message] of invalidProps) {
    expect(() => new TerrainPagedD8Accumulation({...props, ...overrides})).toThrow(
      `test-d8 ${message}`
    );
  }
  expect(new TerrainPagedD8Accumulation(props).tileSize).toBe(256);
});

it('names malformed grid metadata before snapshotting it', () => {
  const props = makeProps();
  function createWithUncheckedGrid(grid: unknown) {
    return new TerrainPagedD8Accumulation({
      ...props,
      grid: grid as TerrainPagedD8AccumulationProps['grid']
    });
  }
  for (const grid of [1, null, [], undefined]) {
    expect(() => createWithUncheckedGrid(grid)).toThrow(
      'test-d8 grid must be a raster metadata object'
    );
  }
  for (const levelZeroOrigin of [1, null, [1], [1, Infinity]]) {
    const grid = {...props.grid, levelZeroOrigin};
    expect(() => createWithUncheckedGrid(grid)).toThrow(
      'test-d8 grid.levelZeroOrigin must be two finite values when supplied'
    );
  }
  const levelZeroOrigin: [number, number] = [2, 3];
  const pager = new TerrainPagedD8Accumulation({...props, grid: {...props.grid, levelZeroOrigin}});
  levelZeroOrigin[0] = 7;
  expect(pager.grid.levelZeroOrigin).toEqual([2, 3]);
});

it('matches a whole-raster source walk and hand counts when a chain returns to a tile', async () => {
  const {grid, flowDirections, chain} = makeD8ReentryFixture();
  const expected = traceTerrainD8Sources(grid, flowDirections);
  expect(chain.map(cell => expected.cellCount[cell])).toEqual([
    1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13
  ]);
  expect(expected.terminals.map(cell => [cell, expected.cellCount[cell]])).toEqual([
    [35, 13],
    [41, 1]
  ]);
  for (const tileSize of [1, 3, 4, 8]) {
    const actual = await runTerrainD8FixturePaged(grid, flowDirections, tileSize);
    const label = `tileSize ${tileSize}`;
    expect(actual.cellCount, label).toEqual(expected.cellCount);
    expect(actual.accumulationWords, label).toEqual(expected.accumulationWords);
    expect(actual.validity, label).toEqual(expected.validity);
    expect(actual.status, label).toEqual({complete: 1, invalidCount: 28});
  }
});

it('counts all eight donors at an interior pit', async () => {
  const {grid, flowDirections, outlets, pits} = makeD8PitFixture();
  const expected = traceTerrainD8Sources(grid, flowDirections);
  expect(expected.terminals).toEqual([4]);
  expect(outlets).toEqual([]);
  expect(pits).toEqual(expected.terminals);
  expect(expected.cellCount).toEqual(Uint32Array.of(1, 1, 1, 1, 9, 1, 1, 1, 1));
  const actual = await runTerrainD8FixturePaged(grid, flowDirections, 2);
  expect(actual.cellCount).toEqual(expected.cellCount);
});

it('preserves ESRI east when the public direction records are edited', async () => {
  const east = GPU_RASTER_D8_DIRECTIONS[0];
  const originalOffset = east.rowOffset;
  const edited = Reflect.set(east, 'rowOffset', 1);
  try {
    const actual = await runTerrainD8FixturePaged(makeD8Grid(2, 2), Uint32Array.of(1, 0, 0, 0), 2);
    expect(actual.status.complete).toBe(1);
    expect(actual.cellCount).toEqual(Uint32Array.of(1, 2, 1, 1));
  } finally {
    if (edited) Reflect.set(east, 'rowOffset', originalOffset);
  }
});

it('resolves diagonals across tile corners and transfers through global cell zero', async () => {
  const grid = makeD8Grid(2, 2);
  const cases = [
    {directions: Uint32Array.of(2, 4, 1, 0), counts: Uint32Array.of(1, 1, 1, 4)},
    {directions: Uint32Array.of(1, 0, 64, 16), counts: Uint32Array.of(3, 4, 2, 1)}
  ];
  for (const {directions, counts} of cases) {
    const result = await runTerrainD8FixturePaged(grid, directions, 1);
    expect(result.cellCount).toEqual(counts);
    expect(result.cellCount).toEqual(traceTerrainD8Sources(grid, directions).cellCount);
  }
});

it('visits each perimeter cell once in clipped row order', () => {
  const cases = [
    {width: 1, height: 1, cells: [0]},
    {width: 1, height: 4, cells: [0, 1, 2, 3]},
    {width: 4, height: 1, cells: [0, 1, 2, 3]},
    {width: 2, height: 3, cells: [0, 1, 2, 3, 4, 5]},
    {width: 3, height: 4, cells: [0, 1, 2, 3, 5, 6, 8, 9, 10, 11]}
  ];
  for (const {width, height, cells} of cases) {
    expect(Array.from(getTerrainTilePerimeterCells({width, height}))).toEqual(cells);
  }
});

it('publishes zero counts and exact resident NaN words for wholly invalid pages', async () => {
  const result = await runTerrainD8FixturePaged(
    makeD8Grid(1, 3),
    new Uint32Array(3).fill(0xffffffff),
    2
  );
  expect(result.status).toEqual({complete: 1, invalidCount: 3});
  expect(result.cellCount).toEqual(new Uint32Array(3));
  expect(result.validity).toEqual(new Uint32Array(3));
  expect(result.accumulationWords).toEqual(new Uint32Array(3).fill(0xffffffff));
});

it('keeps uint32 counts exact and rounds only the published float32 words', () => {
  const cellCount = Uint32Array.of(0, 16777217, 16777219, 0xffffffff);
  const output = publishTerrainD8Page(cellCount);
  expect(output.cellCount).toEqual(Uint32Array.of(0, 16777217, 16777219, 0xffffffff));
  expect(output.validity).toEqual(Uint32Array.of(0, 1, 1, 1));
  expect(new Uint32Array(output.accumulation.buffer)).toEqual(
    Uint32Array.of(0xffffffff, 0x4b800000, 0x4b800002, 0x4f800000)
  );
});

it('keeps large seam totals exact and distinguishes Euler-tour words from pull words', async () => {
  const basinCount = 2 ** 24;
  const grid = makeD8Grid(3, 1);
  const graph = new TerrainD8TransferGraph('test-d8', grid);
  for (const column of [0, 1, 2]) {
    const tile = {column, row: 0, width: 1, height: 1};
    const page = buildTerrainD8Page('test-d8', grid, tile, Uint32Array.of(column < 2 ? 1 : 0));
    // Stand in for a local basin summarized at the first exit.
    if (column === 0) page.cellCount[0] = basinCount;
    graph.addTile(tile, page);
  }
  const incomingCounts = graph.solve();
  expect(incomingCounts.get(1)).toBe(16777216);
  expect(incomingCounts.get(2)).toBe(16777217);

  const pager = publishTerrainD8Page(
    Uint32Array.of(basinCount, 1 + (incomingCounts.get(1) ?? 0), 1 + (incomingCounts.get(2) ?? 0))
  );
  const fixture = makeSeededD8Chain();
  const oracle = interpretD8Pull(fixture.grid, fixture.flowDirections, fixture.runoff);
  const pull = await runSeededD8Pages(fixture);
  expect(pager.cellCount).toEqual(Uint32Array.of(16777216, 16777217, 16777218));
  expect(new Uint32Array(pager.accumulation.buffer)).toEqual(
    Uint32Array.of(0x4b800000, 0x4b800000, 0x4b800001)
  );
  expect(pull.cellCount).toEqual(pager.cellCount);
  expect(pull.cellCount).toEqual(oracle.cellCount);
  expect(pull.accumulationWords).toEqual(oracle.accumulationWords);
  expect(pull.accumulationWords).toEqual(Uint32Array.of(0x4b800000, 0x4b800000, 0x4b800000));
});

it('rejects malformed routed pages and both kinds of cycles before the first write', async () => {
  const cases = [
    {
      tileSize: 2,
      directions: Uint32Array.of(3, 0),
      message: 'flowDirections cells must be 0, an ESRI D8 code, or 0xffffffff (no-data)'
    },
    {
      tileSize: 2,
      directions: Uint32Array.of(0xfffffffe, 0),
      message: 'flowDirections cells must be 0, an ESRI D8 code, or 0xffffffff (no-data)'
    },
    {
      tileSize: 1,
      directions: Uint32Array.of(16, 0),
      message: 'flowDirections must route within grid dimensions'
    },
    {
      tileSize: 2,
      directions: Uint32Array.of(1, 0xffffffff),
      message: 'flowDirections must route only to valid cells (local receiver is no-data)'
    },
    {
      tileSize: 1,
      directions: Uint32Array.of(1, 0xffffffff),
      message: 'flowDirections must route only to valid cells (cross-tile receiver is no-data)'
    },
    {
      tileSize: 2,
      directions: Uint32Array.of(1, 16),
      message: 'flowDirections must be acyclic within each tile'
    },
    {
      tileSize: 1,
      directions: Uint32Array.of(1, 16),
      message: 'flowDirections must be acyclic across tiles'
    }
  ];
  for (const {tileSize, directions, message} of cases) {
    const writeTile = vi.fn();
    const pager = new TerrainPagedD8Accumulation({
      ...makeProps(),
      grid: makeD8Grid(2, 1),
      tileSize,
      readTile: tile => ({
        flowDirections: directions.subarray(tile.column, tile.column + tile.width)
      }),
      output: {writeTile}
    });
    await expect(pager.run()).rejects.toThrow(`test-d8 readTile ${message}`);
    expect(writeTile).not.toHaveBeenCalled();
  }
});

it('requires exact packed uint32 pages on both passes', async () => {
  const writeTile = vi.fn();
  const badPages = [new Uint32Array(0), new Uint32Array(2), new Int32Array(1), undefined];
  for (const badPage of badPages) {
    // Deliberately bypass the TS input interface to exercise the host boundary.
    const flowDirections = badPage as Uint32Array;
    const pager = new TerrainPagedD8Accumulation({
      ...makeProps(),
      readTile: () => ({flowDirections}),
      output: {writeTile}
    });
    await expect(pager.run()).rejects.toThrow(
      'test-d8 readTile flowDirections must be a Uint32Array with 1 cells at (0, 0)'
    );
  }
  const pager = new TerrainPagedD8Accumulation({
    ...makeProps(),
    readTile: vi
      .fn<TerrainPagedD8AccumulationProps['readTile']>()
      .mockReturnValueOnce({flowDirections: Uint32Array.of(0)})
      .mockReturnValueOnce({flowDirections: new Uint32Array(0)}),
    output: {writeTile}
  });
  await expect(pager.run()).rejects.toThrow('must be a Uint32Array with 1 cells at (0, 0)');
  expect(writeTile).not.toHaveBeenCalled();
});

it('rejects a receiver that disappears during publication', async () => {
  const directions = [1, 0, 1, 0xffffffff];
  let readCount = 0;
  const writeTile = vi.fn();
  const pager = new TerrainPagedD8Accumulation({
    ...makeProps(),
    grid: makeD8Grid(2, 1),
    tileSize: 1,
    readTile: () => ({flowDirections: Uint32Array.of(directions[readCount++])}),
    output: {writeTile}
  });
  await expect(pager.run()).rejects.toThrow(
    'test-d8 readTile must preserve valid cross-tile receivers on both passes'
  );
  expect(writeTile).toHaveBeenCalledTimes(1);
});

it.each([
  'euler-tour',
  'pull'
] as const)('snapshots the layout and awaits writes in %s mode', async accumulationMode => {
  const events: string[] = [];
  let announceWrite = () => {};
  const firstWrite = new Promise<void>(resolve => {
    announceWrite = resolve;
  });
  let releaseWrite = () => {};
  const sinkGate = new Promise<void>(resolve => {
    releaseWrite = resolve;
  });
  const props = makeProps();
  props.grid = makeD8Grid(3, 1);
  props.tileSize = 2;
  props.accumulationMode = accumulationMode;
  const source = new Uint32Array(2);
  props.readTile = function (tile) {
    expect(this).toBe(props);
    events.push(`read ${tile.column}/${tile.width}`);
    source.set(tile.column === 0 ? [1, 1] : [0, 0]);
    return {flowDirections: source.subarray(0, tile.width)};
  };
  const sink = props.output;
  const received: TerrainD8AccumulationTileOutput[] = [];
  sink.writeTile = async function (tile, page) {
    expect(this).toBe(sink);
    events.push(`write ${tile.column}`);
    received.push(page);
    if (tile.column === 0) {
      announceWrite();
      await sinkGate;
    }
    events.push(`accepted ${tile.column}`);
  };
  const pager = new TerrainPagedD8Accumulation(props);
  props.grid.width = 1;
  props.tileSize = 1;
  props.readTile = () => {
    throw new Error('replacement reader');
  };
  sink.writeTile = () => {
    throw new Error('replacement writer');
  };
  const completion = pager.run().then(status => {
    events.push('complete');
    return status;
  });
  await Promise.race([firstWrite, completion]);
  try {
    expect(events).toEqual(['read 0/2', 'read 2/1', 'read 0/2', 'write 0']);
    await expect(pager.run()).rejects.toThrow(
      'test-d8 run must have at most one active invocation'
    );
  } finally {
    releaseWrite();
  }
  expect(await completion).toEqual({complete: 1, invalidCount: 0});
  expect(events.slice(-5)).toEqual(['accepted 0', 'read 2/1', 'write 2', 'accepted 2', 'complete']);
  expect(received.map(page => Array.from(page.cellCount))).toEqual([[1, 2], [3]]);
});

it('keeps pull mode pending through the final sink write and propagates its rejection', async () => {
  const sinkError = new Error('final pull write rejected');
  let announceFinalWrite = () => {};
  const finalWriteStarted = new Promise<void>(resolve => {
    announceFinalWrite = resolve;
  });
  let rejectFinalWrite: (error: Error) => void = () => {};
  const finalWrite = new Promise<void>((_, reject) => {
    rejectFinalWrite = reject;
  });
  // Observe the gate even if a regression leaves the sink promise unawaited.
  void finalWrite.catch(() => {});

  const pager = new TerrainPagedD8Accumulation({
    ...makeProps(),
    grid: makeD8Grid(2, 1),
    tileSize: 1,
    accumulationMode: 'pull',
    readTile: tile => ({flowDirections: Uint32Array.of(tile.column === 0 ? 1 : 0)}),
    output: {
      writeTile(tile) {
        if (tile.column === 1) {
          announceFinalWrite();
          return finalWrite;
        }
        return undefined;
      }
    }
  });
  const completion = pager.run();
  const settled = completion.then(
    () => 'settled',
    () => 'settled'
  );
  try {
    expect(await Promise.race([finalWriteStarted.then(() => 'writing'), settled])).toBe('writing');
    const nextTurn = new Promise<string>(resolve => setTimeout(() => resolve('pending'), 0));
    expect(await Promise.race([settled, nextTurn])).toBe('pending');
  } finally {
    rejectFinalWrite(sinkError);
  }
  await expect(completion).rejects.toBe(sinkError);
});

it('can rerun after source and sink failures with fresh transfer state and output arrays', async () => {
  const readError = new Error('source unavailable');
  const writeError = new Error('sink rejected page');
  let failSource = true;
  let failSink = true;
  let firstDirection = 1;
  const received: TerrainD8AccumulationTileOutput[] = [];
  const pager = new TerrainPagedD8Accumulation({
    ...makeProps(),
    grid: makeD8Grid(2, 1),
    tileSize: 1,
    async readTile(tile) {
      if (failSource) throw readError;
      return {flowDirections: Uint32Array.of(tile.column === 0 ? firstDirection : 0)};
    },
    output: {
      async writeTile(tile, page) {
        if (failSink && tile.column === 1) throw writeError;
        received.push(page);
      }
    }
  });
  await expect(pager.run()).rejects.toBe(readError);
  expect(received).toHaveLength(0);
  failSource = false;
  await expect(pager.run()).rejects.toBe(writeError);
  expect(received).toHaveLength(1);
  failSink = false;
  expect(await pager.run()).toEqual({complete: 1, invalidCount: 0});
  firstDirection = 0xffffffff;
  expect(await pager.run()).toEqual({complete: 1, invalidCount: 1});
  expect(received.map(page => page.cellCount[0])).toEqual([1, 1, 2, 0, 1]);
});
