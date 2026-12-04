// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUTerrainBranchingFlow} from '../../../src/gpu-terrain/terrain-processing/gpu-terrain-branching-flow';
import {TerrainPagedBranchingFlow} from '../../../src/gpu-terrain/terrain-processing/branching-flow-paging/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {
  collectBranchingPages,
  computeMonolithicBranchingTransport,
  cropBranchingPage,
  makeBranchingPageGrid,
  makeSplitAndRejoinBasin,
  SPLIT_AND_REJOIN_VALUES
} from './terrain-paged-branching-flow-fixture';

it('publishes a one-cell outlet with the caller ID fixed-page after a rejected source page', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeBranchingPageGrid(1, 1);
  const pages = collectBranchingPages(grid);
  let fractionCount = 7;
  const pager = new TerrainPagedBranchingFlow({
    id: 'fixed-page',
    device,
    grid,
    tileSize: 1,
    readTile: () => ({fractions: new Float32Array(fractionCount), values: Float32Array.of(8)}),
    output: {writeTile: pages.writeTile}
  });
  await expect(pager.run()).rejects.toThrow(
    'fixed-page readTile fractions must be a Float32Array with 8 values at (0, 0)'
  );
  expect(pages.tiles).toHaveLength(0);

  fractionCount = 8;
  expect(await pager.run()).toMatchObject({complete: 1, injectedMass: 8, outletMass: 8});
  expect(pages.values).toEqual(Float32Array.of(8));
  expect(pages.status).toEqual(Uint32Array.of(1));
  expect(pages.tiles).toHaveLength(1);
});

it('matches the CPU oracle and resident GPU across diagonal, reverse and clipped seams', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSplitAndRejoinBasin();
  const {grid, fractions, values} = fixture;
  const reference = computeMonolithicBranchingTransport(grid, fixture);
  const graph = new GPUCommandGraph(device);
  const fractionBuffer = createInputBuffer(device, fractions);
  const valueBuffer = createInputBuffer(device, values);
  const resultBuffer = createOutputBuffer(device, values.length);
  const statusBuffer = createOutputBuffer(device, values.length);
  const countBuffer = createOutputBuffer(device, 1);
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    graph.add(
      new GPUTerrainBranchingFlow({
        grid,
        mode: 'transport',
        maximumIterations: 15,
        fractions: importGraphBuffer(graph, 'fractions', fractionBuffer, 'float32'),
        values: importGraphBuffer(graph, 'source', valueBuffer, 'float32'),
        output: {
          values: importGraphBuffer(graph, 'result', resultBuffer, 'float32'),
          status: importGraphBuffer(graph, 'status', statusBuffer, 'uint32'),
          unresolvedCount: importGraphBuffer(graph, 'count', countBuffer, 'uint32')
        }
      })
    );
    compiled = graph.compile();
    submitGraph(device, compiled, undefined);
    const residentValues = await readFloat32(resultBuffer, values.length);
    const residentStatus = await readUint32(statusBuffer, values.length);
    expect(await readUint32(countBuffer, 1)).toEqual([0]);
    expect(residentValues).toEqual(SPLIT_AND_REJOIN_VALUES);
    expect(residentStatus).toEqual(Array.from(reference.status));

    for (const tileSize of [2, 3]) {
      const pages = collectBranchingPages(grid);
      const pager = new TerrainPagedBranchingFlow({
        device,
        grid,
        tileSize,
        maximumIterations: 8,
        readTile: tile => cropBranchingPage(grid, fixture, tile),
        output: {writeTile: pages.writeTile}
      });
      const result = await pager.run();
      expect(Array.from(pages.values)).toEqual(Array.from(reference.values));
      expect(Array.from(pages.values)).toEqual(residentValues);
      expect(Array.from(pages.status)).toEqual(residentStatus);
      expect(result).toMatchObject({
        complete: 1,
        converged: 1,
        iterationLimitReached: 0,
        unresolvedCount: 0,
        invalidCount: 0,
        injectedMass: 31,
        outletMass: 31,
        boundaryFlux: tileSize === 2 ? 83 : 22,
        pendingBoundaryFlux: 0
      });
      if (tileSize === 2) {
        expect(result.iterationCount).toBe(5);
        expect(pages.tiles).toEqual([
          {column: 0, row: 0, width: 2, height: 2},
          {column: 2, row: 0, width: 2, height: 2},
          {column: 4, row: 0, width: 1, height: 2},
          {column: 0, row: 2, width: 2, height: 1},
          {column: 2, row: 2, width: 2, height: 1},
          {column: 4, row: 2, width: 1, height: 1}
        ]);
      }
    }
  } finally {
    compiled?.destroy();
    for (const buffer of [fractionBuffer, valueBuffer, resultBuffer, statusBuffer, countBuffer]) {
      buffer.destroy();
    }
  }
});

it('publishes across a full bottom seam and includes cells beyond the first workgroup', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeBranchingPageGrid(35, 35);
  const fractions = new Float32Array(35 * 35 * 8);
  const values = new Float32Array(35 * 35);
  const column = 8;
  const donor = 16 * grid.width + column;
  const receiver = 17 * grid.width + column;
  const outlet = 33 * grid.width + column;
  // In 19-wide padded planes the donor and outlet are both at index 332.
  for (let row = 16; row < 33; row++) fractions[(row * grid.width + column) * 8 + 2] = 1;
  values[donor] = 13;
  values[receiver] = 2;
  values[outlet] = 4;
  const pages = collectBranchingPages(grid);
  const pager = new TerrainPagedBranchingFlow({
    device,
    grid,
    tileSize: 17,
    maximumIterations: 3,
    readTile: tile => cropBranchingPage(grid, {fractions, values}, tile),
    output: {writeTile: pages.writeTile}
  });
  expect(await pager.run()).toMatchObject({
    complete: 1,
    iterationCount: 2,
    injectedMass: 19,
    outletMass: 19,
    boundaryFlux: 13,
    pendingBoundaryFlux: 0
  });
  expect(pages.tiles).toHaveLength(9);
  expect(pages.status).toEqual(new Uint32Array(35 * 35).fill(1));
  expect(pages.values[donor]).toBe(13);
  expect(pages.values[receiver]).toBe(15);
  expect(pages.values[outlet]).toBe(19);
});

it('publishes the resolved cells and pending seam flux when the seam budget runs out', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSplitAndRejoinBasin();
  const pages = collectBranchingPages(fixture.grid);
  const pager = new TerrainPagedBranchingFlow({
    device,
    grid: fixture.grid,
    tileSize: 2,
    maximumIterations: 2,
    readTile: tile => cropBranchingPage(fixture.grid, fixture, tile),
    output: {writeTile: pages.writeTile}
  });
  expect(await pager.run()).toEqual({
    complete: 0,
    converged: 0,
    iterationCount: 2,
    iterationLimitReached: 1,
    invalidCount: 0,
    unresolvedCount: 4,
    injectedMass: 31,
    outletMass: 0,
    boundaryFlux: 12,
    pendingBoundaryFlux: 19
  });
  expect(Array.from(pages.status)).toEqual([1, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 2, 2, 2]);
  expect(Array.from(pages.values)).toEqual([0, 0, 0, 0, 0, 0, 16, 10, NaN, 0, 0, 5, NaN, NaN, NaN]);
});

it('keeps the supplied near-unit fraction when its receiver is invalid', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeBranchingPageGrid(2, 1);
  const fractions = new Float32Array(16);
  fractions[0] = 0.999995;
  const input = {
    fractions,
    values: Float32Array.of(16, 3),
    validity: Uint32Array.of(1, 0)
  };
  const pages = collectBranchingPages(grid);
  const pager = new TerrainPagedBranchingFlow({
    device,
    grid,
    tileSize: 1,
    readTile: tile => cropBranchingPage(grid, input, tile),
    output: {writeTile: pages.writeTile}
  });
  expect(await pager.run()).toMatchObject({
    complete: 0,
    converged: 1,
    invalidCount: 1,
    unresolvedCount: 0,
    injectedMass: 16,
    outletMass: 0,
    boundaryFlux: 0,
    pendingBoundaryFlux: 16 * fractions[0]
  });
  expect(Array.from(pages.values)).toEqual([16, NaN]);
  expect(Array.from(pages.status)).toEqual([1, 0]);
});

it('transports a near-unit fraction to a valid seam receiver without renormalizing', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeBranchingPageGrid(2, 1);
  const fractions = new Float32Array(16);
  fractions[0] = 0.999995;
  const input = {fractions, values: Float32Array.of(16, 0)};
  const expected = 16 * fractions[0]; // Multiplication by a power of two is exact here.
  const pages = collectBranchingPages(grid);
  const pager = new TerrainPagedBranchingFlow({
    device,
    grid,
    tileSize: 1,
    readTile: tile => cropBranchingPage(grid, input, tile),
    output: {writeTile: pages.writeTile}
  });
  expect(await pager.run()).toMatchObject({
    complete: 1,
    injectedMass: 16,
    outletMass: expected,
    boundaryFlux: expected,
    pendingBoundaryFlux: 0
  });
  expect(pages.values).toEqual(Float32Array.of(16, expected));
  expect(pages.status).toEqual(Uint32Array.of(1, 1));
});

it('rejects a nonempty fraction row whose subnormal sum may flush to zero', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeBranchingPageGrid(2, 1);
  const fractions = new Float32Array(16);
  fractions[0] = 2 ** -149;
  fractions[8] = -0;
  const input = {fractions, values: Float32Array.of(8, 1)};
  const pages = collectBranchingPages(grid);
  const pager = new TerrainPagedBranchingFlow({
    device,
    grid,
    tileSize: 1,
    maximumIterations: 1,
    readTile: tile => cropBranchingPage(grid, input, tile),
    output: {writeTile: pages.writeTile}
  });
  // The invalid donor prevents completion regardless of the device's treatment of its tiny edge.
  expect(await pager.run()).toMatchObject({
    complete: 0,
    invalidCount: 1,
    injectedMass: 1,
    boundaryFlux: 0,
    pendingBoundaryFlux: 0
  });
  expect(pages.status[0]).toBe(0);
  expect(pages.values[0]).toBeNaN();
});

it('keeps invalid donors and their dependent cells distinct across page boundaries', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeBranchingPageGrid(6, 1);
  const fractions = new Float32Array(48);
  fractions[0] = 0.5;
  fractions[4] = 0.5; // Positive west fraction leaves the global domain.
  fractions[8] = 1;
  fractions[24] = NaN; // Even a masked donor has an unusable facing fraction.
  const input = {
    fractions,
    values: Float32Array.of(9, 1, 2, 8, 4, 6),
    validity: Uint32Array.of(1, 1, 1, 0, 1, 1)
  };
  const reference = computeMonolithicBranchingTransport(grid, input);
  const pages = collectBranchingPages(grid);
  const pager = new TerrainPagedBranchingFlow({
    device,
    grid,
    tileSize: 1,
    maximumIterations: 4,
    readTile: tile => cropBranchingPage(grid, input, tile),
    output: {writeTile: pages.writeTile}
  });
  expect(await pager.run()).toEqual({
    complete: 0,
    converged: 0,
    iterationCount: 1,
    iterationLimitReached: 0,
    invalidCount: 2,
    unresolvedCount: 3,
    injectedMass: 13,
    outletMass: 6,
    boundaryFlux: 0,
    pendingBoundaryFlux: 0
  });
  expect(Array.from(pages.status)).toEqual([0, 2, 2, 0, 2, 1]);
  expect(pages.status).toEqual(reference.status);
  expect(Array.from(pages.values)).toEqual([NaN, NaN, NaN, NaN, NaN, 6]);
  expect(Array.from(pages.values)).toEqual(Array.from(reference.values));
});

it('reports a stalled cycle and starts the next run with empty seam state', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeBranchingPageGrid(2, 1);
  const fractions = new Float32Array(16);
  const input = {fractions, values: Float32Array.of(2, 3)};
  const pages = collectBranchingPages(grid);
  const pager = new TerrainPagedBranchingFlow({
    device,
    grid,
    tileSize: 1,
    maximumIterations: 4,
    readTile: tile => cropBranchingPage(grid, input, tile),
    output: {writeTile: pages.writeTile}
  });
  // An initial solved edge must not carry its old ready state into the cyclic second run.
  fractions[0] = 1;
  expect(await pager.run()).toMatchObject({complete: 1, outletMass: 5, boundaryFlux: 2});
  fractions[12] = 1;
  expect(await pager.run()).toMatchObject({
    complete: 0,
    converged: 0,
    iterationCount: 1,
    iterationLimitReached: 0,
    unresolvedCount: 2,
    outletMass: 0,
    boundaryFlux: 0,
    pendingBoundaryFlux: 0
  });
  expect(Array.from(pages.values)).toEqual([NaN, NaN]);
  expect(Array.from(pages.status)).toEqual([2, 2]);
});

it('awaits sink acknowledgement, refuses overlap and recovers from a failed write', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeBranchingPageGrid(3, 1);
  let fail = true;
  const accepted: number[] = [];
  const pager = new TerrainPagedBranchingFlow({
    id: 'branching-sink-retry',
    device,
    grid,
    tileSize: 1,
    maximumIterations: 1,
    readTile: tile => ({fractions: new Float32Array(8), values: Float32Array.of(tile.column + 1)}),
    output: {
      async writeTile(tile) {
        if (tile.column === 1 && fail) {
          await expect(pager.run()).rejects.toThrow(
            'branching-sink-retry run must have at most one active invocation'
          );
          throw new Error('sink failed');
        }
        accepted.push(tile.column);
      }
    }
  });
  await expect(pager.run()).rejects.toThrow('sink failed');
  expect(accepted).toEqual([0]);
  fail = false;
  expect(await pager.run()).toMatchObject({complete: 1, outletMass: 6});
  expect(accepted).toEqual([0, 0, 1, 2]);
});

it('keeps the run pending until the final sink write acknowledges or rejects', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  let onFinalWrite!: () => void;
  const finalWriteStarted = new Promise<void>(resolve => {
    onFinalWrite = resolve;
  });
  let rejectFinalWrite!: (reason: Error) => void;
  const finalWrite = new Promise<void>((_resolve, reject) => {
    rejectFinalWrite = reject;
  });
  // Keep the rejection handled even if a regression discards the sink's promise.
  void finalWrite.catch(() => {});
  const pager = new TerrainPagedBranchingFlow({
    device,
    grid: makeBranchingPageGrid(2, 1),
    tileSize: 1,
    maximumIterations: 1,
    readTile: tile => ({fractions: new Float32Array(8), values: Float32Array.of(tile.column + 1)}),
    output: {
      writeTile(tile) {
        if (tile.column !== 1) return;
        onFinalWrite();
        return finalWrite;
      }
    }
  });
  const run = pager.run();
  const settlement = run.then(
    () => 'resolved',
    () => 'rejected'
  );
  const failure = new Error('final write failed');
  try {
    expect(await Promise.race([finalWriteStarted.then(() => 'writing'), settlement])).toBe(
      'writing'
    );
    const nextTask = new Promise<string>(resolve => setTimeout(() => resolve('pending'), 0));
    expect(await Promise.race([settlement, nextTask])).toBe('pending');
  } finally {
    rejectFinalWrite(failure);
  }
  await expect(run).rejects.toBe(failure);
});

it('rejects a dropped GPU submission before writing stale page contents', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const id = 'branching-dropped-page';
  const originalSubmit = device.submit.bind(device);
  let submissions = 0;
  const submit = vi.spyOn(device, 'submit').mockImplementation(command => {
    if (command?.id === `${id}-page` && ++submissions === 2) {
      command.destroy();
      return;
    }
    originalSubmit(command);
  });
  const written: number[] = [];
  try {
    const pager = new TerrainPagedBranchingFlow({
      id,
      device,
      grid: makeBranchingPageGrid(2, 1),
      tileSize: 1,
      maximumIterations: 1,
      readTile: tile => ({
        fractions: new Float32Array(8),
        values: Float32Array.of(tile.column + 1)
      }),
      output: {
        writeTile: (_tile, page) => {
          written.push(page.values[0]);
        }
      }
    });
    await expect(pager.run()).rejects.toThrow(
      `${id} GPU publication did not complete for page submission 2`
    );
    expect(written).toEqual([1]);
  } finally {
    submit.mockRestore();
  }
});
