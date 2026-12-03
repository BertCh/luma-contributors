// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {createGPUActiveSetIterations} from '../../../src/analysis-core/active-set/active-set-iterations';
import {GPUActiveSet} from '../../../src/analysis-core/active-set/gpu-active-set';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  createInputBuffer,
  createOutputBuffer,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {compactActiveRowsOnCPU, getOracleWorkCounts, propagateOnCPU} from './active-set-oracle';
import {createIterationDestinations, createPropagationRun} from './active-set-test-utils';

it('stably compacts nonzero flags, dispatches the clamped prefix, and disarms on replay', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const resources: {destroy(): void}[] = [];
  onTestFinished(() => {
    for (const resource of resources.reverse()) resource.destroy();
  });
  function track<Resource extends {destroy(): void}>(resource: Resource): Resource {
    resources.push(resource);
    return resource;
  }
  const source = Uint32Array.of(1, 0, 5, 1, 0, 7, 3, 1, 0, 1, 2, 1, 0xffffffff);
  const maskBuffer = track(createInputBuffer(device, source));
  const capacity = 9;
  const workgroupSize = 4;
  // The all-selected replay needs three groups at capacity, and four if unclamped at 13.
  const idsBuffer = track(createOutputBuffer(device, capacity + 2));
  const lanesBuffer = track(createOutputBuffer(device, 16));
  const countBuffer = track(createOutputBuffer(device, 1));
  const requiredCountBuffer = track(createOutputBuffer(device, 1));
  const overflowBuffer = track(createOutputBuffer(device, 1));
  const importView = (name: string, buffer: Buffer) =>
    importGraphBuffer(graph, name, buffer, 'uint32');
  const idsStorage = importView('ids-storage', idsBuffer);
  const ids = graph.createDataView(idsStorage.buffer, {
    format: 'uint32',
    length: capacity,
    byteOffset: 4
  });
  const lanes = importView('lanes', lanesBuffer);
  const count = importView('count', countBuffer);
  const activeSet = new GPUActiveSet({
    mask: importView('mask', maskBuffer),
    workgroupSize,
    output: {
      ids,
      status: {
        count,
        requiredCount: importView('required-count', requiredCountBuffer),
        overflow: importView('overflow', overflowBuffer)
      }
    }
  });
  graph.add(activeSet);
  const dispatch = activeSet.getDispatch(graph);
  graph.add(dispatch.updateNode);
  graph.add(
    createWGSLKernelNode(graph, {
      id: 'materialize-indirect-lanes',
      operation: 'active-set-test',
      invocationCount: capacity,
      workgroupSize,
      guardIndex: false,
      condition: dispatch.condition,
      extraResources: [{buffer: dispatch.condition.buffer, usage: 'indirect'}],
      bindings: [
        {name: 'ids', view: ids, type: 'u32', access: 'read'},
        {name: 'count', view: count, type: 'u32', access: 'read'},
        {name: 'lanes', view: lanes, type: 'u32', access: 'read_write'}
      ],
      body: `if (index >= 16u) { return; }
  var value = 100u;
  if (index < count[countOffset]) { value = ids[idsOffset + index] + 1u; }
  lanes[lanesOffset + index] = value;`
    })
  );
  const compiled = track(graph.compile());
  const masks = [
    source,
    new Uint32Array(source.length).fill(3),
    Uint32Array.of(0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0),
    new Uint32Array(source.length)
  ];
  for (const flags of masks) {
    const expected = compactActiveRowsOnCPU(flags, capacity);
    idsBuffer.write(new Uint32Array(capacity + 2).fill(0x55));
    lanesBuffer.write(new Uint32Array(16));
    maskBuffer.write(flags);
    submitGraph(device, compiled);
    const [words, activeLanes, actualCount, requiredCount, overflow] = await Promise.all([
      readUint32(idsBuffer),
      readUint32(lanesBuffer),
      readUint32(countBuffer),
      readUint32(requiredCountBuffer),
      readUint32(overflowBuffer)
    ]);
    expect(actualCount).toEqual([expected.count]);
    expect(requiredCount).toEqual([expected.requiredCount]);
    expect(overflow).toEqual([expected.overflow]);
    expect(words.slice(1, 1 + expected.count)).toEqual(expected.ids);
    expect(words[0]).toBe(0x55);
    expect(words.slice(1 + expected.count)).toEqual(
      new Array<number>(capacity + 1 - expected.count).fill(0x55)
    );
    const paddedCount = Math.ceil(expected.count / workgroupSize) * workgroupSize;
    expect(activeLanes).toEqual(
      Array.from({length: 16}, (_, lane) =>
        lane < expected.count ? expected.ids[lane] + 1 : lane < paddedCount ? 100 : 0
      )
    );
  }
});

for (const [rowCount, capacity, expectedStatus] of [
  [0, 2, [0, 0, 0]],
  [3, 0, [0, 2, 1]]
] as const) {
  it(`publishes compact status with ${rowCount} mask rows and capacity ${capacity}`, async ({
    onTestFinished
  }) => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const graph = new GPUCommandGraph(device);
    const buffers: Buffer[] = [];
    let destroyGraph: (() => void) | undefined;
    onTestFinished(() => {
      destroyGraph?.();
      for (const buffer of buffers) buffer.destroy();
    });
    const makeView = (name: string, length: number) => {
      const buffer = createOutputBuffer(device, length);
      buffers.push(buffer);
      const imported = importGraphBuffer(graph, name, buffer, 'uint32');
      const view = graph.createDataView(imported.buffer, {format: 'uint32', length});
      return {buffer, view};
    };
    const mask = makeView('mask', rowCount);
    if (rowCount > 0) mask.buffer.write(Uint32Array.of(3, 0, 1));
    const ids = makeView('ids', capacity);
    const count = makeView('count', 1);
    const requiredCount = makeView('required-count', 1);
    const overflow = makeView('overflow', 1);
    for (const word of [count, requiredCount, overflow]) word.buffer.write(Uint32Array.of(0x55));
    graph.add(
      new GPUActiveSet({
        mask: mask.view,
        output: {
          ids: ids.view,
          status: {count: count.view, requiredCount: requiredCount.view, overflow: overflow.view}
        }
      })
    );
    const compiled = graph.compile();
    destroyGraph = () => compiled.destroy();
    submitGraph(device, compiled);
    const status = await Promise.all(
      [count, requiredCount, overflow].map(({buffer}) => readUint32(buffer, 1))
    );
    expect(status.flat()).toEqual(expectedStatus);
  });
}

it('gives bit-identical arrivals in all routes, and switches at exactly two-thirds occupancy', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = {width: 3, height: 2};
  const mask = new Uint32Array(6).fill(1);
  const seeds = Uint32Array.of(1, 7, 1, 0xffffffff, 0, 0);
  const budget = 6;
  for (const mode of ['active-set', 'adaptive', 'whole-grid'] as const) {
    const run = createPropagationRun(device, onTestFinished, grid, mask, seeds, budget, mode);
    run.submit();
    const expected = propagateOnCPU(grid.width, grid.height, mask, seeds, budget);
    expect(expected.arrivals).toEqual([0, 0, 0, 0, 1, 2]);
    expect(await run.read()).toEqual({
      ...expected,
      status: {...expected.status, ...getOracleWorkCounts(expected.activeCounts, mask.length, mode)}
    });
    const blocked = Uint32Array.of(1, 1, 0, 1, 1, 1);
    const edgeSeeds = Uint32Array.of(0, 0, 1, 0, 1, 0);
    // First replay has opposite-edge seeds: no horizontal edge crosses the row boundary.
    run.update(mask, edgeSeeds);
    run.submit();
    const edgeExpected = propagateOnCPU(grid.width, grid.height, mask, edgeSeeds, budget);
    expect((await run.read()).arrivals).toEqual(edgeExpected.arrivals);
    run.update(blocked, new Uint32Array(6));
    run.submit();
    const empty = propagateOnCPU(grid.width, grid.height, blocked, new Uint32Array(6), budget);
    expect(await run.read()).toEqual({
      ...empty,
      status: {...empty.status, processedCellCount: 0, wholeGridIterationCount: 0}
    });
    // Replay with a blocked seed and live neighbor to catch both ignored masks and stale arrivals.
    run.update(blocked, edgeSeeds);
    run.submit();
    const masked = propagateOnCPU(grid.width, grid.height, blocked, edgeSeeds, budget);
    expect(await run.read()).toEqual({
      ...masked,
      status: {...masked.status, ...getOracleWorkCounts(masked.activeCounts, mask.length, mode)}
    });
  }
});

it('publishes fresh seeds at zero budget and preserves the pending frontier at exhaustion', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = {width: 3, height: 3};
  const mask = new Uint32Array(9).fill(1);
  const seeds = Uint32Array.of(1, 1, 1, 1, 0, 0, 1, 0, 0);
  for (const budget of [0, 2, 4]) {
    const run = createPropagationRun(
      device,
      onTestFinished,
      grid,
      mask,
      seeds,
      budget,
      'active-set'
    );
    run.submit();
    const expected = propagateOnCPU(grid.width, grid.height, mask, seeds, budget);
    expect(await run.read()).toEqual({
      ...expected,
      status: {
        ...expected.status,
        processedCellCount: expected.status.activeCellCount,
        wholeGridIterationCount: 0
      }
    });
  }
});

it('matches dense pull and emits exact indirect records for live and empty rounds', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = {width: 67, height: 3};
  const mask = new Uint32Array(grid.width * grid.height).fill(1);
  // The two boundary rows activate the middle. Active counts 134 and 67 both cross a group boundary.
  const seeds = Uint32Array.from(mask, (_, cell) => Number(Math.floor(cell / grid.width) !== 1));
  const run = createPropagationRun(
    device,
    onTestFinished,
    grid,
    mask,
    seeds,
    4,
    'active-set',
    true
  );
  run.submit();
  const expected = propagateOnCPU(grid.width, grid.height, mask, seeds, 4);
  expect(expected.activeCounts).toEqual([134, 67, 0, 0]);
  expect(await run.read()).toEqual({
    ...expected,
    status: {...expected.status, processedCellCount: 201, wholeGridIterationCount: 0}
  });
  expect(await run.readDispatchRecords()).toEqual([
    [3, 1, 1],
    [2, 1, 1],
    [0, 1, 1],
    [0, 1, 1]
  ]);
});

it('keeps a blocked cell unreached when two active neighbors try to activate it', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = {width: 3, height: 1};
  const mask = Uint32Array.of(1, 0, 1);
  const run = createPropagationRun(device, onTestFinished, grid, mask, mask, 3, 'active-set');
  run.submit();
  const expected = propagateOnCPU(grid.width, grid.height, mask, mask, 3);
  expect(expected.arrivals).toEqual([0, 0xffffffff, 0]);
  expect(expected.activeCounts).toEqual([2, 0, 0]);
  expect(await run.read()).toEqual({
    ...expected,
    status: {...expected.status, processedCellCount: 2, wholeGridIterationCount: 0}
  });
});

it('schedules a non-grid expansion through the reusable bounded frontier helper', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const resources: {destroy(): void}[] = [];
  onTestFinished(() => {
    for (const resource of resources.reverse()) resource.destroy();
  });
  const seeds = createInputBuffer(device, Uint32Array.of(0, 0, 1, 0, 1, 0, 0, 0, 1));
  resources.push(seeds);
  const maximumIterations = 5;
  const rounds = createIterationDestinations((name, length) => {
    const buffer = createOutputBuffer(device, length);
    resources.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, 'uint32')};
  }, maximumIterations);
  graph.add(
    createGPUActiveSetIterations(graph, {
      id: 'halve-even-active-rows',
      seedMask: importGraphBuffer(graph, 'seeds', seeds, 'uint32'),
      maximumIterations,
      output: rounds.output,
      expansion: {
        body: `if (activeRow > 1u && activeRow % 2u == 0u) { appendActiveSetRow(activeRow / 2u); }`
      }
    })
  );
  const compiled = graph.compile();
  resources.push(compiled);
  submitGraph(device, compiled);
  // {2,4,8} -> {1,2,4} -> {1,2} -> {1} -> {}, with no expansion of an empty list.
  expect(await rounds.read()).toEqual({
    activeCounts: [3, 3, 2, 1, 0],
    status: {
      iterationCount: 4,
      converged: 1,
      iterationLimitReached: 0,
      activeCellCount: 9,
      processedCellCount: 9,
      wholeGridIterationCount: 0
    }
  });
});

it('enqueues a cell only once when four neighbors contribute in the same round', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = {width: 3, height: 3};
  const mask = new Uint32Array(9).fill(1);
  const seeds = Uint32Array.of(0, 1, 0, 1, 0, 1, 0, 1, 0);
  const run = createPropagationRun(device, onTestFinished, grid, mask, seeds, 3, 'active-set');
  run.submit();
  const expected = propagateOnCPU(grid.width, grid.height, mask, seeds, 3);
  expect(expected.arrivals).toEqual([1, 0, 1, 0, 1, 0, 1, 0, 1]);
  expect(expected.activeCounts).toEqual([4, 5, 0]);
  expect(await run.read()).toEqual({
    ...expected,
    status: {...expected.status, processedCellCount: 9, wholeGridIterationCount: 0}
  });
});
