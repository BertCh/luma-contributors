// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {createTerrainFlowAccumulationNodes} from '../../../src/gpu-terrain/hydrology/terrain-flow-passes';
import {createRasterTimeSeriesHarness} from '../../gpu-raster/raster-time-series/raster-time-series-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {interpretD8Pull, makeSeededD8Chain, makeSeededD8Reentry} from './terrain-d8-pull-oracle';
import {
  makeD8PitFixture,
  makeD8ReentryFixture,
  runSeededD8Pages,
  runTerrainD8FixturePaged
} from './terrain-paged-d8-accumulation-fixture';

async function readResidentPull(
  device: Device,
  grid: GPURasterMetadata,
  flowDirections: Uint32Array,
  receivers: Uint32Array,
  runoff: Float32Array
) {
  const harness = createRasterTimeSeriesHarness(device);
  const length = flowDirections.length;
  try {
    const words = harness.output('words', 'uint32', length);
    const convergence = harness.output('converged', 'uint32', 1);
    const accumulation = harness.graph.createDataView(words.buffer, {format: 'float32', length});
    const elevation = harness.floats(
      Float32Array.from(flowDirections, code => (code === 0xffffffff ? NaN : 1))
    );
    // A runoff view of ones selects the same pull arithmetic as the unit-weight fallback on
    // a small fixed grid. A single 2^24 runoff value can also model a large upstream basin.
    const runoffView = harness.floats(runoff);
    const receiverView = harness.integers(receivers);
    const settings = harness.floats(Float32Array.of(1, 1, 0, 0));
    const result = await harness.run({
      getCommandNodes: graph =>
        createTerrainFlowAccumulationNodes(graph, {
          id: 'paged-d8-resident-pull',
          width: grid.width,
          height: grid.height,
          cellSizeMode: 'uniform',
          maximumIterations: length,
          elevation,
          receivers: receiverView,
          settings,
          runoff: runoffView,
          area: false,
          accumulation,
          converged: convergence
        })
    });
    expect(result['converged']).toEqual([1]);
    return Uint32Array.from(result['words']);
  } finally {
    harness.destroy();
  }
}

it.each([
  {name: 'tile re-entry', fixture: makeD8ReentryFixture(), tileSizes: [1, 3, 4]},
  {name: 'an eight-donor pit', fixture: makeD8PitFixture(), tileSizes: [1, 2, 3]}
])('matches the resident pull on every cell for $name', async ({fixture, tileSizes}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {grid, flowDirections} = fixture;
  const expected = interpretD8Pull(grid, flowDirections);
  const resident = await readResidentPull(
    device,
    grid,
    flowDirections,
    expected.receivers,
    new Float32Array(flowDirections.length).fill(1)
  );
  expect(resident).toEqual(expected.accumulationWords);
  for (const tileSize of tileSizes) {
    const paged = await runTerrainD8FixturePaged(grid, flowDirections, tileSize, 'pull');
    expect(paged.accumulationWords).toEqual(resident);
    expect(paged.cellCount).toEqual(expected.cellCount);
  }
});

it.each([
  {name: 'the retained two-seam chain', fixture: makeSeededD8Chain()},
  {name: 'a re-entry with the large east donor first', fixture: makeSeededD8Reentry(false)},
  {name: 'a re-entry with the large west donor last', fixture: makeSeededD8Reentry(true)}
])('checks host rounding and allowed resident words for $name', async ({fixture, name}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {grid, flowDirections, runoff} = fixture;
  const expected = interpretD8Pull(grid, flowDirections, runoff);
  const resident = await readResidentPull(device, grid, flowDirections, expected.receivers, runoff);
  const paged = await runSeededD8Pages(fixture);
  expect(paged.accumulationWords).toEqual(expected.accumulationWords);
  expect(paged.cellCount).toEqual(expected.cellCount);

  const differingCells: {cell: number; hostWord: string; residentWord: string}[] = [];
  const residentValues = new Float32Array(resident.buffer);
  for (let cell = 0; cell < flowDirections.length; cell++) {
    const count = expected.cellCount[cell];
    if (count <= 2 ** 24) {
      expect(resident[cell]).toBe(expected.accumulationWords[cell]);
      continue;
    }
    if (count === 16_777_217) {
      // The first downstream cell adds exactly two operands. WGSL allows either adjacent word.
      expect([0x4b800000, 0x4b800001]).toContain(resident[cell]);
    }
    // Every extra unit can add at most two at this magnitude, including upward rounding.
    expect(residentValues[cell]).toBeGreaterThanOrEqual(2 ** 24);
    expect(residentValues[cell]).toBeLessThanOrEqual(2 ** 24 + 2 * (count - 2 ** 24));
    if (resident[cell] !== expected.accumulationWords[cell]) {
      differingCells.push({
        cell,
        hostWord: expected.accumulationWords[cell].toString(16),
        residentWord: resident[cell].toString(16)
      });
    }
  }
  if (differingCells.length) {
    console.info(`Resident D8 pull word differences for ${name}`, differingCells);
  }
});
