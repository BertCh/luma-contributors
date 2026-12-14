// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it, vi} from 'vitest';
import {acquireColumn} from '../src/statistics/columns';
import {createGlobalSpatialStatisticsSession} from '../src/statistics/global';
import type {PolygonDataset} from '../src/statistics/types';
import {acquireContiguityWeights} from '../src/statistics/weights';

function createChainWithIsland(): PolygonDataset {
  const positions = [0, 1, 2, 3, 6];
  const offsets = Uint32Array.from({length: positions.length + 1}, (_, index) => index);
  return {
    count: positions.length,
    vertices: Float32Array.from(
      positions.flatMap(left => [left, 0, left + 1, 0, left + 1, 1, left, 1])
    ),
    ringOffsets: offsets.map(index => 4 * index),
    polygonOffsets: offsets,
    featureOffsets: offsets,
    columns: {value: new Float32Array([0, 1, 2, 3, 99])}
  };
}

it('computes global tests from resident inputs and only reads the requested summary once', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Global statistics require WebGPU');
  const data = createChainWithIsland();
  const session = await createGlobalSpatialStatisticsSession(device, data, 'rook');
  const resident = device.createBuffer({data: data.columns['value'], usage: Buffer.STORAGE});
  const inputReads = vi.spyOn(resident, 'readAsync');
  try {
    const result = await session.run(resident);
    expect(result.engine).toBe('WebGPU');
    const reads = vi.spyOn(result.summary, 'readAsync');
    const repeated = await session.run(resident);
    expect(repeated.summary).toBe(result.summary);
    expect(reads).not.toHaveBeenCalled();
    await expect(result.readSummary()).rejects.toThrow('no longer current');
    const [first, second] = await Promise.all([repeated.readSummary(), repeated.readSummary()]);
    expect(second).toBe(first);
    expect(reads).toHaveBeenCalledExactlyOnceWith(0, 96);
    expect(inputReads).not.toHaveBeenCalled();

    // The island contributes neither to the moments nor to the weights. For the chain the
    // symmetrized pair masses are 1.5, 1, 1.5 and the sum of squared deviations is 5.
    expect(first.engine).toBe('WebGPU');
    expect(first.count).toBe(4);
    expect(first.islandCount).toBe(1);
    expect(first.mean).toBeCloseTo(1.5, 5);
    expect(first.variance).toBeCloseTo(1.25, 5);
    expect(first.moran.statistic).toBeCloseTo(2 / 5, 5);
    expect(first.geary.statistic).toBeCloseTo(3 / 10, 5);
    // S0 = 4, S1 = 5.5, S2 = 17. Randomization moments use all 24 orderings of [0,1,2,3].
    expect(first.moran.expected).toBeCloseTo(-1 / 3, 5);
    expect(first.moran.varianceNormality).toBeCloseTo(31 / 180, 5);
    expect(first.moran.varianceRandomization).toBeCloseTo(97 / 450, 5);
    expect(first.moran.zRandomization).toBeCloseTo(1.579508, 4);
    expect(first.moran.pRandomization).toBeCloseTo(0.11422, 4);
    expect(first.geary.expected).toBeCloseTo(1, 5);
    expect(first.geary.varianceNormality).toBeCloseTo(1 / 8, 5);
    expect(first.geary.varianceRandomization).toBeCloseTo(23 / 160, 5);
    expect(first.geary.zRandomization).toBeCloseTo(-1.846265, 4);
    expect(first.geary.pRandomization).toBeCloseTo(0.064854, 4);
    await expect(session.run(result.summary)).rejects.toThrow('alias');
    session.destroy();
    expect(result.summary.destroyed).toBe(true);
    expect(resident.destroyed).toBe(false);
    await expect(repeated.readSummary()).rejects.toThrow('no longer current');
    await expect(session.run(resident)).rejects.toThrow('unavailable');
  } finally {
    session.destroy();
    resident.destroy();
  }
}, 60000);

it('refreshes a host column without rebuilding shared topology and preserves undefined tests', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Global statistics require WebGPU');
  const data = createChainWithIsland();
  const topology = await acquireContiguityWeights(device, data, 'queen');
  const values = data.columns['value'];
  try {
    const session = await createGlobalSpatialStatisticsSession(device, data);
    try {
      const initial = await session.run(values);
      expect((await initial.readSummary()).moran.statistic).toBeCloseTo(0.4, 5);
      values.fill(1);
      const constant = await session.run(values);
      expect(constant.summary).toBe(initial.summary);
      const summary = await constant.readSummary();
      expect(summary.mean).toBeCloseTo(1);
      expect(summary.variance).toBeCloseTo(0);
      expect(summary.moran.statistic).toBeNaN();
      expect(summary.geary.statistic).toBeNaN();
      await expect(initial.readSummary()).rejects.toThrow('no longer current');
      await expect(session.run(topology.run().weights)).rejects.toThrow('alias');
    } finally {
      session.destroy();
    }
    expect(topology.run().weights.destroyed).toBe(false);
  } finally {
    topology.destroy();
  }
}, 60000);

it('refreshes retained input when rebinding and after replacing the global session', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Global statistics require WebGPU');
  const data = createChainWithIsland();
  const values = data.columns['value'];
  const host = acquireColumn(device, values, data.count);
  const downstream = acquireColumn(device, host.buffer, data.count);
  host.release();
  try {
    const session = await createGlobalSpatialStatisticsSession(device, data, 'rook');
    try {
      const initial = await session.run(values);
      expect((await initial.readSummary()).mean).toBeCloseTo(1.5);
      await session.run(values.slice());
      values.fill(7);
      const rebound = await session.run(values);
      expect((await rebound.readSummary()).mean).toBeCloseTo(7);
    } finally {
      session.destroy();
    }
    expect(downstream.buffer.destroyed).toBe(false);
    const replacement = await createGlobalSpatialStatisticsSession(device, data, 'rook');
    try {
      values.fill(9);
      const updated = await replacement.run(values);
      expect((await updated.readSummary()).mean).toBeCloseTo(9);
    } finally {
      replacement.destroy();
    }
  } finally {
    downstream.release();
  }
}, 60000);

it('retries a failed summary mapping shared by concurrent inspectors', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Global statistics require WebGPU');
  const data = createChainWithIsland();
  const session = await createGlobalSpatialStatisticsSession(device, data, 'rook');
  try {
    const result = await session.run(data.columns['value']);
    const error = new Error('transient summary mapping failure');
    const read = vi.spyOn(result.summary, 'readAsync').mockRejectedValueOnce(error);
    const first = result.readSummary();
    const second = result.readSummary();
    await Promise.all([expect(first).rejects.toBe(error), expect(second).rejects.toBe(error)]);
    expect(read).toHaveBeenCalledOnce();
    const [summary, shared] = await Promise.all([result.readSummary(), result.readSummary()]);
    expect(summary.count).toBe(4);
    expect(shared).toBe(summary);
    expect(await result.readSummary()).toBe(summary);
    expect(read).toHaveBeenCalledTimes(2);
  } finally {
    session.destroy();
  }
}, 60000);
