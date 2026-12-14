// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {getMultipleTestingAdjustedPValues} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {expect, it, vi} from 'vitest';
import {createScatterRenderer} from '../src/charts/scatter-renderer';
import {createMoranSession} from '../src/statistics/gpu';
import type {PolygonDataset} from '../src/statistics/types';

function createGrid(size = 4): PolygonDataset {
  const count = size * size;
  const vertices: number[] = [];
  for (let row = 0; row < size; row++) {
    for (let column = 0; column < size; column++) {
      vertices.push(column, row, column + 1, row, column + 1, row + 1, column, row + 1);
    }
  }
  const offsets = Uint32Array.from({length: count + 1}, (_, index) => index);
  return {
    count,
    vertices: Float32Array.from(vertices),
    ringOffsets: offsets.map(index => 4 * index),
    polygonOffsets: offsets,
    featureOffsets: offsets,
    columns: {}
  };
}

it('reuses GPU weights and outputs, returns ungated quadrants and adjusts only defined tests', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Local Moran requires WebGPU');
  const data = createGrid();
  const session = await createMoranSession(device, data, 'queen');
  const values = Float32Array.from({length: data.count}, (_, index) => index);
  let release: (() => void) | undefined;
  try {
    const result = await session.run(values);
    expect(result.engine).toBe('WebGPU');
    expect(Array.from(await result.readNeighbors(5))).toEqual([0, 1, 2, 4, 6, 8, 9, 10]);
    const row = await result.readRow(5);
    // Mean = 7.5, sum of squared deviations = 340, eight neighbors with mean 5.
    expect(row.spatialLag).toBeCloseTo(-2.5);
    expect(row.localI).toBeCloseTo((15 * 2.5 ** 2) / 340);
    expect(row.quadrant).toBe(3);
    const corner = await result.readRow(0);
    expect(corner.neighborCount).toBe(3);
    expect(corner.quadrant).toBe(3);
    expect(corner.pValue).toBeNaN();
    expect(corner.adjustedPValue).toBeNaN();

    const bytes = await result.pValues.readAsync();
    const probabilities = new Float32Array(bytes.buffer, bytes.byteOffset, data.count);
    expect(probabilities.filter(Number.isFinite)).toHaveLength(12);
    expect(result.testedRowCount).toBe(12);
    const adjusted = getMultipleTestingAdjustedPValues(probabilities, 'benjamini-hochberg');
    expect(row.adjustedPValue).toBeCloseTo(adjusted[5], 5);
    await expect(result.readRow(-1)).rejects.toThrow(RangeError);
    await expect(result.readNeighbors(data.count)).rejects.toThrow(RangeError);
    await expect(session.run(new Float32Array(2))).rejects.toThrow('16 values');

    release = result.retain();
    const reversed = await session.run(values.map(value => -value));
    expect(reversed.neighbors).toBe(result.neighbors);
    expect(reversed.localI).toBe(result.localI);
    expect((await reversed.readRow(5)).quadrant).toBe(1);
    await expect(result.readRow(5)).rejects.toThrow('no longer current');

    values[0] = Number.NaN;
    const masked = await session.run(values);
    expect(masked.values).toBe(result.values);
    expect((await masked.readRow(0)).localI).toBeNaN();
    expect((await masked.readRow(5)).neighborCount).toBe(7);
    expect(await masked.readNeighbors(5)).toHaveLength(8);
    session.destroy();
    await expect(masked.readRow(0)).rejects.toThrow('no longer current');
    await expect(session.run(values)).rejects.toThrow('unavailable');
  } finally {
    release?.();
    session.destroy();
  }
}, 60000);

it('keeps corrected Moran scores and lags when its published float32 mean rounds', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Local Moran requires WebGPU');
  const session = await createMoranSession(device, createGrid(2), 'queen');
  const values = Float32Array.of(16777216, 16777216, 16777218, 16777218);
  let release: (() => void) | undefined;
  try {
    const result = await session.run(values);
    release = result.retain();
    // These scores use the contributor's corrected centers [-1, -1, 1, 1].
    const rows = await Promise.all(Array.from(values, (_, index) => result.readRow(index)));
    for (const [index, row] of rows.entries()) {
      expect(row.localI).toBeCloseTo(-0.25, 6);
      expect(row.spatialLag).toBeCloseTo(index < 2 ? 1 / 3 : -1 / 3, 6);
      expect(row.quadrant).toBe(index < 2 ? 2 : 4);
    }
    session.destroy();
    expect(result.globalStatistics.destroyed).toBe(false);
    const bytes = await result.globalStatistics.readAsync();
    const moments = new Float32Array(bytes.buffer, bytes.byteOffset, 4);
    // The published mean rounds down. Subtracting just that word gives the legacy display x values.
    expect([...moments]).toEqual([4, 16777216, 1, 1]);
    expect([...values.map(value => value - moments[1])]).toEqual([0, 0, 2, 2]);
    release();
    expect(result.globalStatistics.destroyed).toBe(true);
  } finally {
    release?.();
    session.destroy();
  }
}, 60000);

it('draws the linked scatterplot from resident columns and picks one row on demand', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Local Moran requires WebGPU');
  const data = createGrid();
  const session = await createMoranSession(device, data, 'queen');
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width: 200px; height: 200px';
  document.body.append(canvas);
  let plot: ReturnType<typeof createScatterRenderer> | undefined;
  try {
    const values = Float32Array.from({length: data.count}, (_, index) => index);
    const result = await session.run(values);
    plot = createScatterRenderer(device, canvas);
    // Allow the secondary CanvasContext to receive its initial resize notification.
    await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
    const reads = [
      result.values,
      result.spatialLag,
      result.globalStatistics,
      result.quadrants,
      result.pValues,
      result.adjustedPValues
    ].map(buffer => vi.spyOn(buffer, 'readAsync'));
    try {
      expect(plot.draw({result})).toBe(true);
      // Row 5 has centered value = lag = -2.5. The half-axis spans 94px or 3σ.
      const offset = (2.5 / Math.sqrt(340 / 16) / 3) * (94 / 200);
      expect(await plot.pick({result}, 0.5 - offset, 0.5 + offset)).toBe(5);
      expect(await plot.pick({result, selected: 5, correction: 'none'}, 0, 0)).toBeNull();
      const reversed = await session.run(values.map(value => -value));
      expect(await plot.pick({result: reversed}, 0.5 + offset, 0.5 - offset)).toBe(5);
      for (const read of reads) expect(read).not.toHaveBeenCalled();
    } finally {
      for (const read of reads) read.mockRestore();
    }
  } finally {
    plot?.destroy();
    canvas.remove();
    session.destroy();
  }
}, 60000);

it('uses only shared edges for rook weights and rejects candidate truncation', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Local Moran requires WebGPU');
  const data = createGrid();
  const session = await createMoranSession(device, data, 'rook');
  try {
    const result = await session.run(new Float32Array(data.count).fill(4));
    expect(Array.from(await result.readNeighbors(5))).toEqual([1, 4, 6, 9]);
    expect((await result.readRow(5)).localI).toBeNaN();
  } finally {
    session.destroy();
  }

  // All 16 rows share five distinct vertices. Every directed pair is generated five
  // times, exceeding the intermediate budget even though all unique neighbors would fit.
  const pentagon = [0, 0, 2, 0, 2, 1, 1, 2, 0, 1];
  const overlapping = {
    ...data,
    vertices: Float32Array.from(Array(data.count).fill(pentagon).flat()),
    ringOffsets: data.featureOffsets.map(index => index * 5)
  };
  await expect(createMoranSession(device, overlapping, 'queen')).rejects.toThrow(
    'candidate pair capacity exceeded'
  );
}, 60000);

it('binds a borrowed GPU column per run, including in-place updates and switches to host data', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Local Moran requires WebGPU');
  const data = createGrid();
  const session = await createMoranSession(device, data, 'queen');
  const values = Float32Array.from({length: data.count}, (_, index) => index);
  // No COPY_SRC or COPY_DST: the input cannot be read back or rewritten.
  const resident = device.createBuffer({data: values, usage: Buffer.STORAGE});
  const mutable = device.createBuffer({data: values, usage: Buffer.STORAGE | Buffer.COPY_DST});
  const short = device.createBuffer({byteLength: values.byteLength - 4, usage: Buffer.STORAGE});
  const vertexOnly = device.createBuffer({data: values, usage: Buffer.VERTEX});
  try {
    const first = await session.run(resident);
    expect(first.values).toBe(resident);
    expect((await first.readRow(5)).spatialLag).toBeCloseTo(-2.5);
    await expect(session.run(first.localI)).rejects.toThrow('alias');
    await expect(session.run(short)).rejects.toThrow('16 float32');
    await expect(session.run(vertexOnly)).rejects.toThrow('STORAGE');
    short.destroy();
    await expect(session.run(short)).rejects.toThrow('live buffer');

    const second = await session.run(mutable);
    expect(second.values).toBe(mutable);
    expect(second.neighbors).toBe(first.neighbors);
    expect(second.localI).toBe(first.localI);
    mutable.write(values.map(value => -value));
    const updated = await session.run(mutable);
    expect((await updated.readRow(5)).spatialLag).toBeCloseTo(2.5);

    const host = await session.run(values);
    expect(host.values).not.toBe(mutable);
    expect((await host.readRow(5)).spatialLag).toBeCloseTo(-2.5);
    const rebound = await session.run(mutable);
    expect((await rebound.readRow(5)).spatialLag).toBeCloseTo(2.5);
    expect((await session.run(values)).values).toBe(host.values);
    session.destroy();
    expect(host.values.destroyed).toBe(true);
    expect(resident.destroyed).toBe(false);
    expect(mutable.destroyed).toBe(false);
  } finally {
    session.destroy();
    resident.destroy();
    mutable.destroy();
    short.destroy();
    vertexOnly.destroy();
  }
}, 60000);

it('runs seeded two-sided conditional permutations and adjusts the pseudo-p values once', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Local Moran requires WebGPU');
  const data = createGrid();
  await expect(createMoranSession(device, data, 'queen', -1)).rejects.toThrow('permutationCount');
  const session = await createMoranSession(device, data, 'queen', 99);
  try {
    const values = Float32Array.from({length: data.count}, (_, index) => index);
    const result = await session.run(values);
    const bytes = await result.pValues.readAsync();
    const probabilities = new Float32Array(bytes.buffer, bytes.byteOffset, data.count);
    // With 99 draws, two-sided pseudo-p values are multiples of 2/100. Corner rows
    // have only three neighbors and are included by permutation inference.
    for (const probability of probabilities) {
      expect(probability).toBeGreaterThanOrEqual(Math.fround(0.02));
      expect(probability).toBeLessThanOrEqual(1);
      expect(probability * 50).toBeCloseTo(Math.round(probability * 50), 4);
    }
    expect(probabilities.some(probability => probability < 1)).toBe(true);
    const adjusted = getMultipleTestingAdjustedPValues(probabilities, 'benjamini-hochberg');
    const row = await result.readRow(5);
    expect(row.localI).toBeCloseTo((15 * 2.5 ** 2) / 340);
    expect(row.quadrant).toBe(3);
    expect(row.adjustedPValue).toBeCloseTo(adjusted[5], 5);
    const replay = await session.run(values);
    expect(await replay.pValues.readAsync()).toEqual(bytes);
    values[0] = Number.NaN;
    expect((await (await session.run(values)).readRow(0)).pValue).toBeNaN();
  } finally {
    session.destroy();
  }
}, 60000);

it('shares only immutable topology across distinct sessions until the final release', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Local Moran requires WebGPU');
  const data = createGrid();
  const [first, second] = await Promise.all([
    createMoranSession(device, data, 'queen'),
    createMoranSession(device, data, 'queen')
  ]);
  try {
    const values = Float32Array.from({length: data.count}, (_, index) => index);
    const left = await first.run(values);
    const right = await second.run(values.map(value => -value));
    expect(left.neighbors).toBe(right.neighbors);
    expect(left.localI).not.toBe(right.localI);
    await expect(second.run(left.offsets)).rejects.toThrow('alias');
    const releaseLayer = left.retain();
    first.destroy();
    expect(left.localI.destroyed).toBe(false);
    await expect(left.readRow(5)).rejects.toThrow('no longer current');
    releaseLayer();
    releaseLayer();
    expect(left.localI.destroyed).toBe(true);
    expect(left.retain).toThrow('released');
    expect(right.neighbors.destroyed).toBe(false);
    expect((await right.readRow(5)).quadrant).toBe(1);
    second.destroy();
    expect(right.neighbors.destroyed).toBe(true);
  } finally {
    first.destroy();
    second.destroy();
  }
}, 60000);
