// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {getMultipleTestingAdjustedPValues} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {createElement, StrictMode, useLayoutEffect} from 'react';
import {flushSync} from 'react-dom';
import {createRoot} from 'react-dom/client';
import {expect, it, vi} from 'vitest';
import {Analysis, type PipelineState} from '../src/core/analysis';
import {createMoranSession} from '../src/statistics/gpu';
import {
  createHotSpotSession,
  type HotSpotResult,
  HotSpots,
  useHotSpotRow
} from '../src/statistics/hot-spots';
import type {PolygonDataset} from '../src/statistics/types';

function createGrid(): PolygonDataset {
  const count = 16;
  const measure = Float32Array.from({length: count}, (_, index) => index);
  const vertices: number[] = [];
  for (let row = 0; row < 4; row++) {
    for (let column = 0; column < 4; column++) {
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
    columns: {measure}
  };
}

it('computes Gi* and shares the input and topology across statistics until the last binding retires', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Gi* requires WebGPU');
  const data = createGrid();
  const measure = data.columns['measure'];
  const session = await createHotSpotSession(device, data, 'queen');
  const moran = await createMoranSession(device, data, 'queen');
  let release: (() => void) | undefined;
  try {
    const first = await session.run(measure);
    expect(first.engine).toBe('WebGPU');
    const other = await moran.run(measure);
    expect(first.values).toBe(other.values);
    expect(first.neighbors).toBe(other.neighbors);
    expect(first.offsets).toBe(other.offsets);
    expect(first.pValues).not.toBe(other.pValues);
    expect(first).not.toHaveProperty('localI');
    moran.destroy();

    const row = await first.readRow(5);
    // Focal value and neighbor mean both equal 5, population mean 7.5 and variance 340/16.
    // The weights sum to 2 and their squares sum to 1 + 8(1/8)^2.
    const expected = -5 / Math.sqrt((340 / 16) * ((16 * 1.125 - 4) / 15));
    expect(row.neighborCount).toBe(8);
    expect(row.zScore).toBeCloseTo(expected, 5);
    expect(row.pValue).toBeCloseTo(0.261556, 4);
    const corner = await first.readRow(0);
    expect(corner.neighborCount).toBe(3);
    expect(corner.zScore).toBeNaN();
    expect(corner.pValue).toBeNaN();
    expect(corner.adjustedPValue).toBeNaN();
    await expect(first.readRow(-1)).rejects.toThrow(RangeError);
    await expect(session.run(first.zScores)).rejects.toThrow('alias');

    release = first.retain();
    const reversed = await session.run(measure.map(value => -value));
    expect(reversed.values).not.toBe(first.values);
    expect(reversed.retain).not.toBe(first.retain);
    expect(reversed.zScores).toBe(first.zScores);
    expect((await reversed.readRow(5)).zScore).toBeCloseTo(-expected, 5);
    await expect(first.readRow(5)).rejects.toThrow('no longer current');
    session.destroy();
    expect(reversed.values.destroyed).toBe(true);
    expect(first.values.destroyed).toBe(false);
    expect(first.zScores.destroyed).toBe(false);
    release();
    release();
    expect(first.values.destroyed).toBe(true);
    expect(first.zScores.destroyed).toBe(true);
    expect(first.neighbors.destroyed).toBe(true);
  } finally {
    release?.();
    moran.destroy();
    session.destroy();
  }
}, 60000);

it('tests three-neighbor corners by seeded conditional permutation and rejects negative input on GPU', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Gi* requires WebGPU');
  const data = createGrid();
  const session = await createHotSpotSession(device, data, 'queen', 99);
  // No COPY_SRC, so even error detection cannot read the input on the host.
  const resident = device.createBuffer({
    data: data.columns['measure'],
    usage: Buffer.STORAGE | Buffer.COPY_DST
  });
  try {
    const first = await session.run(resident);
    expect(first.values).toBe(resident);
    const corner = await first.readRow(0);
    expect(corner.neighborCount).toBe(3);
    expect(corner.zScore).toBeLessThan(0);
    const bytes = await first.pValues.readAsync();
    const probabilities = new Float32Array(bytes.buffer, bytes.byteOffset, data.count);
    expect(first.testedRowCount).toBe(data.count);
    for (const probability of probabilities) {
      expect(probability).toBeGreaterThanOrEqual(Math.fround(0.02));
      expect(probability).toBeLessThanOrEqual(1);
      expect(probability * 50).toBeCloseTo(Math.round(probability * 50), 4);
    }
    expect(probabilities.some(probability => probability < 1)).toBe(true);
    const adjusted = getMultipleTestingAdjustedPValues(probabilities, 'benjamini-hochberg');
    expect(corner.adjustedPValue).toBeCloseTo(adjusted[0], 5);
    const replay = await session.run(resident);
    expect(replay.retain).toBe(first.retain);
    expect(await replay.pValues.readAsync()).toEqual(bytes);
    resident.write(Float32Array.of(-1));
    await expect(session.run(resident)).rejects.toThrow('nonnegative');
    resident.write(Float32Array.of(Number.NaN));
    const masked = await session.run(resident);
    expect((await masked.readRow(0)).pValue).toBeNaN();
    expect((await masked.readRow(5)).neighborCount).toBe(7);
    session.destroy();
    expect(resident.destroyed).toBe(false);
  } finally {
    session.destroy();
    resident.destroy();
  }
}, 60000);

it('runs on demand in React and inspects only the selected row across rerenders', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Gi* requires WebGPU');
  const data = createGrid();
  const container = document.createElement('div');
  const root = createRoot(container);
  let current: PipelineState<HotSpotResult> | undefined;
  function Inspector({state, index}: {state: PipelineState<HotSpotResult>; index: number | null}) {
    useLayoutEffect(() => {
      current = state;
    }, [state]);
    const snapshot = useHotSpotRow(state.result, index);
    return snapshot?.row ? String(snapshot.row.neighborCount) : state.status;
  }
  function render(index: number | null, enabled = true) {
    flushSync(() =>
      root.render(
        createElement(
          StrictMode,
          null,
          createElement(
            Analysis,
            {device},
            createElement(HotSpots, {
              data,
              column: 'measure',
              criterion: 'rook',
              enabled,
              mode: 'manual',
              children: state => createElement(Inspector, {state, index})
            })
          )
        )
      )
    );
  }
  try {
    render(null);
    expect(container.textContent).toBe('idle');
    current?.run();
    await vi.waitFor(() => expect(current?.status).toBe('ready'), {timeout: 30000});
    const result = current?.result;
    if (!result) throw new Error('Expected a ready Gi* result');
    const read = vi.spyOn(result, 'readRow');
    render(null);
    expect(read).not.toHaveBeenCalled();
    render(5);
    await vi.waitFor(() => expect(container.textContent).toBe('4'));
    render(5);
    expect(read).toHaveBeenCalledExactlyOnceWith(5);
    render(null, false);
    expect(container.textContent).toBe('idle');
    await vi.waitFor(() => expect(result.zScores.destroyed).toBe(true));
  } finally {
    root.unmount();
  }
}, 60000);
