// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {createElement} from 'react';
import {createRoot} from 'react-dom/client';
import {expect, it, vi} from 'vitest';
import {createMoranSession} from '../src/statistics/gpu';
import {useAnalysisRow, useGlobalSpatialSummary} from '../src/statistics/local-moran';
import type {PolygonDataset} from '../src/statistics/types';

function packSquares(origins: readonly [number, number][]): PolygonDataset {
  const offsets = Uint32Array.from({length: origins.length + 1}, (_, index) => index);
  return {
    count: origins.length,
    vertices: Float32Array.from(
      origins.flatMap(([left, bottom]) => [
        left,
        bottom,
        left + 1,
        bottom,
        left + 1,
        bottom + 1,
        left,
        bottom + 1
      ])
    ),
    featureOffsets: offsets,
    polygonOffsets: offsets,
    ringOffsets: offsets.map(index => 4 * index),
    columns: {}
  };
}

it.each([
  'synchronous throw',
  'rejected promise'
] as const)('publishes an unprintable inspector error from a %s', async mode => {
  const cause: object = Object.create(null);
  function read(): Promise<never> {
    if (mode === 'synchronous throw') throw cause;
    return Promise.reject(cause);
  }
  const rowSource = {readRow: read};
  const summarySource = {summary: {} as Buffer, readSummary: read};
  function Inspectors() {
    const row = useAnalysisRow(rowSource, 0);
    const summary = useGlobalSpatialSummary(summarySource);
    return [row?.error, summary?.error]
      .map(error => (error?.cause === cause ? error.message : 'Waiting for read'))
      .join(' | ');
  }
  const rootElement = document.createElement('div');
  const root = createRoot(rootElement);
  try {
    root.render(createElement(Inspectors));
    await vi.waitFor(() =>
      expect(rootElement.textContent).toBe(
        'Analysis failed with an unprintable error | Analysis failed with an unprintable error'
      )
    );
  } finally {
    root.unmount();
  }
});

it('reports zero analytic tests in a rook plus while preserving defined Moran scores', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Local Moran requires WebGPU');
  const data = packSquares([
    [1, 1],
    [0, 1],
    [2, 1],
    [1, 0],
    [1, 2]
  ]);
  const session = await createMoranSession(device, data, 'rook');
  try {
    const result = await session.run(Float32Array.of(5, 1, 2, 3, 4));
    expect(result.testedRowCount).toBe(0);
    const center = await result.readRow(0);
    expect(center.neighborCount).toBe(4);
    expect(center.localI).toBeCloseTo(-0.4);
    expect(center.pValue).toBeNaN();
    const outer = await result.readRow(1);
    expect(outer.neighborCount).toBe(1);
    expect(outer.localI).toBeCloseTo(-1.6);
    expect(outer.pValue).toBeNaN();
  } finally {
    session.destroy();
  }
}, 60000);

it('rejects nonconstant permutation underflow and accepts constant and empty populations', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Local Moran requires WebGPU');
  const data = packSquares([
    [0, 0],
    [1, 0],
    [1, 1],
    [0, 1]
  ]);
  const session = await createMoranSession(device, data, 'rook', 9);
  const small = 2 ** -80;
  try {
    await expect(session.run(Float32Array.of(-small, small, -small, small))).rejects.toThrow(
      'permutation inference is incomplete'
    );
    const constant = await session.run(Float32Array.of(2, 2, 2, 2));
    expect(constant.testedRowCount).toBe(0);
    expect((await constant.readRow(0)).pValue).toBeNaN();
    const empty = await session.run(new Float32Array(data.count).fill(NaN));
    expect(empty.testedRowCount).toBe(0);
    expect((await empty.readRow(0)).pValue).toBeNaN();
  } finally {
    session.destroy();
  }
}, 60000);
