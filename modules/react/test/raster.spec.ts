// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {makeGPURasterMetadata} from '@luma-contributors/analysis/raster-analysis';
import {createElement, StrictMode} from 'react';
import {flushSync} from 'react-dom';
import {createRoot} from 'react-dom/client';
import {expect, it, vi} from 'vitest';
import {Analysis} from '../src/core/analysis';
import {
  createRasterAnalysisSession,
  rasterAnalysisPipeline,
  useRasterAnalysis,
  type RasterStep
} from '../src/raster';

async function readFixture(buffer: Buffer) {
  const bytes = await buffer.readAsync();
  return [...new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4)];
}

it('encodes a normalized difference, median and conditional in one submission with a retained final band', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Raster analysis requires WebGPU');
  const grid = makeGPURasterMetadata({width: 3, height: 3});
  const values = device.createBuffer({
    usage: Buffer.STORAGE,
    data: Float32Array.of(3, 3, 3, 3, 1, 3, 3, 3, -9999)
  });
  const red = device.createBuffer({usage: Buffer.STORAGE, data: new Float32Array(9).fill(1)});
  const replaceRed = device.createBuffer({
    usage: Buffer.STORAGE,
    data: new Float32Array(9).fill(3)
  });
  const steps = (operand: Buffer, threshold: number): RasterStep[] => [
    {kind: 'arithmetic', operation: 'normalizedDifference', operand},
    {kind: 'rank', radius: 1, noDataPolicy: 'ignore'},
    {kind: 'conditional', threshold}
  ];
  const session = await createRasterAnalysisSession(device, {
    grid,
    noDataValue: -9999,
    steps: steps(red, 0.4)
  });
  const reads = vi.spyOn(values, 'readAsync');
  const submits = vi.spyOn(device, 'submit');
  try {
    const encoder = device.createCommandEncoder();
    const first = session.encode(encoder, {values, steps: steps(red, 0.4)});
    expect(first.isCurrent()).toBe(true);
    expect(submits).not.toHaveBeenCalled();
    device.submit(encoder.finish());
    expect(submits).toHaveBeenCalledOnce();
    expect(await readFixture(first.values)).toEqual([1, 1, 1, 1, 1, 1, 1, 1, Number.NaN]);
    const second = session.run({values, steps: steps(replaceRed, 0.1)});
    expect(first.isCurrent()).toBe(false);
    expect(second.isCurrent()).toBe(true);
    expect(second.values).toBe(first.values);
    expect(await readFixture(second.values)).toEqual([0, 0, 0, 0, 0, 0, 0, 0, Number.NaN]);
    expect(reads).not.toHaveBeenCalled();
    expect(() => session.run({values: first.values, steps: steps(red, 0)})).toThrow('alias');
    expect(second.isCurrent()).toBe(false);
    expect(() =>
      session.run({values, steps: [{kind: 'rank', radius: 1}, ...steps(red, 0).slice(1)]})
    ).toThrow('topology');
    const release = second.retain();
    session.destroy();
    expect(second.values.destroyed).toBe(false);
    release();
    release();
    expect(second.values.destroyed).toBe(true);
    expect(values.destroyed || red.destroyed || replaceRed.destroyed).toBe(false);
  } finally {
    reads.mockRestore();
    submits.mockRestore();
    session.destroy();
    values.destroy();
    red.destroy();
    replaceRed.destroy();
  }
}, 60000);

it('computes stack statistics and weighted suitability with explicit nodata handling', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Raster analysis requires WebGPU');
  const grid = makeGPURasterMetadata({width: 3, height: 1});
  const values = device.createBuffer({
    usage: Buffer.STORAGE,
    data: Float32Array.of(0, 4, -9999, 4, 2, 1)
  });
  const mean = {kind: 'statistics', statistic: 'mean', layerCount: 2} as const;
  const overlay = {
    kind: 'overlay',
    normalizeWeights: true,
    layers: [
      {weight: 1, inputMaximum: 4},
      {weight: 3, inputMaximum: 4}
    ]
  } as const;
  const doubled = {kind: 'arithmetic', operation: 'multiply', constantB: 2} as const;
  try {
    const aggregate = await createRasterAnalysisSession(device, {
      grid,
      noDataValue: -9999,
      steps: [mean, doubled]
    });
    try {
      const first = aggregate.run({values, steps: [mean, doubled]});
      expect(await readFixture(first.values)).toEqual([4, 6, 2]);
      const second = aggregate.run({values, steps: [{...mean, minimumValidCount: 2}, doubled]});
      expect(await readFixture(second.values)).toEqual([4, 6, Number.NaN]);
    } finally {
      aggregate.destroy();
    }
    const suitability = await createRasterAnalysisSession(device, {
      grid,
      noDataValue: -9999,
      steps: [overlay]
    });
    try {
      const first = suitability.run({values, steps: [overlay]});
      expect(await readFixture(first.values)).toEqual([0.75, 0.625, Number.NaN]);
      const second = suitability.run({values, steps: [{...overlay, noDataPolicy: 'ignore'}]});
      expect(await readFixture(second.values)).toEqual([0.75, 0.625, 0.25]);
    } finally {
      suitability.destroy();
    }
    await expect(
      createRasterAnalysisSession(device, {grid, steps: [doubled, mean]})
    ).rejects.toThrow('first step');
  } finally {
    values.destroy();
  }
}, 60000);

it('shares inline raster recipes and recompiles only when the graph shape changes', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Raster analysis requires WebGPU');
  const values = device.createBuffer({usage: Buffer.STORAGE, data: Float32Array.of(1)});
  const container = document.createElement('div');
  const root = createRoot(container);
  const create = vi.spyOn(rasterAnalysisPipeline, 'create');
  function Consumer({threshold, filtered}: {threshold: number; filtered: boolean}) {
    const steps: RasterStep[] = [{kind: 'conditional', threshold}];
    if (filtered) steps.push({kind: 'rank', radius: 0});
    const {result, error} = useRasterAnalysis({
      grid: {
        ...makeGPURasterMetadata({width: 1, height: 1}),
        coordinateReferenceSystem: {projectionJson: {datum: {name: 'local'}}}
      },
      values,
      steps
    });
    if (error) throw error;
    return result?.revision ?? null;
  }
  function render(threshold: number, filtered = false) {
    flushSync(() =>
      root.render(
        createElement(
          StrictMode,
          null,
          createElement(
            Analysis,
            {device},
            createElement(Consumer, {threshold, filtered}),
            createElement(Consumer, {threshold, filtered})
          )
        )
      )
    );
  }
  try {
    render(0.25);
    await vi.waitFor(() => expect(container.textContent).toBe('11'), {timeout: 20000});
    render(0.25);
    expect(container.textContent).toBe('11');
    render(0.5);
    await vi.waitFor(() => expect(container.textContent).toBe('22'));
    expect(create).toHaveBeenCalledOnce();
    render(0.5, true);
    await vi.waitFor(() => expect(container.textContent).toBe('11'), {timeout: 20000});
    expect(create).toHaveBeenCalledTimes(2);
  } finally {
    root.unmount();
    create.mockRestore();
    values.destroy();
  }
}, 60000);
