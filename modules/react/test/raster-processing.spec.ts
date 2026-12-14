// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it, vi} from 'vitest';
import {createLayer, getInputKind, loadLayers, saveLayers} from '../src/workspace/session';
import {getToolDefaults} from '../src/workspace/processing/parameters';
import {rasterTools} from '../src/workspace/processing/raster';
import {gridPolygon} from '../src/workspace/processing/raster-grid';
import {getResultEngine, processingTools, runTool} from '../src/workspace/processing/registry';
import type {MapFeature} from '../src/map/features';
import type {ToolValues} from '../src/workspace/processing/types';

it('runs geographic terrain derivatives and masked spectral indices on user cell layers', async () => {
  const layer = createLayer(
    {
      name: 'gradient',
      features: Array.from(
        {length: 25},
        (_, index): MapFeature => ({
          type: 'Feature',
          geometry: gridPolygon([0, -0.025, 0.05, 0.025], 5, 5, index),
          properties: {height: (index % 5) * 1112, 'Near infrared': index ? 3 : null, Red: 1}
        })
      )
    },
    'terrain'
  );
  const input = {
    layer,
    layers: [layer],
    rows: layer.features.map((_, index) => index),
    kind: layer.kind
  };
  async function evaluate(id: string) {
    const tool = rasterTools.find(entry => entry.id === id)!;
    const values = getToolDefaults(tool, input);
    return tool.run({...input, values, signal: new AbortController().signal});
  }
  const terrain = await evaluate('terrain-derivatives');
  expect(terrain.features[12].properties['Slope']).toBeCloseTo(45, 0);
  expect(terrain.features[12].properties['Aspect']).toBeCloseTo(270, 1);
  expect(terrain.features[12].properties['Hillshade']).toBeGreaterThan(0.8);
  const indices = await evaluate('band-math');
  expect(indices.features[0].properties['Normalized difference']).toBeNull();
  expect(indices.features[12].properties['Normalized difference']).toBeCloseTo(0.5, 5);
}, 60000);

it('preserves the mixed point lattice and published layout across CPU worker runs', async () => {
  const features: MapFeature[] = [1, 0].flatMap(latitude =>
    [0, 1, 2].map((longitude, column) => ({
      type: 'Feature',
      geometry: {type: 'Point', coordinates: [longitude, latitude]},
      properties: {value: [1, 5, 9][column]}
    }))
  );
  features.push({
    type: 'Feature',
    geometry: gridPolygon([3, 4, 5, 6], 1, 1, 0),
    properties: {}
  });
  const layer = createLayer({name: 'Mixed grid', features}, 'mixed');
  const rows = [0, 2, 3, 5];
  const source = {layer, rows, kind: getInputKind(layer, rows), layers: [layer]};
  const signal = new AbortController().signal;
  const fill = processingTools.find(tool => tool.id === 'raster-fill')!;
  const filled = await runTool(fill, {
    ...source,
    engine: 'CPU',
    signal,
    values: getToolDefaults(fill, source, {field: 'value'})
  });
  expect(getResultEngine(filled)).toBe('CPU');
  const published = createLayer(filled, 'published');
  const next = {
    layer: published,
    rows: published.features.map((_, row) => row),
    kind: published.kind,
    layers: [published]
  };
  const focal = processingTools.find(tool => tool.id === 'raster-focal')!;
  const output = await runTool(focal, {
    ...next,
    engine: 'CPU',
    signal,
    values: getToolDefaults(focal, next, {field: 'Filled'})
  });
  expect(getResultEngine(output)).toBe('CPU');
  expect(output.features.map(feature => feature.properties['Focal mean'])).toEqual([1, 9, 1, 9]);
}, 60000);

it('uses the stored Calculate precision in CPU exposure and contours after reopening', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Raster processing requires WebGPU');
  const features: MapFeature[] = [1, 0].flatMap(latitude =>
    [0, 1, 2].map((longitude, column) => ({
      type: 'Feature',
      geometry: {type: 'Point', coordinates: [longitude, latitude]},
      properties: {Numerator: [7, 0, 1][column], Denominator: 10}
    }))
  );
  const layer = createLayer({name: 'Measurements', features}, 'source');
  const signal = new AbortController().signal;
  const calculate = processingTools.find(tool => tool.id === 'calculate')!;
  const result = await runTool(calculate, {
    layer,
    layers: [layer],
    rows: [0, 1, 2, 3, 4, 5],
    kind: layer.kind,
    device,
    signal,
    engine: 'WebGPU',
    values: {field: 'Ratio', left: 'Numerator', operator: 'divide', right: 'Denominator'}
  });
  expect(result.features[0].properties['Ratio']).toBe(Math.fround(0.7));
  const [loaded] = loadLayers(saveLayers([createLayer(result, 'published')]));
  const zones = createLayer(
    {
      name: 'Exposure zone',
      features: [
        {type: 'Feature', geometry: gridPolygon([-0.5, -0.5, 2.5, 1.5], 1, 1, 0), properties: {}}
      ]
    },
    'zones'
  );
  const input = {
    layer: loaded,
    layers: [loaded, zones],
    kind: loaded.kind,
    signal,
    engine: 'CPU'
  } as const;
  const exposure = await runTool(processingTools.find(tool => tool.id === 'raster-zones')!, {
    ...input,
    rows: [3, 0, 2],
    values: {field: 'Ratio', threshold: 0.7, zones: zones.id}
  });
  expect(exposure.features[0].properties['Above threshold']).toBe(2);
  await expect(
    runTool(processingTools.find(tool => tool.id === 'raster-contours')!, {
      ...input,
      rows: [1, 2, 4, 5],
      values: {field: 'Ratio', mode: 'single', level: 0.1}
    })
  ).rejects.toThrow(/No contour lines crossed/);
}, 60000);

it('uses the supplied WebGPU device and masks decimal float32 no-data in both raster tools', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Raster processing requires WebGPU');
  const sentinel = -9999.9;
  const storedSentinel = Math.fround(sentinel);
  const layer = createLayer(
    {
      name: 'Float32 samples',
      features: Array.from(
        {length: 25},
        (_, index): MapFeature => ({
          type: 'Feature',
          geometry: gridPolygon([0, 0, 0.05, 0.05], 5, 5, index),
          properties: {
            height: index === 0 ? storedSentinel : index % 5,
            first: index === 0 ? storedSentinel : 0.1,
            second: index === 1 ? storedSentinel : 0
          }
        })
      )
    },
    'float32'
  );
  const input = {
    layer,
    layers: [layer],
    rows: layer.features.map((_, index) => index),
    kind: layer.kind,
    device,
    signal: new AbortController().signal
  };
  async function evaluate(id: string, overrides: ToolValues) {
    const tool = rasterTools.find(entry => entry.id === id)!;
    return tool.run({...input, values: getToolDefaults(tool, input, overrides)});
  }
  const submissions = vi.spyOn(device, 'submit');
  const destroy = vi.spyOn(device, 'destroy');
  try {
    const relief = await evaluate('terrain-derivatives', {field: 'height', noDataValue: sentinel});
    expect(relief.features[0].properties['Slope']).toBeNull();
    expect(relief.features[12].properties['Slope']).toBeGreaterThan(0);
    expect(submissions).toHaveBeenCalled();
    submissions.mockClear();

    const mask = await evaluate('band-math', {
      field: 'first',
      second: 'second',
      operation: 'subtract',
      noDataValue: sentinel,
      classify: true,
      threshold: 0.1
    });
    expect(mask.features.slice(0, 3).map(feature => feature.properties['Mask'])).toEqual([
      null,
      null,
      0
    ]);
    expect(submissions).toHaveBeenCalled();
    expect(destroy).not.toHaveBeenCalled();

    const allocate = device.createBuffer.bind(device);
    let bufferCount = 0;
    let releaseOperand: (() => void) | undefined;
    let operandReleased = false;
    const createBuffer = vi.spyOn(device, 'createBuffer').mockImplementation(props => {
      const buffer = allocate(props);
      const ordinal = bufferCount++;
      if (ordinal < 2) {
        const release = buffer.destroy.bind(buffer);
        if (ordinal === 1) releaseOperand = release;
        vi.spyOn(buffer, 'destroy').mockImplementation(() => {
          release();
          if (ordinal === 0) throw new Error('Injected input destructor failure');
          operandReleased = true;
        });
      }
      return buffer;
    });
    try {
      await expect(
        evaluate('band-math', {
          field: 'first',
          second: 'second',
          operation: 'subtract',
          noDataValue: sentinel
        })
      ).rejects.toThrow(/resource cleanup failed/);
      expect(operandReleased).toBe(true);
    } finally {
      createBuffer.mockRestore();
      if (!operandReleased) releaseOperand?.();
    }
  } finally {
    submissions.mockRestore();
    destroy.mockRestore();
  }
}, 60000);
