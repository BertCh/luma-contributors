// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it, vi} from 'vitest';
import {createLayer} from '../src/workspace/session';
import {getToolDefaults, getToolIssue} from '../src/workspace/processing/parameters';
import {processingTools, runTool} from '../src/workspace/processing/registry';
import {statisticsTools} from '../src/workspace/processing/statistics';
import {getRateFields} from '../src/workspace/processing/statistics-input';
import type {ToolValues} from '../src/workspace/processing/types';

const layer = createLayer(
  {
    name: 'Grid',
    features: Array.from({length: 17}, (_, index) => {
      const left = index === 16 ? 20 : index % 4;
      const bottom = Math.floor(index / 4);
      return {
        type: 'Feature',
        geometry: {
          type: 'Polygon',
          coordinates: [
            [
              [left, bottom],
              [left + 1, bottom],
              [left + 1, bottom + 1],
              [left, bottom + 1],
              [left, bottom]
            ]
          ]
        },
        properties: {Cases: index < 8 ? 1 : 50, Population: 100}
      };
    })
  },
  'grid'
);

async function run(id: string, settings: ToolValues = {}, selectedLayer = layer, device?: Device) {
  const input = {
    layer: selectedLayer,
    layers: [selectedLayer],
    rows: selectedLayer.features.map((_, index) => index),
    kind: selectedLayer.kind
  };
  const tool = statisticsTools.find(tool => tool.id === id)!;
  const values = {...getToolDefaults(tool, input), ...settings};
  expect(getToolIssue(tool, input, values)).toBeUndefined();
  return await tool.run({...input, values, signal: new AbortController().signal, device});
}

it('maps polygon tests, preserves island status and exposes global results', async () => {
  const global = await run('global-spatial', {criterion: 'rook'});
  // Four rows of four squares, with equal values above and below the middle boundary.
  // Rows at the boundary each have a single neighbor with the opposite sign.
  expect(global.table![0]['Statistic']).toBeCloseTo(1 - ((4 / 3 + 4 / 4) * 2) / 16, 4);
  expect(global.table![1]['Statistic']).toBeCloseTo(
    (15 / 16) * (1 - (global.table![0]['Statistic'] as number)),
    4
  );
  expect(global.summary).toContainEqual({
    label: 'float32Fields',
    value: JSON.stringify([
      'Global Moran’s I',
      'Global Geary’s C',
      'Global Moran p (randomization)',
      'Global Geary p (randomization)'
    ])
  });
  const local = await run('local-moran', {
    permutations: '99',
    correction: 'Bonferroni',
    alpha: '0.1'
  });
  expect(local.features[0].properties['Neighbors']).toBe(3);
  expect(local.features[0].properties['Local Moran’s I']).toBeGreaterThan(0);
  expect(local.features[0].properties['Pattern (Bonferroni 10%)']).toBeTruthy();
  expect(local.features[16].properties['Pattern (BH 5%)']).toBe('Untested');
  expect(local.features[16].properties['p-value']).toBeNull();
  const hot = await run('getis-ord', {permutations: '0'});
  expect(hot.features[0].properties['Gi* z-score']).toBeNull();
  expect(hot.features[5].properties['Gi* z-score']).toBeLessThan(0);
  const rateLayer = createLayer(
    {
      name: 'Rates grid',
      features: layer.features.map((feature, index) =>
        index === 1 ? {...feature, properties: {...feature.properties, Population: 0}} : feature
      )
    },
    'rates-grid'
  );
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Rate clusters require WebGPU');
  const rates = await run('rate-clusters', {permutations: '99'}, rateLayer, device);
  expect(rates.source).toContain('GPUEmpiricalBayesRates');
  expect(rates.features[0].properties['Smoothed per 1000']).toBeGreaterThan(10);
  expect(rates.features[0].properties['Local Moran’s I']).toBeGreaterThan(0);
  expect(rates.features[1].properties).toMatchObject({
    'Smoothed per 1000': null,
    'Local Moran’s I': null,
    'Pattern (BH 5%)': 'Untested'
  });
  expect(rates.features[2].properties['Smoothed per 1000']).toBeGreaterThan(10);
  expect(rates.summary).toContainEqual({label: 'Valid pairs', value: 16});
  const smoother = processingTools.find(tool => tool.id === 'rate-smoothing')!;
  const input = {
    layer: rateLayer,
    layers: [rateLayer],
    rows: rateLayer.features.map((_, index) => index),
    kind: rateLayer.kind
  };
  const values = getToolDefaults(smoother, input);
  const smoothed = await runTool(smoother, {
    ...input,
    values,
    engine: 'WebGPU',
    device,
    signal: new AbortController().signal
  });
  const rateFields = getRateFields(values);
  const extractRates = (features: typeof rates.features) =>
    features.map(feature => rateFields.map(field => feature.properties[field]));
  expect(extractRates(rates.features)).toEqual(extractRates(smoothed.features));
}, 120000);

function createRookLayer(
  positions: readonly (readonly [number, number])[],
  measures: readonly number[]
) {
  return createLayer(
    {
      name: 'Rook polygons',
      features: positions.map(([left, bottom], index) => ({
        type: 'Feature',
        geometry: {
          type: 'Polygon',
          coordinates: [
            [
              [left, bottom],
              [left + 1, bottom],
              [left + 1, bottom + 1],
              [left, bottom + 1],
              [left, bottom]
            ]
          ]
        },
        properties: {Measure: measures[index]}
      }))
    },
    'rook-polygons'
  );
}

it('uses the packed significance cutoff and leaves a borrowed statistics device alive', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Spatial statistics require WebGPU');
  const chain = createRookLayer(
    Array.from({length: 43}, (_, column) => [column, 0]),
    [0, 2, ...new Array<number>(41).fill(1)]
  );
  const destroy = vi.spyOn(device, 'destroy');
  try {
    const result = await run(
      'local-moran',
      {criterion: 'rook', permutations: '999', correction: 'Raw', alpha: '0.05'},
      chain,
      device
    );
    const properties = result.features[0].properties;
    const probability = Number(properties['p-value']);
    expect(probability).toBeCloseTo(0.05, 6);
    // Shader division may round differently on different WebGPU adapters.
    expect(properties['Pattern (Raw 5%)']).toBe(
      probability <= Math.fround(0.05) ? 'Low–high' : 'Not significant'
    );
    const saved = createLayer(result, 'saved-permutations');
    const filter = processingTools.find(tool => tool.id === 'filter')!;
    const expected = saved.features.filter(feature => {
      const selected = feature.properties['Selected p'];
      return typeof selected === 'number' && selected <= Math.fround(0.05);
    });
    for (const engine of ['CPU', 'WebGPU'] as const) {
      const filtered = runTool(filter, {
        layer: saved,
        layers: [saved],
        rows: saved.features.map((_, index) => index),
        kind: saved.kind,
        values: {field: 'Selected p', operator: 'atMost', value: '0.05'},
        engine,
        device,
        signal: new AbortController().signal
      });
      if (expected.length) expect((await filtered).features).toEqual(expected);
      else await expect(filtered).rejects.toThrow(/No features match/);
    }
    expect(destroy).not.toHaveBeenCalled();
  } finally {
    destroy.mockRestore();
  }
}, 120000);

it('keeps a significant zero Gi* score neutral', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Getis-Ord Gi* requires WebGPU');
  const chain = createRookLayer(
    Array.from({length: 64}, (_, column) => [column, 0]),
    [0, 2, ...new Array<number>(62).fill(1)]
  );
  const result = await run(
    'getis-ord',
    {criterion: 'rook', permutations: '999', correction: 'Raw', alpha: '0.05'},
    chain,
    device
  );
  const properties = result.features[0].properties;
  expect(properties['Gi* z-score']).toBe(0);
  expect(properties['p-value']).toBeCloseTo(0.038, 6);
  expect(properties['Pattern (Raw 5%)']).toBe('Not significant');
}, 120000);

it.each([
  {
    name: 'one connected pair and three islands',
    leftEdges: [0, 1, 3, 5, 7],
    measures: [1, 2, 3, 4, 5]
  },
  {
    name: 'equal connected values and a differing island',
    leftEdges: [0, 1, 2, 3, 5],
    measures: [1, 1, 1, 1, 5]
  }
])('rejects Gi* with undefined scores for $name', async ({leftEdges, measures}) => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Getis-Ord Gi* requires WebGPU');
  const polygons = createRookLayer(
    leftEdges.map(left => [left, 0]),
    measures
  );
  await expect(
    run('getis-ord', {criterion: 'rook', permutations: '999', correction: 'Raw'}, polygons, device)
  ).rejects.toThrow('No testable areas');
}, 120000);

it('preserves Local Moran scores below the analytic minimum and rejects a run with zero tests', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Local Moran requires WebGPU');
  const settings = {criterion: 'rook', permutations: '0'};
  const result = await run('local-moran', settings, layer, device);
  expect(result.features[0].properties).toMatchObject({
    Neighbors: 2,
    'p-value': null,
    'Pattern (BH 5%)': 'Untested'
  });
  expect(result.features[0].properties['Local Moran’s I']).toBeGreaterThan(0);
  expect(result.features[16].properties['Local Moran’s I']).toBeNull();
  expect(result.summary).toContainEqual({label: 'Tested', value: 4});
  const plus = createRookLayer(
    [
      [1, 1],
      [1, 0],
      [0, 1],
      [2, 1],
      [1, 2]
    ],
    [5, 1, 2, 3, 4]
  );
  await expect(run('local-moran', settings, plus, device)).rejects.toThrow('No testable areas');
}, 120000);
