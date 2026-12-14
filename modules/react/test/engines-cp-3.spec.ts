// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {Device} from '@luma.gl/core/api';
import {beforeAll, expect, it} from 'vitest';
import {gridPolygon} from '../src/workspace/processing/raster-grid';
import {processingTools, runTool} from '../src/workspace/processing/registry';
import type {ToolValues} from '../src/workspace/processing/types';
import {loadMapProject, saveMapProject} from '../src/workspace/project';
import {createLayer, DEFAULT_FILTERS, type MapDataset} from '../src/workspace/session';

let device: Device;
beforeAll(async () => {
  const available = await getWebGPUTestDevice();
  if (!available) throw new Error('Spatial statistics parity requires WebGPU.');
  device = available;
});

function makeLayer(observations: readonly (number | null)[], width: number) {
  return createLayer(
    {
      name: 'Parity areas',
      summary: [{label: 'float32Fields', value: '["Population"]'}],
      features: observations.map((value, index) => {
        const left = index === observations.length - 1 ? 90 : index % width;
        const bottom = Math.floor(index / width);
        return {
          type: 'Feature',
          id: index,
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
          properties: {Value: value, Population: 100}
        };
      })
    },
    'parity-areas'
  );
}

const grid = [...new Array<number>(8).fill(1), ...new Array<number>(8).fill(50), 90];
const chain = [0, 2, ...new Array<number>(41).fill(1), 90];
const probabilityFields = ['p-value', 'BH adjusted p', 'Selected p'];
const globalFields = [
  'Global Moran’s I',
  'Global Geary’s C',
  'Global Moran p (randomization)',
  'Global Geary p (randomization)'
];
const rateFields = [
  'Expected events',
  'Excess risk',
  'Raw per 1000',
  'Smoothed per 1000',
  'Local rate weight'
];
const cases: {
  id: string;
  observations: readonly (number | null)[];
  width: number;
  options: ToolValues;
}[] = [
  {
    id: 'local-moran',
    observations: chain,
    width: chain.length,
    options: {
      criterion: 'rook',
      permutations: '999',
      correction: 'Raw',
      alpha: '0.1'
    }
  },
  {
    id: 'getis-ord',
    observations: grid,
    width: 4,
    options: {
      criterion: 'queen',
      permutations: '0',
      correction: 'BH'
    }
  },
  {
    id: 'global-spatial',
    observations: [1, 2, 3, 4, 5, null, 90],
    width: 7,
    options: {
      criterion: 'rook'
    }
  },
  {
    id: 'rate-clusters',
    observations: grid,
    width: 4,
    options: {
      criterion: 'queen',
      permutations: '0',
      correction: 'Bonferroni',
      cases: 'Value',
      population: 'Population',
      scale: '1000'
    }
  }
];

function compareRecord(
  actual: Record<string, unknown>,
  expected: Record<string, unknown>,
  rateCluster = false
) {
  expect(Object.keys(actual).sort()).toEqual(Object.keys(expected).sort());
  for (const [key, value] of Object.entries(expected)) {
    if (typeof value === 'number') {
      const measured = actual[key];
      expect(typeof measured, key).toBe('number');
      if (rateCluster && rateFields.includes(key)) {
        // The GPU forms (1 - weight) * pooledRate. Rounding the weight can move the
        // small smoothed result by a float32 step at the larger input rates' scale.
        const pooled =
          (1000 * Number(expected['Expected events'])) / Number(expected['Population']);
        const smoothingRoundoff =
          key === 'Smoothed per 1000'
            ? 2 * 2 ** -23 * Math.max(Number(expected['Raw per 1000']), pooled)
            : 0;
        const tolerance = Math.max(5e-6, Math.abs(value) * 1e-6, smoothingRoundoff);
        expect(Math.abs(Number(measured) - value), key).toBeLessThanOrEqual(tolerance);
      } else {
        expect(measured, key).toBeCloseTo(value, 5);
      }
    } else {
      expect(actual[key], key).toEqual(value);
    }
  }
}

function getDeclaredPrecision(dataset: MapDataset) {
  const entries = dataset.summary?.filter(item => item.label === 'float32Fields') ?? [];
  expect(entries).toHaveLength(1);
  return JSON.parse(String(entries[0].value)) as string[];
}

it.each(cases)('publishes the same $id dataset on CPU and WebGPU', async ({
  id,
  observations,
  width,
  options
}) => {
  const tool = processingTools.find(candidate => candidate.id === id);
  if (!tool?.engines?.CPU || !tool.engines.WebGPU)
    throw new Error('Expected both engines for ' + id);
  const layer = makeLayer(observations, width);
  const input = {
    layer,
    layers: [layer],
    rows:
      id === 'global-spatial'
        ? observations.map((_, index) => observations.length - 1 - index)
        : observations.map((_, index) => index),
    kind: layer.kind,
    values: {field: 'Value', alpha: '0.05', ...options},
    signal: new AbortController().signal
  };
  const cpu = await runTool(tool, {...input, engine: 'CPU'});
  const gpu = await runTool(tool, {...input, engine: 'WebGPU', device});
  expect(device.isLost).toBe(false);
  expect(cpu.summary?.[0]).toEqual({label: 'Engine', value: 'CPU'});
  expect(gpu.summary?.[0]).toEqual({label: 'Engine', value: 'WebGPU'});
  const displaySummary = (dataset: MapDataset) =>
    dataset.summary?.filter(item => item.label !== 'Engine' && item.label !== 'float32Fields');
  expect(displaySummary(cpu)).toEqual(displaySummary(gpu));
  expect(getDeclaredPrecision(cpu)).toEqual([
    'Population',
    ...(id === 'global-spatial' ? [] : probabilityFields)
  ]);
  expect(getDeclaredPrecision(gpu)).toEqual([
    'Population',
    ...(id === 'global-spatial'
      ? globalFields
      : [
          ...(id === 'rate-clusters' ? rateFields : []),
          id === 'getis-ord' ? 'Gi* z-score' : 'Local Moran’s I',
          ...probabilityFields
        ])
  ]);
  expect(cpu.name).toBe(gpu.name);
  if (id === 'rate-clusters') {
    expect(cpu.source).toContain('Global empirical Bayes with a clamped prior.');
    expect(gpu.source).toContain('WebGPU (GPUEmpiricalBayesRates, gpuExpression).');
    const method =
      layer.name +
      ' · queen adjacency, row-standardized. Two-sided analytic inference. Pattern (Bonferroni 5%).';
    expect(cpu.source?.endsWith(method)).toBe(true);
    expect(gpu.source?.endsWith(method)).toBe(true);
  } else {
    expect(cpu.source).toBe(gpu.source);
  }
  expect(cpu.style).toEqual(gpu.style);
  expect(cpu.features).toHaveLength(gpu.features.length);
  for (const [index, feature] of cpu.features.entries()) {
    expect(feature.id).toBe(gpu.features[index].id);
    expect(feature.geometry).toEqual(gpu.features[index].geometry);
    compareRecord(feature.properties, gpu.features[index].properties, id === 'rate-clusters');
  }
  expect(cpu.table).toHaveLength(gpu.table?.length ?? 0);
  for (const [index, row] of (cpu.table ?? []).entries()) {
    compareRecord(row, gpu.table![index]);
  }
}, 120_000);

it.each([
  'local-moran',
  'global-spatial',
  'rate-clusters'
])('keeps mixed-cell precision through $0 on both engines and project restore', async id => {
  const tool = processingTools.find(candidate => candidate.id === id)!;
  const filter = processingTools.find(candidate => candidate.id === 'filter')!;
  const gridEntry = {
    label: 'grid',
    value: JSON.stringify({
      width: 3,
      height: 2,
      spacing: [1, 1],
      firstCenter: [0.5, 1.5],
      float32Cells: {Filled: [4]}
    })
  };
  const layer = createLayer(
    {
      name: 'Mixed precision raster',
      summary: [gridEntry],
      features: [0, 1, 20, 30, 40, 80].map((value, pixel) => ({
        type: 'Feature',
        id: pixel,
        geometry: gridPolygon([0, 0, 3, 2], 3, 2, pixel),
        properties: {
          Value: value,
          Population: 100,
          // Only cell 4 was filled on WebGPU. Cell 1 stores the same number in double.
          Filled: pixel === 1 || pixel === 4 ? Math.fround(0.1) : 1
        }
      }))
    },
    'mixed'
  );
  const signal = new AbortController().signal;
  const rows = [4, 1, 2, 3, 0];
  for (const engine of ['CPU', 'WebGPU'] as const) {
    const result = await runTool(tool, {
      layer,
      layers: [layer],
      kind: layer.kind,
      rows,
      values: {
        field: 'Value',
        criterion: 'rook',
        permutations: '99',
        correction: 'Raw',
        alpha: '0.05',
        cases: 'Value',
        population: 'Population',
        scale: '1000'
      },
      engine,
      device,
      signal
    });
    expect(result.features.map(feature => feature.id)).toEqual(rows);
    expect(result.summary?.filter(item => item.label === 'grid')).toEqual([gridEntry]);
    if (id !== 'global-spatial') {
      expect(getDeclaredPrecision(result)).toEqual(expect.arrayContaining(probabilityFields));
    }
    const published = createLayer(result, 'published');
    const [restored] = loadMapProject(
      saveMapProject(
        {layers: [published], active: published.id, filters: DEFAULT_FILTERS, selected: null},
        {
          camera: {longitude: 0, latitude: 0, zoom: 1},
          basemap: 'None',
          showLabels: false,
          showGrid: false,
          comparison: '',
          split: 0.5
        }
      )
    ).layers;
    for (const filterEngine of ['CPU', 'WebGPU'] as const) {
      const filtered = await runTool(filter, {
        layer: restored,
        layers: [restored],
        kind: restored.kind,
        rows: [1, 0],
        values: {field: 'Filled', operator: 'atMost', value: '0.1'},
        engine: filterEngine,
        device,
        signal
      });
      expect(filtered.features.map(feature => feature.id)).toEqual([1, 4]);
    }
  }
}, 120_000);

it('retains the exact Bonferroni boundary through publication and Filter on both engines', async () => {
  const observations = Array.from({length: 25}, (_, index) => {
    if (index === 12) return 100;
    return Math.abs(Math.floor(index / 5) - 2) <= 1 && Math.abs((index % 5) - 2) <= 1 ? 50 : 1;
  });
  // Keep 25 eligible areas. The final fixture polygon is an island.
  const layer = makeLayer([...observations, 90], 5);
  const local = processingTools.find(tool => tool.id === 'local-moran')!;
  const filter = processingTools.find(tool => tool.id === 'filter')!;
  const signal = new AbortController().signal;
  for (const engine of ['CPU', 'WebGPU'] as const) {
    const result = await runTool(local, {
      layer,
      layers: [layer],
      kind: layer.kind,
      rows: layer.features.map((_, index) => index),
      values: {
        field: 'Value',
        criterion: 'queen',
        permutations: '999',
        correction: 'Bonferroni',
        alpha: '0.05'
      },
      engine,
      device,
      signal
    });
    expect(result.features[12].properties).toMatchObject({
      'Selected p': Math.fround(0.05),
      'Pattern (Bonferroni 5%)': 'High–high'
    });
    const saved = createLayer(result, 'significance');
    for (const filterEngine of ['CPU', 'WebGPU'] as const) {
      const filtered = await runTool(filter, {
        layer: saved,
        layers: [saved],
        kind: saved.kind,
        rows: [12],
        values: {field: 'Selected p', operator: 'atMost', value: '0.05'},
        engine: filterEngine,
        device,
        signal
      });
      expect(filtered.features.map(feature => feature.id)).toEqual([12]);
    }
  }
}, 120_000);
