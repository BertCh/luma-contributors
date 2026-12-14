// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it, vi} from 'vitest';
import emergingHotSpotsGpu from '../src/workspace/processing/gpu/emerging-hot-spots';
import hotSpotMapGpu from '../src/workspace/processing/gpu/hot-spot-map';
import periodComparisonGpu from '../src/workspace/processing/gpu/period-comparison';
import {comparePointSets} from '../src/workspace/processing/points-distribution';
import {analyzePointHotspots, emergingHotspots} from '../src/workspace/processing/points-hotspots';
import {zonesTool} from '../src/workspace/processing/raster-zones';
import {getReportSummary} from '../src/workspace/processing/result-data';
import type {ToolRun, ToolValues} from '../src/workspace/processing/types';
import {vectorTools} from '../src/workspace/processing/vector';
import {createLayer, type MapDataset, type MapLayer} from '../src/workspace/session';

function getDevice() {
  return getWebGPUTestDevice().then(device => {
    if (!device) throw new Error('The point-grid engine specs require WebGPU.');
    return device;
  });
}

function point(longitude: number, latitude: number, properties: Record<string, number | null>) {
  return {
    type: 'Feature' as const,
    geometry: {type: 'Point' as const, coordinates: [longitude, latitude]},
    properties
  };
}

function createInput(
  device: Device,
  layer: MapLayer,
  values: ToolValues,
  layers: readonly MapLayer[] = [layer]
): ToolRun {
  return {
    layer,
    layers,
    rows: layer.features.map((_, index) => index),
    kind: layer.kind,
    values,
    device,
    signal: new AbortController().signal
  };
}

function expectSameCells(cpu: MapDataset, gpu: MapDataset) {
  expect(gpu.features.map(feature => feature.geometry)).toEqual(
    cpu.features.map(feature => feature.geometry)
  );
  expect(gpu.features.map(feature => Object.keys(feature.properties).sort())).toEqual(
    cpu.features.map(feature => Object.keys(feature.properties).sort())
  );
  expect(gpu.style).toEqual(cpu.style);
  expect(getReportSummary(gpu) ?? []).toEqual(getReportSummary(cpu) ?? []);
  expect(cpu.summary?.find(entry => entry.label === 'grid')).toBeUndefined();
}

function expectGridPrecision(dataset: MapDataset, width: number, bands: readonly string[]) {
  const entry = dataset.summary?.find(item => item.label === 'grid');
  expect(entry).toBeDefined();
  expect(JSON.parse(String(entry?.value))).toMatchObject({
    width,
    height: width,
    float32Bands: [...bands].sort()
  });
}

it.each([
  'queen',
  'rook'
])('compares Gi* with self, empty cells and %s adjacency', async criterion => {
  const device = await getDevice();
  const layer = createLayer(
    {
      name: 'Point weights',
      features: [
        point(0, 4, {weight: 9}),
        point(4, 0, {weight: 0}),
        point(1, 3, {weight: 0}),
        point(100, 45, {weight: null})
      ]
    },
    'hot-points'
  );
  const input = createInput(device, layer, {weight: 'weight', criterion, resolution: 4});
  const destroy = vi.spyOn(device, 'destroy');
  try {
    const cpu = analyzePointHotspots(input);
    const gpu = await hotSpotMapGpu.run(input);
    expectSameCells(cpu, gpu);
    expectGridPrecision(gpu, 4, ['Gi* z-score', 'p-value', 'BH adjusted p', 'Total']);
    expect(gpu.source).toContain('WebGPU GPUGroupStatistics and GPUHotSpotAnalysis');
    expect(gpu.source).toContain('1 skipped');
    expect(gpu.features[0].properties).toMatchObject({
      Count: 1,
      Total: 9,
      Neighbors: criterion === 'rook' ? 2 : 3
    });
    expect(gpu.features[5].properties.Count).toBe(1);
    expect(gpu.features[15].properties.Count).toBe(1);
    expect(gpu.features[0].properties['Gi* z-score']).toBeCloseTo(
      criterion === 'rook' ? Math.sqrt(13 / 3) : Math.sqrt(3),
      5
    );
    for (const [index, feature] of gpu.features.entries()) {
      const expected = cpu.features[index].properties;
      for (const name of ['Gi* z-score', 'p-value', 'BH adjusted p']) {
        // Analytic probability approximation and float32 arithmetic can differ in the last digits.
        expect(feature.properties[name]).toBeCloseTo(Number(expected[name]), 5);
      }
      for (const name of ['Count', 'Total', 'Neighbors', 'Confidence (%)', 'Pattern (BH 5%)']) {
        expect(feature.properties[name]).toEqual(expected[name]);
      }
    }
    expect(destroy).not.toHaveBeenCalled();
  } finally {
    destroy.mockRestore();
  }
}, 120000);

it('keeps unweighted hot-spot totals and counts unmarked', async () => {
  const device = await getDevice();
  const layer = createLayer(
    {name: 'Counts', features: [point(0, 4, {}), point(0, 4, {}), point(4, 0, {})]},
    'hot-counts'
  );
  const input = createInput(device, layer, {criterion: 'rook', resolution: 4});
  const gpu = await hotSpotMapGpu.run(input);
  expectSameCells(analyzePointHotspots(input), gpu);
  expectGridPrecision(gpu, 4, ['Gi* z-score', 'p-value', 'BH adjusted p']);
  expect(gpu.features[0].properties).toMatchObject({Total: 2, Count: 2, Neighbors: 2});
}, 120000);

it('shows rounded event weights and the GPU analytic p-value floor', async () => {
  const device = await getDevice();
  const layer = createLayer(
    {
      name: 'Tail probability',
      features: [point(0, 4, {weight: 16777217}), point(4, 0, {weight: 0})]
    },
    'tail'
  );
  const input = createInput(device, layer, {weight: 'weight', criterion: 'queen', resolution: 40});
  const cpu = analyzePointHotspots(input).features[0].properties;
  const gpu = (await hotSpotMapGpu.run(input)).features[0].properties;
  expect(gpu.Total).toBe(Math.fround(Number(cpu.Total)));
  expect(gpu.Total).not.toBe(cpu.Total);
  expect(gpu['Gi* z-score']).toBeCloseTo(Number(cpu['Gi* z-score']), 4);
  expect(gpu['p-value']).toBe(2 ** -126);
  expect(cpu['p-value']).toBeLessThan(Number(gpu['p-value']));
}, 120000);

it('scores available periods over the cube and reports empty and isolated cells', async () => {
  const device = await getDevice();
  const extras = [0, 1, 1, 1, 1, 1, 13, 39];
  // The southeast corner has no occupied queen neighbor; three cells there are outside study.
  const omitted = new Set([54, 55, 62]);
  const locations = Array.from({length: 64}, (_, cell) => cell).filter(cell => !omitted.has(cell));
  const layer = createLayer(
    {
      name: 'Event cube',
      features: [
        ...extras.flatMap((extra, period) => {
          const time = period === 7 ? 8 : period;
          return [
            ...locations.map(cell =>
              point(cell === 63 ? 8 : cell % 8, cell === 63 ? 0 : 8 - Math.floor(cell / 8), {time})
            ),
            ...Array.from({length: extra}, () => point(0, 8, {time}))
          ];
        }),
        point(100, 45, {time: null})
      ]
    },
    'cube'
  );
  const input = createInput(device, layer, {
    time: 'time',
    periods: 8,
    criterion: 'queen',
    resolution: 8
  });
  const cpu = await emergingHotspots(input);
  const gpu = await emergingHotSpotsGpu.run(input);
  expectSameCells(cpu, gpu);
  expectGridPrecision(gpu, 8, ['Trend z-score', 'Trend p-value', 'Final Gi*']);
  expect(gpu.source).toContain('WebGPU GPUGroupStatistics and GPUEmergingHotSpots');
  expect(gpu.source).toContain('1 skipped');
  expect(gpu.table?.map(({Period, Start, End, Events}) => [Period, Start, End, Events])).toEqual(
    extras.map((extra, period) => [period + 1, String(period), String(period + 1), 61 + extra])
  );
  expect(gpu.features.map(feature => feature.properties.Events)).toEqual(
    cpu.features.map(feature => feature.properties.Events)
  );
  expect(gpu.features[54].properties).toMatchObject({
    Pattern: 'Outside study',
    Events: 0,
    'Final Gi*': null
  });
  expect(cpu.table?.[0].Tested).toBe(0);
  expect(gpu.table?.[0].Tested).toBe(61);
  expect(cpu.features[63].properties['Final Gi*']).toBeNull();
  expect(Number.isFinite(gpu.features[63].properties['Final Gi*'])).toBe(true);
  expect(cpu.features[0].properties['Final Gi*']).toBeCloseTo(Math.sqrt(57 / 4), 6);
  // Compare with the pooled population formula for 61 occupied cells × 8 periods.
  const population = 61 * 8;
  const extraMean = 57 / population;
  const variance = 1695 / population - extraMean ** 2;
  const spread = (4 * (population - 4)) / (population - 1);
  expect(gpu.features[0].properties['Final Gi*']).toBeCloseTo(
    (39 - 4 * extraMean) / Math.sqrt(variance * spread),
    4
  );
  // The seventh period's strongest pooled-reference z has BH p ≈0.044 within
  // that period and ≈0.071 across the cube. The cube adjustment leaves it neutral.
  expect(cpu.table?.[6].Hot).toBeGreaterThan(0);
  expect(gpu.table?.[6].Hot).toBe(0);
  expect(cpu.features[0].properties).toMatchObject({'Hot periods': 7, 'Tested periods': 7});
  expect(gpu.features[0].properties).toMatchObject({
    Pattern: 'New hot',
    'Hot periods': 1,
    'Tested periods': 8
  });
  // Five equal middle scores contribute one tie group to Mann–Kendall's variance.
  expect(gpu.features[0].properties['Trend z-score']).toBeCloseTo(2.436874, 5);
  expect(gpu.features[0].properties['Trend p-value']).toBeCloseTo(0.014815, 6);
}, 120000);

it.each(['count', 'sum', 'mean'])('compares equal time halves using %s', async statistic => {
  const device = await getDevice();
  const layer = createLayer(
    {
      name: 'Two halves',
      features: [
        point(0, 4, {time: 0, weight: 2, '': 200}),
        point(0, 4, {time: 0, weight: 6}),
        point(0, 4, {time: 1, weight: 8}),
        point(4, 0, {time: 2, weight: 4}),
        point(1, 3, {time: 1, weight: null}),
        point(4, 4, {time: null, weight: 100})
      ]
    },
    'halves'
  );
  const input = createInput(device, layer, {
    source: 'time',
    time: 'time',
    statistic,
    field: 'weight',
    resolution: 4
  });
  const cpu = comparePointSets(input);
  const gpu = await periodComparisonGpu.run(input);
  expectSameCells(cpu, gpu);
  expectGridPrecision(
    gpu,
    4,
    statistic === 'count' ? ['Change (%)'] : ['Before', 'After', 'Difference', 'Change (%)']
  );
  expect(gpu.source).toContain('WebGPU GPUGroupStatistics and GPURasterArithmetic');
  expect(gpu.features.map(feature => feature.properties)).toEqual(
    cpu.features.map(feature => feature.properties)
  );
  expect(gpu.features[0].properties).toMatchObject({
    'Before count': 2,
    'After count': 1,
    Coverage: 'Both',
    'Change (%)': statistic === 'mean' ? 100 : statistic === 'sum' ? 0 : -50
  });
  expect(gpu.features[5].properties['After count']).toBe(statistic === 'count' ? 1 : 0);
  expect(gpu.features[15].properties.Coverage).toBe('Appeared');
}, 120000);

it('preserves an inclusive decimal threshold through CPU Filter and zonal exposure', async () => {
  const device = await getDevice();
  const points = createLayer(
    {
      name: 'Decimal time halves',
      features: [
        point(0, 4, {time: 0, weight: 0.3}),
        point(4, 0, {time: 0, weight: 0.2}),
        point(0, 4, {time: 2, weight: 0.7}),
        point(4, 0, {time: 2, weight: 0.5})
      ]
    },
    'decimal-times'
  );
  const compared = await periodComparisonGpu.run(
    createInput(device, points, {
      source: 'time',
      time: 'time',
      statistic: 'mean',
      field: 'weight',
      resolution: 4
    })
  );
  expect(compared.features[0].properties.After).toBe(Math.fround(0.7));
  expect(compared.features[0].properties.After).toBeLessThan(0.7);
  const published = createLayer(compared, 'published');
  const zone = createLayer(
    {
      name: 'All cells',
      features: [
        {
          type: 'Feature',
          geometry: {
            type: 'Polygon',
            coordinates: [
              [
                [-1, -1],
                [5, -1],
                [5, 5],
                [-1, 5],
                [-1, -1]
              ]
            ]
          },
          properties: {}
        }
      ]
    },
    'all-cells'
  );
  const filter = vectorTools.find(tool => tool.id === 'filter')!;
  const filtered = await filter.run(
    createInput(device, published, {
      field: 'After',
      operator: 'atLeast',
      value: '0.7'
    })
  );
  expect(filtered.features.map(feature => feature.id)).toEqual([0]);
  const exposure = await zonesTool.run(
    createInput(
      device,
      published,
      {
        field: 'After',
        zones: zone.id,
        threshold: 0.7
      },
      [published, zone]
    )
  );
  expect(exposure.features[0].properties).toMatchObject({
    'Assigned cells': 16,
    'Observed cells': 2,
    'Above threshold': 1
  });
}, 120000);

it('uses all rows and the selected field from a second layer and shows float32 cancellation', async () => {
  const device = await getDevice();
  const earlier = createLayer(
    {name: 'Earlier', features: [point(0, 4, {before: 16777216}), point(4, 0, {before: 1})]},
    'earlier'
  );
  const later = createLayer(
    {name: 'Later', features: [point(0, 4, {after: 16777217}), point(4, 0, {after: 3})]},
    'later'
  );
  const input = createInput(
    device,
    earlier,
    {
      source: 'layers',
      target: 'later',
      statistic: 'sum',
      field: 'before',
      other: 'after',
      resolution: 4
    },
    [earlier, later]
  );
  const cpu = comparePointSets(input);
  const gpu = await periodComparisonGpu.run(input);
  expectSameCells(cpu, gpu);
  expect(cpu.features[0].properties.Difference).toBe(1);
  expect(gpu.features[0].properties.Difference).toBe(0);
  expect(gpu.features[15].properties).toEqual(cpu.features[15].properties);
  expect(gpu.features[15].properties.Difference).toBe(2);
}, 120000);

it('rejects empty selections in both engines for every tool', async () => {
  const device = await getDevice();
  const layer = createLayer(
    {
      name: 'Empty selection',
      features: [point(0, 4, {time: 0, weight: 1}), point(4, 0, {time: 1, weight: 2})]
    },
    'unselected'
  );
  const input = {
    ...createInput(device, layer, {
      source: 'time',
      time: 'time',
      periods: 8,
      criterion: 'rook',
      statistic: 'sum',
      weight: 'weight',
      field: 'weight',
      resolution: 4
    }),
    rows: []
  };
  for (const [cpu, gpu] of [
    [analyzePointHotspots, hotSpotMapGpu.run],
    [emergingHotspots, emergingHotSpotsGpu.run],
    [comparePointSets, periodComparisonGpu.run]
  ]) {
    await expect(Promise.resolve().then(() => cpu(input))).rejects.toThrow(
      'No usable observations'
    );
    await expect(gpu(input)).rejects.toThrow('No usable observations');
  }
}, 120000);
