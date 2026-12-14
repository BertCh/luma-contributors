// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it, vi} from 'vitest';
import contiguityLag from '../src/workspace/processing/gpu/contiguity-lag';
import excessRisk from '../src/workspace/processing/gpu/excess-risk';
import rateSmoothing from '../src/workspace/processing/gpu/rate-smoothing';
import {
  getResultEngine,
  getToolDefaults,
  processingTools,
  runTool
} from '../src/workspace/processing/registry';
import {statisticsTools} from '../src/workspace/processing/statistics';
import type {ToolRun, ToolValues} from '../src/workspace/processing/types';
import {createLayer, type MapDataset} from '../src/workspace/session';

async function getDevice() {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('These engine comparisons require WebGPU.');
  return device;
}

function makeInput(
  features: MapDataset['features'],
  values: ToolValues,
  rows = features.map((_, index) => index),
  summary?: MapDataset['summary']
): ToolRun {
  const layer = createLayer({name: 'Test areas', features, summary}, 'test-areas');
  return {
    layer,
    kind: layer.kind,
    layers: [layer],
    rows,
    values,
    signal: new AbortController().signal
  };
}

function area(
  left: number,
  properties: MapDataset['features'][number]['properties'],
  bottom = 0,
  right = left + 1
): MapDataset['features'][number] {
  return {
    type: 'Feature',
    properties,
    geometry: {
      type: 'Polygon',
      coordinates: [
        [
          [left, bottom],
          [right, bottom],
          [right, bottom + 1],
          [left, bottom + 1],
          [left, bottom]
        ]
      ]
    }
  };
}

function measure(dataset: MapDataset, field: string) {
  return dataset.features.map(feature => feature.properties[field]);
}

async function runCPU(id: string, input: ToolRun) {
  const tool = statisticsTools.find(tool => tool.id === id);
  if (!tool) throw new Error('Unknown statistics tool ' + id);
  return tool.run({...input, engine: 'CPU', device: undefined});
}

function getWorkspaceTool(id: string) {
  const tool = processingTools.find(candidate => candidate.id === id);
  if (!tool) throw new Error('Missing processing tool ' + id);
  return tool;
}

it.each([
  {id: 'rate-smoothing', engine: rateSmoothing, styleField: 'Smoothed per 1000'},
  {id: 'excess-risk', engine: excessRisk, styleField: 'Excess risk'}
])('$id preserves rate fields and summaries, with float32 resolution at a ratio of one', async ({
  id,
  engine,
  styleField
}) => {
  const device = await getDevice();
  const progress = vi.fn();
  const destroy = vi.spyOn(device, 'destroy');
  try {
    const settings = {cases: 'Cases', population: 'Population', scale: 1000};
    const input = makeInput(
      [
        area(0, {Cases: 10, Population: 100}),
        area(1, {Cases: 30, Population: 100}),
        area(2, {Cases: null, Population: 100}),
        area(3, {Cases: 999, Population: 0})
      ],
      settings,
      [1, 0, 3, 2]
    );
    const cpu = await runCPU(id, input);
    const gpu = await engine.run({...input, device, progress});
    expect(gpu.source).toContain('WebGPU (GPUEmpiricalBayesRates');
    expect(gpu.style?.field).toBe(styleField);
    expect(gpu.summary?.filter(item => item.label !== 'float32Fields')).toEqual(cpu.summary);
    expect(gpu.summary).toContainEqual({
      label: 'float32Fields',
      value: JSON.stringify([
        'Expected events',
        'Excess risk',
        'Raw per 1000',
        'Smoothed per 1000',
        'Local rate weight'
      ])
    });
    expect(gpu.features.map(feature => feature.geometry)).toEqual(
      cpu.features.map(feature => feature.geometry)
    );
    for (const [field, known] of [
      ['Smoothed per 1000', [280, 120]],
      ['Raw per 1000', [300, 100]],
      ['Expected events', [20, 20]],
      ['Excess risk', [1.5, 0.5]],
      ['Local rate weight', [0.8, 0.8]]
    ] as const) {
      const actual = measure(gpu, field);
      expect(actual.slice(2)).toEqual([null, null]);
      known.forEach((value, index) => {
        // A 0.0002 absolute tolerance includes float32 rounding after scaling per thousand.
        expect(Math.abs(Number(actual[index]) - value)).toBeLessThan(0.0002);
        expect(Math.abs(Number(actual[index]) - Number(measure(cpu, field)[index]))).toBeLessThan(
          0.0002
        );
      });
    }
    expect(progress).toHaveBeenLastCalledWith(1, expect.any(String));
    expect(destroy).not.toHaveBeenCalled();

    const precision = makeInput(
      [
        area(0, {Cases: 2 ** 24, Population: 2 ** 24}),
        area(1, {Cases: 2 ** 24 + 1, Population: 2 ** 24})
      ],
      {...settings, scale: 1}
    );
    const float64 = await runCPU(id, precision);
    const float32 = await engine.run({...precision, device});
    expect(measure(float32, 'Excess risk')).toEqual([1, 1]);
    expect(measure(float32, 'Raw per 1')).toEqual([1, 1]);
    expect(measure(float32, 'Local rate weight')).toEqual([0, 0]);
    expect(measure(float64, 'Excess risk')[1]).toBeGreaterThan(1);
    expect(measure(float64, 'Raw per 1')[1]).toBeGreaterThan(1);

    await expect(engine.run({...input, device, rows: []})).rejects.toThrow('2 complete pairs');
  } finally {
    destroy.mockRestore();
  }
}, 120000);

it('matches exact contiguity rings and excludes missing endpoints without removing their topology', async () => {
  const device = await getDevice();
  const input = makeInput(
    [2, null, 0, 8, 10].map((value, index) => area(index, {Value: value})),
    {field: 'Value', criterion: 'rook', order: 2},
    [3, 1, 0, 2, 4]
  );
  const cpu = await runCPU('contiguity-lag', input);
  const gpu = await contiguityLag.run({...input, device});
  expect(gpu.features).toEqual(cpu.features);
  expect(gpu.spatialWeights).toEqual(cpu.spatialWeights);
  expect(gpu.summary).toContainEqual({
    label: 'float32Fields',
    value: JSON.stringify(['Order 2 mean · Value', 'Difference from neighbors'])
  });
  expect(measure(gpu, 'Order 2 mean · Value')).toEqual([null, null, 0, 6, 0]);
  expect(measure(gpu, 'Neighbors at order')).toEqual([1, 1, 1, 2, 1]);

  const corner = makeInput([area(0, {Value: 10}), area(1, {Value: 20}), area(2, {Value: 30}, 1)], {
    field: 'Value',
    order: 1
  });
  for (const [criterion, expected] of [
    ['rook', [20, 10, null]],
    ['queen', [20, 20, 20]]
  ] as const) {
    const run = {...corner, values: {...corner.values, criterion}, device};
    const actual = await contiguityLag.run(run);
    expect(actual.features).toEqual((await runCPU('contiguity-lag', run)).features);
    expect(measure(actual, 'Order 1 mean · Value')).toEqual(expected);
  }

  const largeValues = makeInput(
    [area(0, {Value: 2 ** 24}), area(1, {Value: 2 ** 24 + 3})],
    input.values
  );
  const firstOrder = {...largeValues, values: {...largeValues.values, order: 1}, device};
  expect(measure(await runCPU('contiguity-lag', firstOrder), 'Difference from neighbors')).toEqual([
    -3, 3
  ]);
  expect(measure(await contiguityLag.run(firstOrder), 'Difference from neighbors')).toEqual([
    -4, 4
  ]);

  const gap = makeInput(
    [area(119, {Value: 1}), area(120.000001, {Value: 2}, 0, 121), area(121, {Value: 3})],
    firstOrder.values
  );
  expect(measure(await contiguityLag.run({...gap, device}), 'Order 1 mean · Value')).toEqual([
    null,
    3,
    2
  ]);
  await expect(contiguityLag.run({...input, device, rows: []})).rejects.toThrow(
    'at least 2 features'
  );
}, 120000);

it.each([
  undefined,
  '499'
])('matches workspace correlogram orders with missing values and islands (%s)', async permutationOverride => {
  const device = await getDevice();
  const tool = getWorkspaceTool('correlogram');
  const input = makeInput(
    [
      ...[0, 1, 2, 3, null].map((value, index) => area(index, {Value: value})),
      area(10, {Value: 8})
    ],
    {}
  );
  const values = getToolDefaults(
    tool,
    input,
    permutationOverride ? {permutations: permutationOverride} : undefined
  );
  expect(values).toMatchObject({
    field: 'Value',
    order: 3,
    permutations: permutationOverride ?? '99'
  });
  const cpu = await runTool(tool, {...input, values, engine: 'CPU'});
  const gpu = await runTool(tool, {...input, values, engine: 'WebGPU', device});
  expect(getResultEngine(cpu)).toBe('CPU');
  expect(getResultEngine(gpu)).toBe('WebGPU');
  expect(gpu.source).toContain('WebGPU (GPUContiguityWeights, addContiguityOrderCorrelogramRecipe');
  expect(gpu.source).toContain(values['permutations'] + ' draws');
  expect(gpu.summary?.slice(1).filter(item => item.label !== 'float32Fields')).toEqual(
    cpu.summary?.slice(1)
  );
  expect(measure(gpu, 'First-order mean · Value')).toEqual([1, 1, 2, 2, null, null]);
  expect(measure(gpu, 'First-order mean · Value')).toEqual(
    measure(cpu, 'First-order mean · Value')
  );
  expect(gpu.table?.map(row => row.Included)).toEqual([4, 4, 2]);
  // Analytic inference uses float32 moments on the GPU.
  expect(gpu.table?.[0]['Moran’s I']).toBeCloseTo(0.4, 5);
  expect(gpu.table?.[1]['Moran’s I']).toBeCloseTo(-0.6, 5);
  for (const index of [0, 1]) {
    for (const field of ['Moran’s I', 'Expected', 'Normal p'])
      expect(gpu.table?.[index][field]).toBeCloseTo(Number(cpu.table?.[index][field]), 5);
    for (const result of [cpu, gpu]) {
      expect(result.table?.[index]['Permutation p']).toBeGreaterThan(0);
      expect(result.table?.[index]['Permutation p']).toBeLessThanOrEqual(1);
    }
  }
  expect(gpu.table?.[2]).toEqual(cpu.table?.[2]);
  await expect(
    runTool(tool, {...input, values, engine: 'WebGPU', device, rows: []})
  ).rejects.toThrow('include features');
}, 120000);

it.each([
  4, 6
])('returns invariant inference for a complete queen neighborhood of %i areas', async count => {
  const device = await getDevice();
  const tool = getWorkspaceTool('correlogram');
  const boundary = [
    [3, 0],
    [1, 3],
    [-1, 3],
    [-3, 0],
    [-1, -3],
    [1, -3]
  ];
  const triangles: MapDataset['features'] = [14, 17, -9, 1, -11, -12].map((value, index) => ({
    type: 'Feature',
    geometry: {
      type: 'Polygon',
      coordinates: [[[0, 0], boundary[index], boundary[(index + 1) % boundary.length], [0, 0]]]
    },
    properties: {Value: value}
  }));
  const features =
    count === 4
      ? [
          ...triangles.slice(0, count),
          {...triangles[4], properties: {Value: null}},
          area(20, {Value: 100})
        ]
      : triangles;
  const input = makeInput(features, {});
  const values = getToolDefaults(tool, input, {order: 1});
  const rotated = [...input.rows.slice(1), input.rows[0]];
  for (const rows of [input.rows, rotated]) {
    const cpu = await runTool(tool, {...input, rows, values, engine: 'CPU'});
    const gpu = await runTool(tool, {...input, rows, values, engine: 'WebGPU', device});
    for (const result of [cpu, gpu]) {
      expect(result.table?.[0]).toMatchObject({
        Included: count,
        'Normal p': null,
        'Permutation p': 1
      });
      expect(result.table?.[0]['Moran’s I']).toBeCloseTo(-1 / (count - 1), 5);
    }
  }
}, 120000);

it('reports GPU two-sided permutation tails and the three-observation normality limit', async () => {
  const device = await getDevice();
  const tool = getWorkspaceTool('correlogram');
  const input = makeInput(
    [0, 1, 0].map((value, index) => area(index, {Value: value})),
    {}
  );
  const values = getToolDefaults(tool, input, {criterion: 'rook', order: 1, permutations: '999'});
  const cpu = await runTool(tool, {...input, values, engine: 'CPU'});
  const gpu = await runTool(tool, {...input, values, engine: 'WebGPU', device});
  expect(gpu.table?.[0]).toMatchObject({Order: 1, Included: 3, Expected: -0.5, 'Normal p': null});
  expect(gpu.table?.[0]['Moran’s I']).toBeCloseTo(-1, 5);
  expect(cpu.table?.[0]['Normal p']).toBeGreaterThan(0);
  // Only the permutations with the outlier in the center match the observed lower tail.
  // CPU counts that tail once. WebGPU doubles it, using a different seeded shuffle.
  expect(cpu.table?.[0]['Permutation p']).toBeGreaterThan(0.25);
  expect(cpu.table?.[0]['Permutation p']).toBeLessThan(0.43);
  expect(gpu.table?.[0]['Permutation p']).toBeGreaterThan(0.5);
  expect(gpu.table?.[0]['Permutation p']).toBeLessThan(0.85);
}, 120000);

it('preserves a small gap in the correlogram and reports float32 loss of measurement variation', async () => {
  const device = await getDevice();
  const tool = getWorkspaceTool('correlogram');
  const gap = makeInput(
    [
      area(119, {Value: 100}),
      area(120.000001, {Value: 2}, 0, 121),
      area(121, {Value: 3}),
      area(122, {Value: 4})
    ],
    {}
  );
  const values = getToolDefaults(tool, gap, {criterion: 'rook', order: 1});
  const separated = await runTool(tool, {...gap, values, engine: 'WebGPU', device});
  expect(separated.table?.[0].Included).toBe(3);
  expect(measure(separated, 'First-order mean · Value')).toEqual([null, 3, 3, 3]);

  const precise = makeInput(
    [2 ** 24, 2 ** 24 + 1, 2 ** 24].map((value, index) => area(index, {Value: value})),
    values
  );
  const preciseCPU = await runTool(tool, {...precise, engine: 'CPU'});
  expect(preciseCPU.table?.[0]['Moran’s I']).toBeCloseTo(-1, 5);
  await expect(runTool(tool, {...precise, engine: 'WebGPU', device})).rejects.toThrow(
    'float32 precision'
  );
}, 120000);

it('rejects overflowing topology candidates before publishing a neighbor map', async () => {
  const device = await getDevice();
  const input = makeInput(
    Array.from({length: 10}, (_, index) => ({
      type: 'Feature',
      properties: {Value: index},
      geometry: {
        type: 'Polygon',
        coordinates: [
          [
            [0, 0],
            [1, 0],
            [2, 1],
            [2, 2],
            [1, 2],
            [0, 1],
            [0, 0]
          ]
        ]
      }
    })),
    {field: 'Value', criterion: 'queen', order: 1}
  );
  await expect(contiguityLag.run({...input, device})).rejects.toThrow('360-pair capacity');
}, 120000);

it.each([
  ['rate-smoothing', 'Raw per 1'],
  ['excess-risk', 'Raw per 1'],
  ['contiguity-lag', 'Order 1 mean · Value']
] as const)(
  '%s keeps an inclusive decimal boundary through both Filter engines',
  async (id, field) => {
    const device = await getDevice();
    const tool = getWorkspaceTool(id);
    const filter = getWorkspaceTool('filter');
    const input = makeInput(
      [
        area(0, {Cases: 7, Population: 10, Value: 0.7}),
        area(1, {Cases: 14, Population: 20, Value: 0.7})
      ],
      {}
    );
    const overrides: ToolValues =
      id === 'contiguity-lag'
        ? {field: 'Value', criterion: 'rook'}
        : {cases: 'Cases', population: 'Population', scale: '1'};
    const values = getToolDefaults(tool, input, overrides);
    const published = await runTool(tool, {...input, values, engine: 'WebGPU', device});
    expect(measure(published, field)).toEqual([Math.fround(0.7), Math.fround(0.7)]);
    const layer = createLayer(published, 'float32-result');
    const selected = {...input, layer, layers: [layer]};
    const filterValues = getToolDefaults(filter, selected, {
      field,
      operator: 'atLeast',
      value: '0.7'
    });
    for (const engine of ['CPU', 'WebGPU'] as const) {
      const result = await runTool(filter, {...selected, values: filterValues, engine, device});
      expect(getResultEngine(result)).toBe(engine);
      expect(measure(result, field)).toEqual([Math.fround(0.7), Math.fround(0.7)]);
    }
  },
  120000
);

it.each([
  ['rate-smoothing', 'Smoothed per 1000'],
  ['excess-risk', 'Excess risk'],
  ['contiguity-lag', 'Order 1 mean · Cases'],
  ['correlogram', 'First-order mean · Cases']
] as const)(
  '%s preserves a mixed-cell threshold through both analysis and Filter engines',
  async (id, newField) => {
    const device = await getDevice();
    const tool = getWorkspaceTool(id);
    const filter = getWorkspaceTool('filter');
    const grid = {
      label: 'grid',
      value: JSON.stringify({
        width: 3,
        height: 2,
        spacing: [1, 1],
        firstCenter: [0.5, 1.5],
        float32Cells: {Filled: [4]}
      })
    };
    const rows = [4, 1, 2, 3, 0];
    const features = [2, 5, 10, 30, 15, 40].map((count, pixel) => ({
      ...area(
        pixel % 3,
        {
          Cases: count,
          Population: 100,
          Filled: pixel === 1 || pixel === 4 ? Math.fround(0.1) : 1
        },
        1 - Math.floor(pixel / 3)
      ),
      id: pixel
    }));
    const input = makeInput(features, {}, rows, [
      grid,
      {label: 'float32Fields', value: '["Population"]'}
    ]);
    const values = getToolDefaults(tool, input, {
      field: 'Cases',
      cases: 'Cases',
      population: 'Population',
      order: 1,
      criterion: 'rook'
    });
    for (const engine of ['CPU', 'WebGPU'] as const) {
      const result = await runTool(tool, {...input, values, engine, device});
      expect(result.features.map(feature => feature.id)).toEqual(rows);
      expect(result.summary?.filter(item => item.label === 'grid')).toEqual([grid]);
      const metadata = result.summary?.filter(item => item.label === 'float32Fields');
      expect(metadata).toHaveLength(1);
      const declared = JSON.parse(String(metadata?.[0].value));
      expect(declared).toContain('Population');
      expect(declared).not.toContain('Filled');
      if (engine === 'WebGPU') expect(declared).toContain(newField);
      else expect(declared).not.toContain(newField);

      const layer = createLayer(result, 'mixed-result');
      const selected = {
        ...input,
        layer,
        layers: [layer],
        rows: layer.features.map((_, index) => index)
      };
      const filterValues = getToolDefaults(filter, selected, {
        field: 'Filled',
        operator: 'atMost',
        value: '0.1'
      });
      for (const filterEngine of ['CPU', 'WebGPU'] as const) {
        const filtered = await runTool(filter, {
          ...selected,
          values: filterValues,
          engine: filterEngine,
          device
        });
        expect(filtered.features.map(feature => feature.id)).toEqual([4, 1]);
      }
    }
  },
  120000
);
