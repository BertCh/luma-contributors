// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {validateGPUGraph} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import contiguityLag from '../src/workspace/processing/gpu/contiguity-lag';
import correlogram from '../src/workspace/processing/gpu/correlogram';
import excessRisk from '../src/workspace/processing/gpu/excess-risk';
import {estimateContiguity} from '../src/workspace/processing/gpu/gs-1-admission';
import {
  createRateFieldProgram,
  packRatePairs,
  publishRates
} from '../src/workspace/processing/gpu/gs-1-rates';
import {compileAttributeQuery} from '../src/workspace/attributes';
import rateSmoothing from '../src/workspace/processing/gpu/rate-smoothing';
import {
  getResultEngine,
  getToolDefaults,
  processingTools,
  runTool
} from '../src/workspace/processing/registry';
import type {ToolRun, ToolValues} from '../src/workspace/processing/types';
import {createLayer} from '../src/workspace/session';

const layer = createLayer(
  {
    name: 'Areas',
    features: [10, null, 0, 42].map((cases, index) => ({
      type: 'Feature',
      geometry: {
        type: 'Polygon',
        coordinates: [
          [
            [index, 0],
            [index + 1, 0],
            [index + 1, 1],
            [index, 1],
            [index, 0]
          ]
        ]
      },
      properties: {Cases: cases, Population: index === 3 ? 0 : 100}
    }))
  },
  'areas'
);
const input: ToolRun = {
  layer,
  layers: [layer],
  kind: layer.kind,
  rows: [2, 1, 3, 0],
  values: {cases: 'Cases', population: 'Population', scale: 1000},
  signal: new AbortController().signal
};
const device = {
  type: 'webgpu',
  isLost: false,
  limits: {maxBufferSize: 134217728, maxStorageBufferBindingSize: 134217728}
} as Device;

function makeStrip(count: number, observe: (index: number) => number) {
  const strip = createLayer(
    {
      name: 'Adjacent areas',
      features: Array.from({length: count}, (_, index) => {
        const left = index / 32;
        const right = (index + 1) / 32;
        return {
          type: 'Feature',
          geometry: {
            type: 'Polygon',
            coordinates: [
              [
                [left, 0],
                [right, 0],
                [right, 1],
                [left, 1],
                [left, 0]
              ]
            ]
          },
          properties: {Value: observe(index)}
        };
      })
    },
    'strip'
  );
  return {
    ...input,
    layer: strip,
    layers: [strip],
    rows: strip.features.map((_, index) => index),
    device
  };
}

it('packs selected positive populations in order and assembles all rate fields from readback', () => {
  const {events, populations, resultIndices} = packRatePairs(input);
  expect(Array.from(events)).toEqual([0, 10]);
  expect(Array.from(populations)).toEqual([100, 100]);
  expect(Array.from(resultIndices)).toEqual([0, -1, -1, 1]);
  const grid = {
    label: 'grid',
    value: JSON.stringify({
      width: 4,
      height: 1,
      spacing: [1, 1],
      firstCenter: [0.5, 0.5],
      float32Cells: {Cases: [2]}
    })
  };
  const inherited = {...layer, summary: [grid, {label: 'float32Fields', value: '["Population"]'}]};
  const result = publishRates({...input, layer: inherited}, true, resultIndices, {
    expected: Float32Array.of(5, 5),
    risk: Float32Array.of(0, 2),
    raw: Float32Array.of(0, 100),
    smoothed: Float32Array.of(10, 90),
    weight: Float32Array.of(0.8, 0.8),
    count: 2,
    pooled: 0.05,
    prior: 0.002
  });
  expect(result.style.field).toBe('Excess risk');
  expect(result.features.map(feature => feature.properties['Excess risk'])).toEqual([
    0,
    null,
    null,
    2
  ]);
  expect(result.features.map(feature => feature.properties['Expected events'])).toEqual([
    5,
    null,
    null,
    5
  ]);
  expect(result.features.map(feature => feature.properties['Smoothed per 1000'])).toEqual([
    10,
    null,
    null,
    90
  ]);
  expect(result.features[1].properties['Local rate weight']).toBeNull();
  expect(result.summary).toEqual([
    {label: 'Valid pairs', value: 2},
    {label: 'Excluded', value: 2},
    {label: 'Pooled per 1000', value: '50'},
    {label: 'Prior variance', value: '0.002'},
    grid,
    {
      label: 'float32Fields',
      value: JSON.stringify([
        'Population',
        'Expected events',
        'Excess risk',
        'Raw per 1000',
        'Smoothed per 1000',
        'Local rate weight'
      ])
    }
  ]);
  const published = createLayer(result, 'published-rates');
  const matches = compileAttributeQuery(published, {
    match: 'all',
    rules: [{field: 'Local rate weight', operator: 'atMost', value: 0.8}]
  });
  expect(published.features.map((_, row) => row).filter(matches)).toEqual([0, 3]);
  expect(result.features.map(feature => feature.geometry)).toEqual(
    input.rows.map(row => input.layer.features[row].geometry)
  );
});

it('rejects upfront limits for rows, device bindings, and permutation work', async () => {
  const rows = Array<number>(250_001).fill(0);
  await expect(rateSmoothing.run({...input, rows, device})).rejects.toThrow('250,000 rows limit');
  expect(() => estimateContiguity({...input, rows}, 'Contiguity lag', 2, 1)).toThrow(
    '50,000 rows limit'
  );
  const constrained = {
    ...device,
    limits: {...device.limits, maxStorageBufferBindingSize: 64}
  } as Device;
  await expect(
    contiguityLag.run({...input, values: {field: 'Cases'}, device: constrained})
  ).rejects.toThrow('64-byte WebGPU storage binding limit');
  expect(() =>
    estimateContiguity({...input, rows: rows.slice(0, 256)}, 'Correlogram', 3, 6, 6, 999)
  ).toThrow('40,000,000 permutation-edge work limit');
});

it('validates the rate-field expressions before GPU binding', () => {
  const {issues} = validateGPUGraph(createRateFieldProgram());
  expect(
    issues.filter(
      issue => issue.code !== 'missing-input' && issue.code !== 'missing-external-vector'
    )
  ).toEqual([]);
});

it('routes automatic correlograms across the permutation-work boundary', async () => {
  const tool = processingTools.find(candidate => candidate.id === 'correlogram');
  if (!tool) throw new Error('Correlogram is missing from the processing registry.');
  const selection = makeStrip(702, index => index);
  const run = {...selection, values: getToolDefaults(tool, selection)};
  const runWebGPU = vi.fn((request: ToolRun) => ({
    name: 'WebGPU test result',
    features: [request.layer.features[0]]
  }));
  const boundaryTool = {
    ...tool,
    engines: {...tool.engines, WebGPU: {...correlogram, run: runWebGPU}}
  };

  // The stub captures dispatch on the supported side without requiring a real device in Node.
  const withinLimitInput = {...run, rows: run.rows.slice(0, 701)};
  expect(estimateContiguity(withinLimitInput, 'Correlogram', 3, 3, 3, 99).ringCapacity).toBe(
    134_592
  );
  const withinLimit = await runTool(boundaryTool, withinLimitInput);
  expect(getResultEngine(withinLimit)).toBe('WebGPU');
  const aboveLimit = await runTool(boundaryTool, run);
  expect(getResultEngine(aboveLimit)).toBe('CPU');
  expect(aboveLimit.table?.map(row => row.Included)).toEqual([702, 702, 702]);
  expect(runWebGPU).toHaveBeenCalledTimes(1);
  await expect(runTool(tool, {...run, engine: 'WebGPU'})).rejects.toThrow(
    '40,000,000 permutation-edge work limit'
  );
}, 30_000);

const statisticsCases: {id: string; field: string; settings: ToolValues}[] = [
  {
    id: 'rate-smoothing',
    field: 'Excess risk',
    settings: {cases: 'Cases', population: 'Population'}
  },
  {id: 'excess-risk', field: 'Excess risk', settings: {cases: 'Cases', population: 'Population'}},
  {id: 'contiguity-lag', field: 'Difference from neighbors', settings: {field: 'Population'}},
  {id: 'correlogram', field: 'First-order mean · Population', settings: {field: 'Population'}}
];

it.each([
  ['contiguity-lag', 2],
  ['correlogram', 1]
] as const)(
  '%s falls back before an oversized WebGPU allocation',
  async (id, order) => {
    const tool = processingTools.find(candidate => candidate.id === id);
    if (!tool) throw new Error('Missing tool ' + id);
    const strip = makeStrip(3000, index => index);
    const run = {...strip, values: getToolDefaults(tool, strip, {order, criterion: 'rook'})};
    const result = await runTool(tool, run);
    expect(getResultEngine(result)).toBe('CPU');
    expect(result.features).toHaveLength(3000);
    await expect(runTool(tool, {...run, engine: 'WebGPU'})).rejects.toThrow(
      '128 MiB WebGPU working budget'
    );
  },
  30_000
);

it.each([
  'contiguity-lag',
  'correlogram'
])('%s falls back when distinct timestamps collide at float32 precision', async id => {
  const tool = processingTools.find(candidate => candidate.id === id);
  if (!tool) throw new Error('Missing tool ' + id);
  const timestamps = makeStrip(4, index => 1_700_000_000_000 + index * 1000);
  const run = {
    ...timestamps,
    values: getToolDefaults(tool, timestamps, {order: 1, criterion: 'rook'})
  };
  const result = await runTool(tool, run);
  expect(getResultEngine(result)).toBe('CPU');
  if (id === 'contiguity-lag') {
    expect(result.features.map(feature => feature.properties['Difference from neighbors'])).toEqual(
      [-1000, 0, 0, 1000]
    );
  } else {
    expect(result.table?.[0]).toMatchObject({Included: 4, 'Moran’s I': 0.4});
  }
  await expect(runTool(tool, {...run, engine: 'WebGPU'})).rejects.toThrow(
    /float32 precision.*Choose the CPU engine/
  );
});

it.each(statisticsCases)('$id shares output preflight and records automatic CPU fallback', async ({
  id,
  field,
  settings
}) => {
  const tool = processingTools.find(candidate => candidate.id === id);
  if (!tool) throw new Error('Statistics tool is missing from the processing registry: ' + id);
  const values = getToolDefaults(tool, input, settings);
  const run = {...input, values};
  // An explicitly supplied lost device exercises fallback without requesting an adapter in Node.
  const unavailable = {...device, isLost: true} as Device;
  const fallback = await runTool(tool, {...run, device: unavailable});
  const cpu = await runTool(tool, {...run, engine: 'CPU'});
  expect(getResultEngine(fallback)).toBe('CPU');
  expect(fallback.summary).toContainEqual({
    label: 'Engine selection',
    value: 'WebGPU unavailable. Ran on CPU.'
  });
  expect(fallback.features).toEqual(cpu.features);
  expect(fallback.features[0].properties).toHaveProperty(field);

  const conflicting = createLayer(
    {
      name: 'Conflicting fields',
      features: layer.features.map(feature => ({
        ...feature,
        properties: {...feature.properties, [field]: 1}
      }))
    },
    'conflicting'
  );
  for (const engine of ['CPU', 'WebGPU'] as const) {
    await expect(
      runTool(tool, {...run, layer: conflicting, layers: [conflicting], engine, device})
    ).rejects.toThrow('already has the “' + field + '” field');
  }
});

it('rejects a WebGPU run with a missing borrowed device or an already aborted signal', async () => {
  for (const engine of [rateSmoothing, excessRisk, contiguityLag, correlogram]) {
    await expect(engine.run(input)).rejects.toThrow('shared WebGPU device');
    await expect(engine.run({...input, device, signal: AbortSignal.abort()})).rejects.toMatchObject(
      {name: 'AbortError'}
    );
  }
});
