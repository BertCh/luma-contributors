// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as devices from '../src/workspace/processing/gpu/device';
import type {Device} from '@luma.gl/core/api';
import {expect, it, vi} from 'vitest';
import type {MapFeature} from '../src/map/features';
import {packFilter} from '../src/workspace/processing/gpu/filter';
import {getToolDefaults, getToolIssue} from '../src/workspace/processing/parameters';
import {processingTools, runTool} from '../src/workspace/processing/registry';
import {statisticsTools} from '../src/workspace/processing/statistics';
import * as statisticsInput from '../src/workspace/processing/statistics-input';
import type {ToolRun, ToolValues} from '../src/workspace/processing/types';
import {loadMapProject, saveMapProject} from '../src/workspace/project';
import {createLayer, DEFAULT_FILTERS} from '../src/workspace/session';

const {createMoranSession, createHotSpotSession, createGlobalSession, runRates} = vi.hoisted(
  () => ({
    createMoranSession: vi.fn(),
    createHotSpotSession: vi.fn(),
    createGlobalSession: vi.fn(),
    runRates: vi.fn()
  })
);
vi.mock('../src/statistics/gpu', () => ({createMoranSession, createHotSpotSession}));
vi.mock('../src/statistics/global', () => ({
  createGlobalSpatialStatisticsSession: createGlobalSession
}));
vi.mock('../src/workspace/processing/gpu/gs-1-rates', () => ({runRates}));

function prepareTool(
  id: string,
  attributes: readonly MapFeature['properties'][],
  settings: ToolValues,
  {device, leftEdges}: {device?: Device; leftEdges?: readonly number[]} = {}
) {
  const layer = createLayer(
    {
      name: 'Tracts',
      features: attributes.map((properties, index) => {
        const left = leftEdges?.[index] ?? index;
        const right = left + 1;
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
          properties
        };
      })
    },
    'tracts'
  );
  const tool = statisticsTools.find(candidate => candidate.id === id)!;
  const input = {
    layer,
    layers: [layer],
    kind: layer.kind,
    rows: attributes.map((_, index) => index)
  };
  const values = getToolDefaults(tool, input, settings);
  const request: ToolRun = {...input, values, signal: new AbortController().signal, device};
  return {
    description: tool.description,
    issue: getToolIssue(tool, input, values),
    request,
    run: async () => tool.run(request)
  };
}

it('keeps host measurement precision in polygon lags and correlograms', async () => {
  const start = 1_700_000_000_000;
  const attributes = [0, 1000, 2000, 3000].map(delta => ({Time: start + delta}));
  const lag = prepareTool('contiguity-lag', attributes, {field: 'Time', criterion: 'rook'});
  expect(lag.issue).toBeUndefined();
  expect(lag.description).toContain(
    'match exactly after polygon coordinates are rounded to float32'
  );
  const result = await lag.run();
  expect(result.features.map(feature => feature.properties['Order 1 mean · Time'])).toEqual([
    start + 1000,
    start + 1000,
    start + 2000,
    start + 2000
  ]);
  expect(result.features.map(feature => feature.properties['Difference from neighbors'])).toEqual([
    -1000, 0, 0, 1000
  ]);
  const correlogram = prepareTool('correlogram', attributes, {field: 'Time', order: 1});
  expect(correlogram.issue).toBeUndefined();
  expect((await correlogram.run()).table?.[0]).toMatchObject({Included: 4, 'Moran’s I': 0.4});
});

it('reports collapsed float32 boundary coordinates before publishing false neighbors', async () => {
  const tool = prepareTool(
    'contiguity-lag',
    [{Value: 2}, {Value: 3}],
    {field: 'Value', criterion: 'rook'},
    {leftEdges: [119, 120.000001]}
  );
  expect(tool.issue).toBeUndefined();
  await expect(tool.run()).rejects.toThrow(/Float32 coordinate collision in feature 2/);
});

it.each([
  ['rate-smoothing', 'Excess risk', {cases: 'Cases', population: 'Population'}],
  ['contiguity-lag', 'Order 1 mean · Cases', {field: 'Cases'}],
  ['correlogram', 'Moran’s I · order 2', {field: 'Cases'}],
  ['poisson-regression', 'Poisson residual', {response: 'Cases', predictor: 'Population'}],
  ['local-moran', 'Pattern (Raw 10%)', {field: 'Cases', correction: 'Raw', alpha: '0.1'}]
] as const)('protects an existing %s output field (%s)', async (id, field, settings) => {
  const attributes = Array.from({length: 5}, (_, index) => ({
    Cases: index + 1,
    Population: 100 + index,
    [field]: index === 4 ? null : 'Existing attribute'
  }));
  const tool = prepareTool(id, attributes, settings);
  expect(tool.issue).toContain('already has the “' + field + '” field');
  await expect(tool.run()).rejects.toThrow('already has the “' + field + '” field');
  expect(attributes[0][field]).toBe('Existing attribute');
});

it('fits a constant positive Poisson response with an independent predictor', async () => {
  const tool = prepareTool(
    'poisson-regression',
    [0, 1, 2, 3].map(predictor => ({Cases: 1, Predictor: predictor})),
    {response: 'Cases', predictor: 'Predictor'}
  );
  expect(tool.issue).toBeUndefined();
  const result = await tool.run();
  expect(result.table?.[1]['Estimate']).toBeCloseTo(0);
  expect(result.features.map(feature => feature.properties['Fitted count · Cases'])).toEqual([
    1, 1, 1, 1
  ]);
});

it('validates Poisson rows, predictor variation and events on the fitted exposure sample', async () => {
  const settings = {response: 'Cases', predictor: 'Predictor', exposure: 'Exposure'};
  const prepare = (cases: number[], predictor: number[], exposure: (number | null)[]) =>
    prepareTool(
      'poisson-regression',
      cases.map((count, index) => ({
        Cases: count,
        Predictor: predictor[index],
        Exposure: exposure[index]
      })),
      settings
    );
  expect(prepare([1, 2, 3, 4], [0, 1, 2, 3], [1, null, null, null]).issue).toContain(
    'complete rows'
  );
  expect(prepare([1, 2, 3, 4], [0, 0, 0, 3], [1, 1, 1, null]).issue).toContain(
    'predictors must vary'
  );
  expect(prepare([0, 0, 0, 4], [0, 1, 2, 3], [1, 1, 1, null]).issue).toContain(
    'at least one event'
  );
  const valid = prepare([1, 2, 4, 8], [0, 1, 2, 3], [1, 1, 1, null]);
  expect(valid.issue).toBeUndefined();
  expect((await valid.run()).summary).toContainEqual({label: 'Fitted rows', value: 3});
});

function readback(values: Float32Array | Uint32Array) {
  return {readAsync: async () => new Uint8Array(values.buffer)};
}

it('counts zero-score Gi* tests without assigning them a hot or cold direction', async () => {
  createHotSpotSession.mockResolvedValueOnce({
    destroy: vi.fn(),
    run: async () => ({
      testedRowCount: 3,
      zScores: readback(new Float32Array([0, 2, -2, NaN, NaN])),
      pValues: readback(new Float32Array([0.038, 0.038, 0.038, NaN, NaN])),
      adjustedPValues: readback(new Float32Array([0.038, 0.038, 0.038, NaN, NaN])),
      neighborCounts: readback(new Uint32Array([1, 1, 1, 0, 0]))
    })
  });
  const result = await prepareTool(
    'getis-ord',
    Array.from({length: 5}, (_, index) => ({Measure: index})),
    {field: 'Measure', correction: 'Raw', alpha: '0.05'},
    {device: {destroy: vi.fn()} as unknown as Device}
  ).run();
  expect(result.features.map(feature => feature.properties['Pattern (Raw 5%)'])).toEqual([
    'Not significant',
    'Hot spot',
    'Cold spot',
    'Untested',
    'Untested'
  ]);
  expect(result.summary).toContainEqual({label: 'Tested', value: 3});
});

it.each([
  {
    name: 'one connected pair and three islands',
    observations: [1, 2, 3, 4, 5],
    leftEdges: [0, 1, 3, 5, 7],
    counts: [1, 1, 0, 0, 0],
    familySize: 2
  },
  {
    name: 'equal connected values and a differing island',
    observations: [1, 1, 1, 1, 5],
    leftEdges: [0, 1, 2, 3, 5],
    counts: [1, 2, 2, 1, 0],
    familySize: 4
  }
])('rejects Gi* when all scores are undefined with $name', async ({
  observations,
  leftEdges,
  counts,
  familySize
}) => {
  const probabilities = Float32Array.from(counts, count => (count > 0 ? 1 : NaN));
  const destroySession = vi.fn();
  createHotSpotSession.mockResolvedValueOnce({
    destroy: destroySession,
    run: async () => ({
      testedRowCount: familySize,
      zScores: readback(new Float32Array(observations.length).fill(NaN)),
      pValues: readback(probabilities),
      adjustedPValues: readback(probabilities),
      neighborCounts: readback(Uint32Array.from(counts))
    })
  });
  const tool = prepareTool(
    'getis-ord',
    observations.map(value => ({Measure: value})),
    {field: 'Measure', criterion: 'rook', correction: 'Raw'},
    {leftEdges, device: {destroy: vi.fn()} as unknown as Device}
  );
  expect(tool.issue).toBeUndefined();
  await expect(tool.run()).rejects.toThrow('No testable areas');
  expect(destroySession).toHaveBeenCalledOnce();
});

it('counts classifiable Gi* rows separately from the Bonferroni probability family', async () => {
  createHotSpotSession.mockResolvedValueOnce({
    destroy: vi.fn(),
    run: async () => ({
      testedRowCount: 3,
      zScores: readback(new Float32Array([2, NaN, -2, NaN, NaN])),
      pValues: readback(new Float32Array([0.02, 0.02, 0.04, NaN, NaN])),
      adjustedPValues: readback(new Float32Array([0.03, 0.03, 0.04, NaN, NaN])),
      neighborCounts: readback(new Uint32Array([1, 2, 1, 0, 0]))
    })
  });
  const result = await prepareTool(
    'getis-ord',
    Array.from({length: 5}, (_, index) => ({Measure: index})),
    {field: 'Measure', correction: 'Bonferroni', alpha: '0.05'},
    {device: {destroy: vi.fn()} as unknown as Device}
  ).run();
  const pattern = 'Pattern (Bonferroni 5%)';
  expect(result.features[0].properties).toMatchObject({
    'Selected p': Math.fround(0.06),
    [pattern]: 'Not significant'
  });
  expect(result.features[1].properties[pattern]).toBe('Untested');
  expect(result.summary).toEqual(
    expect.arrayContaining([
      {label: 'Tested', value: 2},
      {label: 'Untested', value: 3}
    ])
  );
  expect(result.table).toContainEqual({[pattern]: 'Untested', Areas: 3});
});

function mockMoranReadback(probabilities: Float32Array, adjusted = probabilities) {
  const destroy = vi.fn();
  const count = probabilities.length;
  const run = vi.fn(async () => ({
    localI: readback(new Float32Array(count).fill(2)),
    pValues: readback(probabilities),
    adjustedPValues: readback(adjusted),
    neighborCounts: readback(new Uint32Array(count).fill(1)),
    quadrants: readback(new Uint32Array(count).fill(1))
  }));
  createMoranSession.mockResolvedValueOnce({destroy, run});
  return {destroy, run};
}

const MIXED_PRECISION_GRID = {
  label: 'grid',
  value: JSON.stringify({
    width: 6,
    height: 1,
    spacing: [1, 1],
    firstCenter: [0.5, 0.5],
    float32Cells: {Filled: [1, 3]}
  })
};

it.each([
  {id: 'local-moran', engine: 'CPU', fields: ['p-value', 'BH adjusted p', 'Selected p']},
  {
    id: 'local-moran',
    engine: 'WebGPU',
    fields: ['Local Moran’s I', 'p-value', 'BH adjusted p', 'Selected p']
  },
  {id: 'global-spatial', engine: 'CPU', fields: []},
  {
    id: 'global-spatial',
    engine: 'WebGPU',
    fields: [
      'Global Moran’s I',
      'Global Geary’s C',
      'Global Moran p (randomization)',
      'Global Geary p (randomization)'
    ]
  },
  {id: 'rate-clusters', engine: 'CPU', fields: ['p-value', 'BH adjusted p', 'Selected p']},
  {id: 'rate-smoothing', engine: 'CPU', fields: []},
  {id: 'excess-risk', engine: 'CPU', fields: []},
  {id: 'contiguity-lag', engine: 'CPU', fields: []},
  {id: 'correlogram', engine: 'CPU', fields: []},
  {
    id: 'regression',
    engine: 'CPU',
    fields: ['Residual · Measure', 'Fitted · Measure', 'Prediction · Measure', 'Model R²']
  },
  {
    id: 'spatial-regression',
    engine: 'CPU',
    fields: ['Residual · Measure', 'Fitted · Measure', 'Prediction · Measure', 'Model R²']
  },
  {id: 'poisson-regression', engine: 'CPU', fields: ['Fitted count · Measure']},
  {id: 'probit-regression', engine: 'CPU', fields: ['Probability · Binary']}
] as const)('preserves mixed-cell thresholds through $engine $id and project restoration', async ({
  id,
  engine,
  fields
}) => {
  const tool = processingTools.find(candidate => candidate.id === id)!;
  const {request} = prepareTool(
    id,
    [1, 3, 2, 4, 7, 11].map((measure, index) => ({
      Measure: measure,
      Predictor: index,
      Population: 100,
      Binary: index % 2,
      Published: Math.fround(0.7),
      // Cell 2 has the same value as two float32 cells but still uses a double cutoff.
      Filled: index === 4 ? 0.8 : index === 0 ? 0.7 : Math.fround(0.7)
    })),
    {}
  );
  const layer = createLayer(
    {
      ...request.layer,
      features: request.layer.features.map((feature, id) => ({...feature, id})),
      summary: [MIXED_PRECISION_GRID, {label: 'float32Fields', value: '["Published"]'}]
    },
    request.layer.id
  );
  const rows = [4, 2, 0, 3, 1];
  const input = {layer, layers: [layer], rows, kind: layer.kind};
  const overrides: ToolValues = {
    field: 'Measure',
    cases: 'Measure',
    population: 'Population',
    response: id === 'probit-regression' ? 'Binary' : 'Measure',
    predictor: 'Predictor',
    criterion: 'rook',
    order: 1,
    permutations: '99'
  };
  const device = {type: 'webgpu', isLost: false} as Device;
  if (engine === 'WebGPU' && id === 'local-moran') {
    mockMoranReadback(new Float32Array(rows.length).fill(0.02));
  } else if (engine === 'WebGPU') {
    const measure = {
      statistic: 0.5,
      expected: 0,
      zNormality: 1,
      zRandomization: 1,
      pNormality: 0.5,
      pRandomization: 0.5
    };
    createGlobalSession.mockResolvedValueOnce({
      run: async () => ({
        readSummary: async () => ({
          moran: measure,
          geary: measure,
          count: rows.length,
          islandCount: 0
        })
      }),
      destroy: vi.fn()
    });
  }
  const result = await runTool(tool, {
    ...input,
    engine,
    device,
    values: getToolDefaults(tool, input, overrides),
    signal: request.signal
  });
  expect(result.summary?.filter(item => item.label === 'grid')).toEqual([MIXED_PRECISION_GRID]);
  const precision = result.summary?.filter(item => item.label === 'float32Fields');
  expect(precision).toHaveLength(1);
  expect(JSON.parse(String(precision?.[0].value))).toEqual(['Published', ...fields]);
  expect(result.features.map(feature => feature.id)).toEqual(rows);

  const saved = createLayer(result, 'published-statistics');
  const project = saveMapProject(
    {layers: [saved], active: saved.id, filters: DEFAULT_FILTERS, selected: null},
    {
      camera: {longitude: 2, latitude: 0.5, zoom: 2},
      basemap: 'None',
      showGrid: false,
      showLabels: false,
      comparison: '',
      split: 0.5
    }
  );
  const {
    layers: [reopened]
  } = loadMapProject(project);
  const filter = processingTools.find(candidate => candidate.id === 'filter')!;
  const filterInput = {
    layer: reopened,
    layers: [reopened],
    rows: reopened.features.map((_, index) => index),
    kind: reopened.kind,
    signal: request.signal,
    engine: 'CPU' as const
  };
  const mixed = await runTool(filter, {
    ...filterInput,
    values: {field: 'Filled', operator: 'atLeast', value: '0.7'}
  });
  expect(mixed.features.map(feature => feature.id)).toEqual([4, 2, 0, 3, 1]);
  const whole = await runTool(filter, {
    ...filterInput,
    values: {field: 'Published', operator: 'atLeast', value: '0.7'}
  });
  expect(whole.features.map(feature => feature.id)).toEqual(rows);
});

it.each([
  'CPU',
  'WebGPU'
] as const)('retains a significant %s row when filtering saved p-values at the same threshold', async engine => {
  const {request} = prepareTool(
    'local-moran',
    [0, 2, ...new Array<number>(41).fill(1)].map(value => ({
      Measure: value,
      Published: Math.fround(0.1)
    })),
    {field: 'Measure', criterion: 'rook', permutations: '999', correction: 'Raw', alpha: '0.05'}
  );
  const layer = createLayer(
    {
      ...request.layer,
      summary: [{label: 'float32Fields', value: '["Published"]'}]
    },
    request.layer.id
  );
  const local = processingTools.find(tool => tool.id === 'local-moran')!;
  const filter = processingTools.find(tool => tool.id === 'filter')!;
  const device = {type: 'webgpu', isLost: false} as Device;
  if (engine === 'WebGPU') {
    const probabilities = new Float32Array(request.rows.length).fill(0.06);
    probabilities[0] = 0.05;
    mockMoranReadback(probabilities);
  }
  const result = await runTool(local, {...request, layer, layers: [layer], device, engine});
  expect(result.features[0].properties['Selected p']).toBe(Math.fround(0.05));
  expect(result.features[0].properties['Pattern (Raw 5%)']).toBe(
    engine === 'CPU' ? 'Low–high' : 'High–high'
  );

  const saved = createLayer(result, 'saved-statistics');
  const names = JSON.parse(
    String(saved.summary?.find(item => item.label === 'float32Fields')?.value ?? '[]')
  );
  expect(names).toEqual(
    expect.arrayContaining(['Published', 'p-value', 'BH adjusted p', 'Selected p'])
  );
  expect(names.includes('Local Moran’s I')).toBe(engine === 'WebGPU');
  expect(names).not.toContain('Neighbors');
  const filterInput = {
    ...request,
    layer: saved,
    layers: [saved],
    values: {field: 'Selected p', operator: 'atMost', value: '0.05'}
  };
  expect(packFilter(filterInput).range.maximum).toBe(0.05);
  const selected = await runTool(filter, {...filterInput, engine: 'CPU'});
  expect(selected.features).toContainEqual(result.features[0]);
});

it('uses GPU-smoothed rates in selected order and preserves excluded rows', async () => {
  const device = {type: 'webgpu', isLost: false} as Device;
  const tool = prepareTool(
    'rate-clusters',
    [20, 10, 30, 5, 7, 50].map((cases, index) => ({
      Cases: cases,
      Population: index === 1 ? 0 : 100
    })),
    {cases: 'Cases', population: 'Population', scale: '1000'},
    {device}
  );
  const rows = [5, 1, 3, 4, 2, 0];
  const smoothed = [480, null, 52, 75, 290, 200];
  tool.request.rows = rows;
  tool.request.layer.summary = [MIXED_PRECISION_GRID];
  runRates.mockResolvedValueOnce({
    source: 'WebGPU (GPUEmpiricalBayesRates, gpuExpression).',
    features: rows.map((row, index) => {
      const feature = tool.request.layer.features[row];
      return {
        ...feature,
        properties: {...feature.properties, 'Smoothed per 1000': smoothed[index]}
      };
    }),
    style: {field: 'Smoothed per 1000'},
    summary: [
      {label: 'Valid pairs', value: 5},
      MIXED_PRECISION_GRID,
      {label: 'float32Fields', value: '["Smoothed per 1000"]'}
    ]
  });
  const {run} = mockMoranReadback(new Float32Array([0.02, NaN, 0.04, 0.03, 0.06, 0.07]));
  const calculateRates = vi.spyOn(statisticsInput, 'calculateRates').mockImplementation(() => {
    throw new Error('WebGPU rate clusters must use GPU rates');
  });
  try {
    const result = await tool.run();
    expect(runRates).toHaveBeenLastCalledWith(expect.objectContaining({device, rows}), false);
    expect(calculateRates).not.toHaveBeenCalled();
    expect(run).toHaveBeenCalledWith(new Float32Array([480, NaN, 52, 75, 290, 200]));
    expect(result.features.map(feature => feature.properties['Smoothed per 1000'])).toEqual(
      smoothed
    );
    expect(result.features[1].properties['Pattern (BH 5%)']).toBe('Untested');
    expect(result.source).toContain('WebGPU (GPUEmpiricalBayesRates, gpuExpression).');
    expect(result.summary).toContainEqual({label: 'Valid pairs', value: 5});
    expect(result.summary?.filter(item => item.label === 'grid')).toEqual([MIXED_PRECISION_GRID]);
    const precision = result.summary?.filter(item => item.label === 'float32Fields');
    expect(precision).toHaveLength(1);
    const names = JSON.parse(String(precision?.[0].value ?? '[]'));
    expect(names).toEqual(
      expect.arrayContaining([
        ...statisticsInput.getRateFields(tool.request.values),
        'Local Moran’s I',
        'Selected p'
      ])
    );
  } finally {
    calculateRates.mockRestore();
  }
});

it('registers both statistics engines and reports the engine that handled an automatic run', async () => {
  for (const native of statisticsTools) {
    const tool = processingTools.find(candidate => candidate.id === native.id);
    expect(tool?.engines?.CPU?.run, native.id).toBeTypeOf('function');
    expect(tool?.engines?.WebGPU?.run, native.id).toBeTypeOf('function');
  }
  const rateClusters = processingTools.find(candidate => candidate.id === 'rate-clusters');
  expect(rateClusters?.contributors).toContain('GPUEmpiricalBayesRates');
  expect(rateClusters?.contributors).not.toContain('gpuExpression');
  const {request} = prepareTool(
    'local-moran',
    [1, 2, 4, 8, 16].map(value => ({Measure: value})),
    {field: 'Measure', criterion: 'rook', permutations: '99', correction: 'Raw'}
  );
  const tool = processingTools.find(candidate => candidate.id === 'local-moran')!;
  const destroyDevice = vi.fn();
  const device = {type: 'webgpu', isLost: false, destroy: destroyDevice} as unknown as Device;
  mockMoranReadback(new Float32Array(5).fill(0.02));
  const gpu = await runTool(tool, {...request, device});
  expect(gpu.summary).toContainEqual({label: 'Engine', value: 'WebGPU'});
  expect(destroyDevice).not.toHaveBeenCalled();

  vi.stubGlobal('navigator', {});
  try {
    const cpu = await runTool(tool, request);
    expect(cpu.summary).toContainEqual({label: 'Engine', value: 'CPU'});
    expect(cpu.summary).toContainEqual({
      label: 'Engine selection',
      value: 'WebGPU unavailable. Ran on CPU.'
    });
    expect(Object.keys(cpu.features[0].properties).sort()).toEqual(
      Object.keys(gpu.features[0].properties).sort()
    );
    expect(request).not.toHaveProperty('engine');
    await expect(runTool(tool, {...request, engine: 'WebGPU'})).rejects.toThrow(
      'WebGPU is unavailable'
    );
  } finally {
    vi.unstubAllGlobals();
  }
});

it.each([
  {initiallyBorrowed: true},
  {initiallyBorrowed: false}
])('keeps the original ownership when the run device changes (initially borrowed $initiallyBorrowed)', async ({
  initiallyBorrowed
}) => {
  const destroyBorrowed = vi.fn();
  const destroyCreated = vi.fn();
  const borrowed = {destroy: destroyBorrowed} as unknown as Device;
  const created = {destroy: destroyCreated} as unknown as Device;
  const release = vi.fn();
  const acquireDevice = vi
    .spyOn(devices, 'acquireSharedDevice')
    .mockResolvedValueOnce({device: created, release});
  const {destroy: destroySession} = mockMoranReadback(new Float32Array(5).fill(0.02));
  const tool = prepareTool(
    'local-moran',
    Array.from({length: 5}, (_, index) => ({Measure: index})),
    {field: 'Measure'},
    {device: initiallyBorrowed ? borrowed : undefined}
  );
  tool.request.progress = fraction => {
    if (fraction === 0.4) tool.request.device = initiallyBorrowed ? undefined : borrowed;
  };
  try {
    await tool.run();
    expect(createMoranSession).toHaveBeenLastCalledWith(
      initiallyBorrowed ? borrowed : created,
      expect.anything(),
      'queen',
      999
    );
    expect(destroySession).toHaveBeenCalledOnce();
    expect(destroyBorrowed).not.toHaveBeenCalled();
    expect(destroyCreated).not.toHaveBeenCalled();
    expect(release).toHaveBeenCalledTimes(initiallyBorrowed ? 0 : 1);
    expect(acquireDevice).toHaveBeenCalledTimes(initiallyBorrowed ? 0 : 1);
  } finally {
    acquireDevice.mockRestore();
  }
});

it.each([
  {correction: 'Raw', threshold: '0.01', boundary: 0.01, tested: 25},
  {correction: 'Raw', threshold: '0.05', boundary: 0.05, tested: 25},
  {correction: 'Raw', threshold: '0.1', boundary: 0.1, tested: 25},
  {correction: 'BH', threshold: '0.05', boundary: 0.05, tested: 25},
  {correction: 'Bonferroni', threshold: '0.01', boundary: 0.002, tested: 5},
  {correction: 'Bonferroni', threshold: '0.05', boundary: 0.002, tested: 25}
])('saves inclusive $correction labels at $threshold with float32 readback', async ({
  correction,
  threshold,
  boundary,
  tested
}) => {
  const count = tested + 1;
  const probabilities = Float32Array.from({length: count}, () => 0.75);
  probabilities.set([Math.max(0.002, boundary - 0.002), boundary, boundary + 0.002, 0.02, 0.02]);
  probabilities[count - 1] = -1;
  const adjusted = probabilities.slice();
  adjusted[3] = 0.05;
  adjusted[4] = 0.06;
  const destroyDevice = vi.fn();
  const borrowed = {destroy: destroyDevice} as unknown as Device;
  const {destroy: destroySession} = mockMoranReadback(probabilities, adjusted);
  const tool = prepareTool(
    'local-moran',
    Array.from({length: count}, (_, index) => ({Measure: index})),
    {field: 'Measure', permutations: '999', correction, alpha: threshold},
    {device: borrowed}
  );
  expect(tool.issue).toBeUndefined();
  const result = await tool.run();
  expect(createMoranSession).toHaveBeenLastCalledWith(borrowed, expect.anything(), 'queen', 999);
  expect(destroySession).toHaveBeenCalledOnce();
  expect(destroyDevice).not.toHaveBeenCalled();
  const patternField = `Pattern (${correction} ${Number(threshold) * 100}%)`;
  expect(result.features.slice(0, 3).map(feature => feature.properties[patternField])).toEqual([
    'High–high',
    'High–high',
    'Not significant'
  ]);
  expect(result.features[1].properties['Selected p']).toBe(Math.fround(Number(threshold)));
  expect(result.features[3].properties['Pattern (BH 5%)']).toBe('High–high');
  expect(result.features[4].properties['Pattern (BH 5%)']).toBe('Not significant');
  if (correction === 'BH') {
    expect(result.features[4].properties['Selected p']).toBe(Math.fround(0.06));
  } else if (correction === 'Raw' && threshold === '0.05') {
    expect(result.features[4].properties).toMatchObject({
      [patternField]: 'High–high',
      'Selected p': Math.fround(0.02)
    });
  }
  expect(result.features[count - 1].properties[patternField]).toBe('Untested');
  expect(result.summary).toContainEqual({label: 'Tested', value: tested});
});
