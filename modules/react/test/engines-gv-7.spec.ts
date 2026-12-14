// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it, vi} from 'vitest';
import type {MapFeature} from '../src/map/features';
import {executeTool} from '../src/workspace/processing/execution';
import boundaries from '../src/workspace/processing/gpu/boundaries';
import calculate from '../src/workspace/processing/gpu/calculate';
import explode from '../src/workspace/processing/gpu/explode';
import extract from '../src/workspace/processing/gpu/extract';
import filter from '../src/workspace/processing/gpu/filter';
import joinAttributes from '../src/workspace/processing/gpu/join-attributes';
import mergeLayers from '../src/workspace/processing/gpu/merge-layers';
import {gridPolygon} from '../src/workspace/processing/raster-grid';
import type {ToolRun, ToolValues} from '../src/workspace/processing/types';
import {vectorTools} from '../src/workspace/processing/vector';
import {emptyWorkflow, runWorkflow} from '../src/workspace/processing/workflow-model';
import {runMapRecipe} from '../src/workspace/recipe';
import {createLayer, loadLayers, saveLayers} from '../src/workspace/session';

const engines = {
  boundaries,
  calculate,
  explode,
  extract,
  filter,
  'join-attributes': joinAttributes,
  'merge-layers': mergeLayers
};
type ToolId = keyof typeof engines;

function point(id: string, left: number | string | null, right: number, key?: string): MapFeature {
  return {
    type: 'Feature',
    id,
    geometry: {type: 'Point', coordinates: [0, 0]},
    properties: {left, right, key}
  };
}

const points = createLayer(
  {
    name: 'Samples',
    features: [
      point('boundary', 0.1, 3, '  A '),
      point('below', '0.09999999999999999', 2, '001'),
      point('missing', null, 4),
      point('above', 0.10000000000000002, 0, '1'),
      point('large', 2 ** 24 + 1, 2 ** 24, ' ')
    ]
  },
  'samples'
);
function makeInput(
  layer: ToolRun['layer'],
  rows: readonly number[],
  values: ToolValues = {},
  others: readonly ToolRun['layer'][] = []
): ToolRun {
  return {
    layer,
    rows,
    values,
    layers: [layer, ...others],
    kind: layer.kind,
    signal: new AbortController().signal
  };
}

async function getDevice() {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Row engine parity requires WebGPU.');
  return device;
}

function runCPU(id: ToolId, input: ToolRun) {
  const tool = vectorTools.find(candidate => candidate.id === id)!;
  return Promise.resolve().then(() => tool.run(input));
}

function useBothEngines(id: ToolId) {
  const tool = vectorTools.find(candidate => candidate.id === id)!;
  return {...tool, engine: 'WebGPU' as const, engines: {CPU: {run: tool.run}, WebGPU: engines[id]}};
}

async function compare(id: ToolId, input: ToolRun) {
  const cpu = await runCPU(id, input);
  const gpu = await engines[id].run({...input, device: await getDevice()});
  expect(gpu.features).toEqual(cpu.features);
  expect(gpu.name).toEqual(cpu.name);
  expect(gpu.style).toEqual(cpu.style);
  expect(gpu.summary).toEqual(cpu.summary);
  expect(createLayer(gpu, 'gpu').kind).toBe(createLayer(cpu, 'cpu').kind);
  expect(gpu.source).toContain('WebGPU');
  expect(gpu.source).toContain(engines[id].contributors![0]);
  return gpu;
}

it('extracts the selected rows in caller order and keeps the shared device live', async () => {
  const input = makeInput(points, [3, 0]);
  const device = await getDevice();
  const destroyDevice = vi.spyOn(device, 'destroy');
  const progress = vi.fn();
  try {
    const cpu = await runCPU('extract', input);
    const gpu = await extract.run({...input, device, progress});
    expect(gpu.features).toEqual(cpu.features);
    expect(gpu.style).toEqual(cpu.style);
    expect(gpu.features.map(feature => feature.id)).toEqual(['above', 'boundary']);
    expect(gpu.source).toContain('WebGPU (GPUGather)');
    expect(progress).toHaveBeenLastCalledWith(1, expect.any(String));
    expect(destroyDevice).not.toHaveBeenCalled();
    await expect(runCPU('extract', {...input, rows: []})).rejects.toThrow('Select at least one');
    await expect(Promise.resolve(extract.run({...input, rows: [], device}))).rejects.toThrow(
      'Select at least one'
    );
  } finally {
    destroyDevice.mockRestore();
  }
}, 120000);

it.each([
  ['atLeast', '0.1', ['above', 'boundary']],
  ['above', '0.1', ['above']],
  ['atMost', '0.1', ['boundary', 'below']],
  ['below', '0.1', ['below']],
  ['missing', '', ['missing']],
  ['present', '', ['above', 'boundary', 'below']],
  ['equals', '  a ', ['boundary']],
  ['notEqual', '  a ', ['above', 'below']]
])(
  'filters %s with CPU row order and precision',
  async (operator, value, expected) => {
    const field = operator === 'equals' || operator === 'notEqual' ? 'key' : 'left';
    const result = await compare(
      'filter',
      makeInput(points, [3, 0, 2, 1], {field, operator, value})
    );
    expect(result.features.map(feature => feature.id)).toEqual(expected);
  },
  120000
);

it('rejects empty filter results and directs substring and prefix filters to CPU', async () => {
  const device = await getDevice();
  const input = makeInput(points, [0, 1, 2, 3], {field: 'left', operator: 'above', value: 100});
  await expect(runCPU('filter', input)).rejects.toThrow('No features match');
  await expect(Promise.resolve(filter.run({...input, device}))).rejects.toThrow(
    'No features match'
  );
  for (const operator of ['contains', 'startsWith']) {
    const text = {...input, values: {field: 'key', operator, value: '00'}};
    expect(filter.supports?.(text)).toBe(false);
    expect((await runCPU('filter', text)).features.map(feature => feature.id)).toEqual(['below']);
    await expect(Promise.resolve(filter.run({...text, device}))).rejects.toThrow('CPU engine');
  }
}, 120000);

it.each([
  ['atLeast', ['cell-1', 'cell-0', 'cell-3', 'cell-1']],
  ['below', ['cell-2']]
])(
  'filters a mixed-precision raster with %s in selection order',
  async (operator, expected) => {
    const below = Math.fround(0.7);
    const layer = createLayer(
      {
        name: 'Filled',
        features: [3, 2, 0, 1].map(pixel => ({
          type: 'Feature',
          id: 'cell-' + pixel,
          geometry: gridPolygon([0, 0, 2, 2], 2, 2, pixel),
          properties: {Filled: pixel === 0 ? 0.7 : pixel === 2 ? (below + 0.7) / 2 : below}
        })),
        summary: [
          {
            label: 'grid',
            value: JSON.stringify({
              width: 2,
              height: 2,
              spacing: [1, 1],
              firstCenter: [0.5, 1.5],
              float32Cells: {Filled: [1, 3]}
            })
          }
        ]
      },
      'mixed-raster'
    );
    const [reopened] = loadLayers(saveLayers([layer]));
    const input = makeInput(reopened, [3, 1, 2, 0, 3], {field: 'Filled', operator, value: '0.7'});
    const filtered = await compare('filter', input);
    expect(filtered.features.map(feature => feature.id)).toEqual(expected);
    if (operator === 'atLeast') {
      const [published] = loadLayers(saveLayers([createLayer(filtered, 'repeated-filter')]));
      const second = await compare('filter', makeInput(published, [0, 1, 2, 3], input.values));
      expect(second.features.map(feature => feature.id)).toEqual(expected);
      const result = await runMapRecipe(
        reopened,
        {
          name: 'Keep filled signals',
          steps: [
            {type: 'calculate', operator: 'add', left: 'Filled', right: 'Filled', field: 'Doubled'},
            {type: 'filter', operator, field: 'Filled', value: 0.7}
          ]
        },
        [3, 1, 2, 0],
        {engine: 'WebGPU', device: await getDevice()}
      );
      expect(result.preview.features.map(feature => feature.id)).toEqual([
        'cell-1',
        'cell-0',
        'cell-3'
      ]);
      expect(result.preview.summary).toContainEqual(reopened.summary![0]);
      expect(result.trace.map(step => step.engine)).toEqual(['WebGPU', 'WebGPU']);
    }
  },
  120000
);

it.each([
  ['atMost', ['equal', 'lower']],
  ['below', ['lower']],
  ['atLeast', ['equal', 'higher']],
  ['above', ['higher']]
])(
  'uses the stored float32 boundary in a Calculate → Filter recipe for %s',
  async (operator, expected) => {
    const layer = createLayer(
      {
        name: 'Decimal thresholds',
        features: [point('equal', 0.1, 0), point('lower', 0.09, 0), point('higher', 0.11, 0)]
      },
      'decimal-thresholds'
    );
    const input = makeInput(layer, [0, 1, 2]);
    const device = await getDevice();
    const model = emptyWorkflow('Calculation and filter');
    model.steps = [
      {
        id: 'step-1',
        toolId: 'calculate',
        source: 'active',
        name: '',
        keep: false,
        values: {operator: 'add', left: 'left', right: 'right', field: 'Calculated'}
      },
      {
        id: 'step-2',
        toolId: 'filter',
        source: 'step-1',
        name: '',
        keep: true,
        values: {operator, field: 'Calculated', value: '0.1'}
      }
    ];
    const processingTools = [useBothEngines('calculate'), useBothEngines('filter')];
    const automatic = await runWorkflow(
      model,
      input,
      {
        processingTools,
        runTool: (tool, run) => executeTool(tool, {...run, device})
      },
      {signal: input.signal}
    );
    const cpuModel = {
      ...model,
      steps: model.steps.map(step => ({...step, engine: 'CPU' as const}))
    };
    const cpu = await runWorkflow(
      cpuModel,
      input,
      {
        processingTools,
        runTool: executeTool
      },
      {signal: input.signal}
    );
    const computed = automatic.get('step-1')!.layer;
    expect(computed.features[0].properties['Calculated']).toBe(Math.fround(0.1));
    expect(computed.summary).toContainEqual({label: 'float32Fields', value: '["Calculated"]'});
    const result = automatic.get('step-2')!.layer;
    expect(result.features.map(feature => feature.id)).toEqual(expected);
    expect(cpu.get('step-2')!.layer.features.map(feature => feature.id)).toEqual(expected);
    expect(result.summary).toContainEqual({label: 'float32Fields', value: '["Calculated"]'});
  },
  120000
);

it.each([
  ['add', 3.1],
  ['subtract', -2.9],
  ['multiply', 0.3],
  ['divide', 0.1 / 3],
  ['percentChange', ((0.1 - 3) / 3) * 100],
  ['normalizedDifference', (0.1 - 3) / (0.1 + 3)]
])(
  'calculates %s with float32 precision and preserves missing operands',
  async (operator, expected) => {
    const input = makeInput(points, [2, 0, 3], {
      field: ' Result ',
      left: 'left',
      right: 'right',
      operator
    });
    const cpu = await runCPU('calculate', input);
    const gpu = await calculate.run({...input, device: await getDevice()});
    expect(gpu.name).toBe('Result');
    expect(gpu.style).toEqual(cpu.style);
    expect(gpu.source).toContain('WebGPU (GPURasterArithmetic)');
    expect(gpu.features[0]).toEqual(cpu.features[0]);
    expect(gpu.features[0].properties['Result']).toBeNull();
    expect(cpu.features[1].properties['Result']).toBeCloseTo(expected, 12);
    expect(gpu.features[1].properties['Result']).toBeCloseTo(expected, 4);
    if (operator === 'divide' || operator === 'percentChange')
      expect(gpu.features[2].properties['Result']).toBeNull();
  },
  120000
);

it('rounds calculation operands to float32 and leaves nonfinite results blank', async () => {
  const layer = createLayer(
    {
      name: 'Large values',
      features: [
        point('round', 2 ** 24 + 1, 2 ** 24),
        point('overflow', 1e30, 1e20),
        point('finite', 2, 3)
      ]
    },
    'large-values'
  );
  const input = makeInput(layer, [0, 1, 2], {
    field: 'Result',
    left: 'left',
    right: 'right',
    operator: 'subtract'
  });
  const device = await getDevice();
  expect((await runCPU('calculate', input)).features[0].properties['Result']).toBe(1);
  expect((await calculate.run({...input, device})).features[0].properties['Result']).toBe(0);
  const multiply = {...input, rows: [1, 2], values: {...input.values, operator: 'multiply'}};
  const cpu = await runCPU('calculate', multiply);
  const gpu = await calculate.run({...multiply, device});
  expect(cpu.features[0].properties['Result']).toBeCloseTo(1e50, -36);
  expect(gpu.features[0].properties['Result']).toBeNull();
  expect(gpu.features[1].properties['Result']).toBe(6);
}, 120000);

it('scales large ratios on the GPU and directs out-of-range operands to CPU', async () => {
  const layer = createLayer(
    {
      name: 'Range limits',
      features: [
        point('large sum', 3e38, 1e38),
        point('large difference', 3e38, -3e38),
        point('rounds to zero', 1, 1e-50),
        point('outside float32', 1e40, 1)
      ]
    },
    'range-limits'
  );
  const device = await getDevice();
  const values = {field: 'Result', left: 'left', right: 'right'};
  const normalized = makeInput(layer, [0], {...values, operator: 'normalizedDifference'});
  const percent = makeInput(layer, [1], {...values, operator: 'percentChange'});
  for (const [input, expected] of [
    [normalized, 0.5],
    [percent, -200]
  ] as const) {
    const cpu = await runCPU('calculate', input);
    const gpu = await calculate.run({...input, device});
    expect(cpu.features[0].properties['Result']).toBeCloseTo(expected, 10);
    expect(gpu.features[0].properties['Result']).toBeCloseTo(expected, 4);
  }
  const division = makeInput(layer, [0, 2], {...values, operator: 'divide'});
  expect((await runCPU('calculate', division)).features[1].properties['Result']).toBe(1e50);
  const divided = await calculate.run({...division, device});
  expect(divided.features[0].properties['Result']).toBeCloseTo(3, 4);
  expect(divided.features[1].properties['Result']).toBeNull();
  const outside = makeInput(layer, [3], {...values, operator: 'divide'});
  expect((await runCPU('calculate', outside)).features[0].properties['Result']).toBe(1e40);
  await expect(Promise.resolve(calculate.run({...outside, device}))).rejects.toThrow(
    /float32 range.*CPU engine/
  );
}, 120000);

const shell = [
  [0, 0],
  [2, 0],
  [2, 2],
  [0, 2],
  [0, 0]
];
const hole = [
  [0.25, 0.25],
  [0.25, 0.5],
  [0.5, 0.25],
  [0.25, 0.25]
];
const adjacent = [
  [2, 0],
  [4, 0],
  [4, 2],
  [2, 2],
  [2, 0]
];
const island = [
  [6, 0],
  [7, 0],
  [7, 1],
  [6, 0]
];

const polygons = createLayer(
  {
    name: 'Areas',
    features: [
      {
        type: 'Feature',
        id: 'single',
        geometry: {type: 'Polygon', coordinates: [adjacent]},
        properties: {name: 'second', magnitude: Math.fround(0.1)}
      },
      {
        type: 'Feature',
        id: 'multiple',
        geometry: {type: 'MultiPolygon', coordinates: [[shell, hole], [island]]},
        properties: {'part.number': 0, 'source.id': 'existing', magnitude: Math.fround(0.1)}
      }
    ],
    summary: [{label: 'float32Fields', value: '["magnitude"]'}]
  },
  'areas'
);

it('splits multipart polygons and preserves holes, provenance and prefix collisions', async () => {
  const result = await compare('explode', makeInput(polygons, [1, 0]));
  expect(result.features.map(feature => feature.geometry)).toEqual([
    {type: 'Polygon', coordinates: [shell, hole]},
    {type: 'Polygon', coordinates: [island]},
    {type: 'Polygon', coordinates: [adjacent]}
  ]);
  expect(result.features.map(feature => feature.properties['part.part.number'])).toEqual([1, 2, 1]);
  expect(result.features.map(feature => feature.properties['part.part.row'])).toEqual([2, 2, 1]);
  expect(result.summary).toEqual(polygons.summary);
}, 120000);

it('uses the same part indices for multipart points and lines', async () => {
  const mixed = createLayer(
    {
      name: 'Paths and points',
      features: [
        {
          type: 'Feature',
          geometry: {
            type: 'MultiPoint',
            coordinates: [
              [0, 0],
              [1, 1]
            ]
          },
          properties: {}
        },
        {
          type: 'Feature',
          geometry: {
            type: 'MultiLineString',
            coordinates: [
              [
                [0, 0],
                [1, 1]
              ],
              [
                [1, 1],
                [2, 2]
              ]
            ]
          },
          properties: {}
        }
      ]
    },
    'multipart'
  );
  const gpu = await compare('explode', makeInput(mixed, [1, 0]));
  expect(gpu.features.map(feature => feature.geometry.type)).toEqual([
    'LineString',
    'LineString',
    'Point',
    'Point'
  ]);
}, 120000);

it('extracts all shell and hole boundaries without collapsing an edge shared by features', async () => {
  const result = await compare('boundaries', makeInput(polygons, [1, 0]));
  expect(result.features.map(feature => feature.geometry)).toEqual([
    {type: 'MultiLineString', coordinates: [shell, hole, island]},
    {type: 'LineString', coordinates: adjacent}
  ]);
  expect(result.summary).toEqual(polygons.summary);
}, 120000);

it('appends another layer in source order and preserves mixed geometry and field collisions', async () => {
  const result = await compare(
    'merge-layers',
    makeInput(points, [3, 0], {target: polygons.id}, [polygons])
  );
  expect(result.features.map(feature => feature.properties['source.source.id'])).toEqual([
    'above',
    'boundary',
    'single',
    'multiple'
  ]);
  expect(result.features.map(feature => feature.properties['source.source.row'])).toEqual([
    4, 1, 1, 2
  ]);
  expect(result.features[3].properties['source.id']).toBe('existing');
  expect(result.summary).toEqual(polygons.summary);
}, 120000);

it('budgets sparse Explode and Merge selections by emitted fields and keeps source-wide prefixes', async () => {
  const rowCount = 4_000;
  const fields = Object.fromEntries(
    Array.from({length: 1_000}, (_, index) => ['unused' + index, index])
  );
  const sparse = createLayer(
    {
      name: 'Sparse selection',
      features: [
        {
          type: 'Feature',
          id: 'selected',
          geometry: {type: 'MultiPoint', coordinates: Array.from({length: rowCount}, () => [1, 2])},
          properties: {left: 1}
        },
        {...point('unselected', 0, 0), properties: {...fields, 'part.number': 0, 'source.id': 0}}
      ]
    },
    'sparse'
  );
  const appended = createLayer(
    {
      name: 'Append',
      features: Array.from({length: rowCount}, (_, index) => ({
        ...point('target-' + index, 1, 0),
        properties: {left: 1}
      }))
    },
    'appended'
  );
  const parts = await compare('explode', makeInput(sparse, [0]));
  expect(parts.features).toHaveLength(rowCount);
  expect(parts.features[rowCount - 1].properties['part.part.number']).toBe(rowCount);
  const merged = await compare(
    'merge-layers',
    makeInput(sparse, [0], {target: appended.id}, [appended])
  );
  expect(merged.features).toHaveLength(rowCount + 1);
  expect(merged.features[0].properties['source.source.id']).toBe('selected');
  expect(merged.features[rowCount].properties['source.source.row']).toBe(rowCount);
}, 120000);

const lookup = createLayer(
  {
    name: 'Lookup',
    features: [
      {...point('first', 0, 0, 'a'), properties: {key: 'a', label: 'first'}},
      {...point('zero', 0, 0, '001'), properties: {key: '001', label: 'leading zeros'}},
      {...point('duplicate', 0, 0, ' A '), properties: {key: ' A ', label: 'second'}},
      {...point('blank', 0, 0, ' '), properties: {key: ' ', label: 'blank'}}
    ]
  },
  'lookup'
);
const joinFields = {target: lookup.id, field: 'key', foreign: 'key', ignoreCase: true};

it.each([
  ['left', 'first', ['leading zeros', null, 'first', null, null]],
  ['inner', 'all', ['leading zeros', 'first', 'second']],
  ['unmatched', 'all', [undefined, undefined, undefined]]
])(
  'joins %s with %s matches in CPU order',
  async (mode, duplicates, labels) => {
    const result = await compare(
      'join-attributes',
      makeInput(points, [1, 3, 0, 2, 4], {...joinFields, mode, duplicates}, [lookup])
    );
    expect(result.features.map(feature => feature.properties['joined.label'])).toEqual(labels);
    expect(result.source).toContain('2 of 5 source rows matched');
  },
  120000
);

it('rejects unselected duplicate lookup keys using one GPU-reduced status word', async () => {
  const input = makeInput(points, [1], {...joinFields, mode: 'left', duplicates: 'reject'}, [
    lookup
  ]);
  await expect(runCPU('join-attributes', input)).rejects.toThrow('lookup key is not unique');
  const device = await getDevice();
  const createBuffer = device.createBuffer.bind(device);
  const duplicateReads: Array<{id: string; offset?: number; length?: number}> = [];
  const createSpy = vi.spyOn(device, 'createBuffer').mockImplementation(props => {
    const buffer = createBuffer(props);
    if (buffer.id.includes('lookup-key-count')) {
      const read = buffer.readAsync.bind(buffer);
      vi.spyOn(buffer, 'readAsync').mockImplementation((offset, length) => {
        duplicateReads.push({id: buffer.id, offset, length});
        return read(offset, length);
      });
    }
    return buffer;
  });
  try {
    await expect(Promise.resolve(joinAttributes.run({...input, device}))).rejects.toThrow(
      'lookup key is not unique'
    );
    expect(duplicateReads).toEqual([{id: 'maximum-lookup-key-count', offset: 0, length: 4}]);
  } finally {
    createSpy.mockRestore();
  }
  const caseSensitive = {...input, values: {...input.values, ignoreCase: false}};
  const result = await compare('join-attributes', caseSensitive);
  expect(result.features[0].properties['joined.label']).toBe('leading zeros');
  expect(result.source).toContain('GPUReduction');
}, 120000);
