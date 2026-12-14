// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {expect, it} from 'vitest';
import type {MapFeature} from '../src/map/features';
import {projectWorkerInput, restoreWorkerInput} from '../src/workspace/processing/cpu/worker-input';
import {normalizeRatioOperands} from '../src/workspace/processing/gpu/calculate';
import explode from '../src/workspace/processing/gpu/explode';
import extract, {publishExtract} from '../src/workspace/processing/gpu/extract';
import filter, {packFilter} from '../src/workspace/processing/gpu/filter';
import {checkResultCells, checkRowCapacity} from '../src/workspace/processing/gpu/gv-7-graph';
import {packOffsets} from '../src/workspace/processing/gpu/gv-7-offsets';
import {getFloat32Summary} from '../src/workspace/processing/gpu/gv-7-precision';
import {assembleJoin, packJoinKeys} from '../src/workspace/processing/gpu/join-attributes';
import mergeLayers from '../src/workspace/processing/gpu/merge-layers';
import {executePipeline, preparePipeline} from '../src/workspace/processing/pipeline';
import {getGrid, gridPolygon} from '../src/workspace/processing/raster-grid';
import {processingTools, runTool} from '../src/workspace/processing/registry';
import {runMapRecipe} from '../src/workspace/recipe';
import {rememberMapRangeRows} from '../src/workspace/gpu-filter';
import {createLayer, filterRows, loadLayers, saveLayers} from '../src/workspace/session';

function feature(properties: MapFeature['properties'], id = 'point'): MapFeature {
  return {type: 'Feature', id, properties, geometry: {type: 'Point', coordinates: [0, 0]}};
}

const layer = createLayer(
  {
    name: 'Observations',
    features: [
      feature({key: ' 001 ', measure: 0.1, 'joined.label': 'existing'}, 'first'),
      feature({key: 'a', measure: '0.09999999999999999'}, 'second'),
      feature({key: ' ', measure: null}, 'missing'),
      feature({key: 1, measure: 0.10000000000000002}, 'numeric'),
      feature({key: '  A ', measure: {toString: 'literal'}}, 'formatted')
    ]
  },
  'observation-layer'
);

const target = createLayer(
  {
    name: 'Lookup',
    features: [
      feature({key: 'A', label: 'one'}),
      feature({key: '1', label: 'number'}),
      feature({key: ' A ', label: 'two'}),
      feature({key: null, label: 'null'})
    ]
  },
  'lookup-layer'
);

it('packs zero-child owners and rejects offsets outside the contributor range', () => {
  expect(packOffsets(4, owner => [2, 0, 1, 3][owner])).toEqual({
    offsets: Uint32Array.of(0, 2, 2, 3, 6),
    childCount: 6
  });
  expect(() => packOffsets(2, () => 2 ** 31)).toThrow('uint32 offset limit');
});

it('checks row count, device binding bytes, working bytes and output cells', () => {
  const device = {limits: {maxStorageBufferBindingSize: 128, maxBufferSize: 512}} as Pick<
    Device,
    'limits'
  >;
  expect(() => checkRowCapacity(device, 'Filter', 250_001, 4, 16)).toThrow('250,000 rows');
  expect(() => checkRowCapacity(device, 'Filter', 20, 132, 256)).toThrow('128-byte WebGPU storage');
  expect(() => checkRowCapacity(device, 'Filter', 20, 128, 129 * 1024 * 1024)).toThrow('128 MiB');
  expect(() => checkResultCells('Explode', 8_000, 500)).toThrow(
    '8,000,000 output attribute cell limit'
  );
  expect(() => checkResultCells('Explode', 8_000, 499)).not.toThrow();
});

it('binds precise numeric thresholds and encodes text and missing values', () => {
  const input = {layer, rows: [3, 0, 1, 2, 4]};
  const numeric = packFilter({
    ...input,
    values: {field: 'measure', operator: 'above', value: '0.1'}
  });
  expect(Array.from(numeric.column)).toEqual([
    0.10000000000000002,
    0.1,
    0.09999999999999999,
    NaN,
    NaN
  ]);
  expect(numeric.range).toEqual({minimum: 0.1, excludeMinimum: true});
  expect(numeric.identifiers).toEqual(Uint32Array.of(3, 0, 1, 2, 4));
  expect(() =>
    packFilter({...input, rows: [0.5], values: {field: 'measure', operator: 'above', value: '0.1'}})
  ).toThrow('unsigned 32-bit integers');
  expect(() =>
    packFilter({...input, values: {field: 'measure', operator: 'above', value: ' '}})
  ).toThrow('finite numeric threshold');

  const text = packFilter({
    ...input,
    values: {field: 'measure', operator: 'equals', value: '{"toString":"literal"}'}
  });
  expect(Array.from(text.column)).toEqual([1, 2, 3, NaN, 0]);
  const presence = packFilter({...input, values: {field: 'key', operator: 'missing'}});
  expect(Array.from(presence.column)).toEqual([1, 1, 1, 0, 1]);

  const identifiers = createLayer(
    {
      name: 'Identifier-like values',
      features: [feature({measure: '9007199254740993'}), feature({measure: 9007199254740992})]
    },
    'identifier-values'
  );
  expect(
    Array.from(
      packFilter({
        layer: identifiers,
        rows: [0, 1],
        values: {field: 'measure', operator: 'above', value: '0'}
      }).column
    )
  ).toEqual([NaN, 9007199254740992]);
});

it('passes certified source rows through packing in the same order without repacking their IDs', () => {
  const rows = [3, 0, 3];
  rememberMapRangeRows(rows);
  const packed = packFilter(
    {layer, rows, values: {field: 'measure', operator: 'above', value: '0.1'}},
    {reuseRowIds: true}
  );
  expect(packed.identifiers).toBe(rows);
  expect(Array.from(packed.column)).toEqual([0.10000000000000002, 0.1, 0.10000000000000002]);
});

it('checks Filter admission against its row capacity and cancels during range setup', async () => {
  const values = {field: 'measure', operator: 'above', value: '0.1'};
  const device = {
    type: 'webgpu',
    isLost: false,
    limits: {maxStorageBufferBindingSize: 4096, maxBufferSize: 4096}
  } as Device;
  const controller = new AbortController();
  const input = {
    layer,
    layers: [layer],
    kind: layer.kind,
    rows: [0],
    values,
    device,
    signal: controller.signal
  };
  expect(filter.supports?.({...input, rows: new Array<number>(250_000)})).toBe(true);
  expect(filter.supports?.({...input, rows: new Array<number>(250_001)})).toBe(false);
  const result = filter.run(input);
  controller.abort(new Error('Cancelled while loading range operators.'));
  await expect(Promise.resolve(result)).rejects.toThrow('Cancelled while loading range operators.');
});

it('normalizes large and tiny GPU ratio operands without evaluating the ratio during packing', () => {
  const left = Float32Array.of(3e38, 3e-40, 3e38);
  const right = Float32Array.of(1e38, 1e-40, -3e38);
  normalizeRatioOperands(left, right, 'normalizedDifference');
  for (const index of [0, 1]) {
    expect(Math.max(left[index], right[index])).toBeGreaterThanOrEqual(0.5);
    expect(Math.max(left[index], right[index])).toBeLessThan(1);
    const sum = Math.fround(left[index] + right[index]);
    expect(Math.fround(Math.fround(left[index] - right[index]) * Math.fround(1 / sum))).toBeCloseTo(
      0.5,
      4
    );
  }
  expect(Math.fround(left[2] + right[2])).toBe(0);
  const numerator = Float32Array.of(3e38);
  const denominator = Float32Array.of(1e38);
  normalizeRatioOperands(numerator, denominator, 'divide');
  expect(denominator[0]).toBeGreaterThanOrEqual(0.5);
  expect(denominator[0]).toBeLessThan(1);
  expect(Math.fround(numerator[0] * Math.fround(1 / denominator[0]))).toBeCloseTo(3, 5);
});

it('filters rounded filled cells after reordering and worker projection', async () => {
  // Cells 1 and 3 were filled in float32. Cell 2 stores the same value as a double.
  const below = Math.fround(0.7);
  const original = createLayer(
    {
      name: 'Filled',
      features: [3, 2, 0, 1].map(pixel => ({
        ...feature({Filled: pixel === 0 ? 0.7 : below}, 'cell-' + pixel),
        geometry: gridPolygon([0, 0, 2, 2], 2, 2, pixel)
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
  const [reopened] = loadLayers(saveLayers([original]));
  const values = {field: 'Filled', operator: 'atLeast', value: '0.7'};
  const rows = [3, 1, 2, 0];
  const packed = packFilter({layer: reopened, rows, values});
  expect(packed.range).toEqual({minimum: 0.7, excludeMinimum: false});
  expect(Array.from(packed.column)).toEqual([below, below, 0.7, below]);
  const tool = processingTools.find(candidate => candidate.id === 'filter')!;
  const run = {
    layer: reopened,
    layers: [reopened],
    kind: reopened.kind,
    rows,
    values,
    signal: new AbortController().signal,
    engine: 'CPU' as const
  };
  const cpu = await runTool(tool, run);
  expect(cpu.features.map(row => row.id)).toEqual(['cell-1', 'cell-2', 'cell-0', 'cell-3']);
  const projected = restoreWorkerInput(projectWorkerInput(tool, {...run, rows: [3, 1, 0]}));
  const projectedResult = await tool.engines!.CPU!.run({...run, ...projected});
  expect(projectedResult.features.map(row => row.id)).toEqual(['cell-1', 'cell-2', 'cell-3']);
  expect(
    filterRows(reopened, {
      attributes: {
        match: 'all',
        rules: [{field: 'Filled', operator: 'between', value: [0.7, 0.7]}]
      }
    })
  ).toEqual([0, 1, 2, 3]);
  expect(filterRows(reopened, {range: [0.7, 0.7]})).toEqual([0, 1, 2, 3]);
  const recipe = await runMapRecipe(
    reopened,
    {
      name: 'Keep filled signals',
      steps: [{type: 'filter', field: 'Filled', operator: 'atLeast', value: 0.7}]
    },
    rows,
    {engine: 'CPU'}
  );
  expect(recipe.dataset.features.map(row => row.id)).toEqual([
    'cell-1',
    'cell-2',
    'cell-0',
    'cell-3'
  ]);

  const repeated = await runTool(tool, {...run, rows: [3, 1, 2, 0, 3]});
  const last = repeated.features.at(-1)!;
  if (last.geometry.type !== 'Polygon') throw new Error('Expected a cell polygon.');
  const reversed = {
    ...last,
    geometry: {
      ...last.geometry,
      coordinates: [[...last.geometry.coordinates[0]].reverse()]
    }
  };
  const [repeatedReopened] = loadLayers(
    saveLayers([
      createLayer(
        {
          ...repeated,
          features: [repeated.features[0], repeated.features[2], repeated.features[3], reversed]
        },
        'repeated-selection'
      )
    ])
  );
  const repeatedInput = {
    ...run,
    layer: repeatedReopened,
    layers: [repeatedReopened],
    rows: [0, 1, 2, 3]
  };
  expect(() => getGrid(repeatedInput)).toThrow('Choose a regular longitude/latitude grid');
  expect((await runTool(tool, repeatedInput)).features.map(row => row.id)).toEqual([
    'cell-1',
    'cell-0',
    'cell-3',
    'cell-1'
  ]);
  expect(filterRows(repeatedReopened, {range: [0.7, 0.7]})).toEqual([0, 1, 2, 3]);
});

it.each([
  ['contains', '001'],
  ['startsWith', ' 00']
])('dispatches %s to CPU automatically and declines an explicit WebGPU request', async (operator, value) => {
  const tool = processingTools.find(candidate => candidate.id === 'filter')!;
  const input = {
    layer,
    layers: [layer],
    kind: layer.kind,
    rows: [0, 1, 2, 3, 4],
    values: {field: 'key', operator, value},
    signal: new AbortController().signal
  };
  const automatic = await runTool(tool, input);
  expect(automatic.features).toEqual([layer.features[0]]);
  expect(automatic.summary).toContainEqual({label: 'Engine', value: 'CPU'});
  expect(automatic.summary).toContainEqual({
    label: 'Engine selection',
    value: expect.stringContaining('Ran on CPU')
  });
  await expect(runTool(tool, {...input, engine: 'WebGPU'})).rejects.toThrow(
    /Contains and Starts with.*Choose the CPU engine/
  );
});

it('keeps field precision through extraction and save and gives explicit CPU Filter the same limits', async () => {
  const packed = Math.fround(0.1);
  const raster = createLayer(
    {
      name: 'Stored bands',
      features: [feature({rasterValue: packed, calculated: packed, original: 0.10000000000000002})],
      summary: [
        {
          label: 'grid',
          value: JSON.stringify({
            width: 1,
            height: 1,
            spacing: [1, 1],
            firstCenter: [0, 0],
            float32Bands: ['rasterValue']
          })
        }
      ]
    },
    'raster'
  );
  const calculated = createLayer(
    {
      ...raster,
      summary: getFloat32Summary(raster, ['calculated'])
    },
    'calculated'
  );
  const extracted = createLayer(publishExtract(calculated, [0], ['GPUGather']), 'extracted');
  const [loaded] = loadLayers(saveLayers([extracted]));
  expect(publishExtract(raster, [0], ['GPUGather']).summary).toContainEqual(raster.summary![0]);
  for (const layer of [loaded, calculated, raster]) {
    expect(
      packFilter({
        layer,
        rows: [0],
        values: {field: 'rasterValue', operator: 'atMost', value: '0.1'}
      }).range
    ).toEqual({maximum: 0.1, excludeMaximum: false});
    expect(
      packFilter({
        layer,
        rows: [0],
        values: {field: 'original', operator: 'atMost', value: '0.1'}
      }).range
    ).toEqual({maximum: 0.1, excludeMaximum: false});
  }
  expect(
    packFilter({
      layer: loaded,
      rows: [0],
      values: {field: 'calculated', operator: 'below', value: '0.1'}
    }).range
  ).toEqual({maximum: 0.1, excludeMaximum: true});
  expect(
    packFilter({
      layer: loaded,
      rows: [0],
      values: {field: 'calculated', operator: 'atMost', value: '1e40'}
    }).range
  ).toEqual({maximum: 1e40, excludeMaximum: false});
  const tool = processingTools.find(candidate => candidate.id === 'filter')!;
  const result = await runTool(tool, {
    layer: loaded,
    layers: [loaded],
    rows: [0],
    kind: loaded.kind,
    engine: 'CPU',
    values: {field: 'calculated', operator: 'atMost', value: '0.1'},
    signal: new AbortController().signal
  });
  expect(result.features).toEqual(loaded.features);
  expect(result.summary).toContainEqual({
    label: 'float32Fields',
    value: '["rasterValue","calculated"]'
  });
});

it('packs exact shared keys and assembles stable matches, missing rows and prefixed fields', () => {
  const values = {field: 'key', foreign: 'key', ignoreCase: true, mode: 'left', duplicates: 'all'};
  const input = {layer, rows: [4, 0, 2, 3, 1], values};
  expect(packJoinKeys(input, target)).toEqual({
    left: Uint32Array.of(0, 2, 0xffffffff, 1, 0),
    right: Uint32Array.of(0, 1, 0, 0xffffffff)
  });
  const result = assembleJoin(input, target, {
    first: Uint32Array.of(0, 0xffffffff, 0xffffffff, 2, 0),
    counts: Uint32Array.of(2, 0, 0, 1, 2),
    sortedRows: Uint32Array.of(0, 2, 1, 3)
  });
  expect(result.features.map(row => row.properties['joined.joined.label'])).toEqual([
    'one',
    'two',
    null,
    null,
    'number',
    'one',
    'two'
  ]);
  expect(result.features[2].properties['joined.label']).toBe('existing');
  expect(result.source).toContain('3 of 5 source rows matched');
  expect(() =>
    assembleJoin({...input, rows: [4]}, target, {
      first: Uint32Array.of(0),
      counts: Uint32Array.of(100_001)
    })
  ).toThrow('100,000 features or five million cells');
});

it('uses CPU and GPU join metadata to preserve the source lattice and prefixed lookup precision', async () => {
  const value = Math.fround(0.1);
  const grid = {
    label: 'grid',
    value: JSON.stringify({
      width: 2,
      height: 1,
      spacing: [1, 1],
      firstCenter: [0.5, 0.5],
      float32Cells: {reading: [0]}
    })
  };
  const raster = createLayer(
    {
      name: 'Source',
      features: ['first', 'second'].map((key, index) => ({
        ...feature({key, reading: value, 'joined.score': 10}, key),
        geometry: gridPolygon([0, 0, 2, 1], 2, 1, index)
      })),
      summary: [grid]
    },
    'source-raster'
  );
  const lookup = createLayer(
    {
      name: 'Lookup',
      features: [feature({key: 'first', score: value}), feature({key: 'second', score: value})],
      summary: [{label: 'float32Fields', value: '["score"]'}]
    },
    'precision-lookup'
  );
  const input = {
    layer: raster,
    layers: [raster, lookup],
    rows: [0, 1],
    kind: raster.kind,
    values: {
      target: lookup.id,
      field: 'key',
      foreign: 'key',
      mode: 'left',
      duplicates: 'first',
      ignoreCase: false
    },
    signal: new AbortController().signal,
    engine: 'CPU' as const
  };
  const tool = processingTools.find(candidate => candidate.id === 'join-attributes')!;
  const cpu = await runTool(tool, input);
  const gpu = assembleJoin(input, lookup, {first: Uint32Array.of(0, 1)});
  expect(cpu.features).toEqual(gpu.features);
  expect(cpu.summary?.filter(item => item.label !== 'Engine')).toEqual(gpu.summary);
  expect(gpu.summary).toEqual([grid, {label: 'float32Fields', value: '["joined.joined.score"]'}]);
  const [reopened] = loadLayers(saveLayers([createLayer(gpu, 'joined-raster')]));
  const threshold = (field: string) =>
    filterRows(reopened, {
      attributes: {
        match: 'all',
        rules: [{field, operator: 'atMost', value: 0.1}]
      }
    });
  expect(threshold('reading')).toEqual([0, 1]);
  expect(threshold('joined.joined.score')).toEqual([0, 1]);
  expect(threshold('joined.score')).toEqual([]);
});

it('rejects enriched join output over the publication limit before expanding it', () => {
  const source = createLayer(
    {
      name: 'Dense observations',
      features: [
        feature(Object.fromEntries(Array.from({length: 39}, (_, index) => ['field' + index, 1])))
      ]
    },
    'dense'
  );
  const lookup = createLayer({name: 'Lookup', features: [feature({key: 'match'})]}, 'lookup');
  const rows = new Array<number>(100_000).fill(0);
  const input = {layer: source, rows, values: {mode: 'left', duplicates: 'first'}};
  expect(() => assembleJoin(input, lookup, {first: new Uint32Array(rows.length)})).toThrow(
    '8,000,000 output attribute cell limit'
  );
  const unmatched = assembleJoin({...input, values: {mode: 'unmatched'}}, lookup, {
    first: new Uint32Array(rows.length).fill(0xffffffff)
  });
  expect(unmatched.features).toHaveLength(rows.length);
  expect(unmatched.features[0]).toBe(source.features[0]);
});

it('checks shared remaining row, cell, and memory limits before expanding join spans', () => {
  // The two retained rows each have two left fields and two prefixed lookup fields.
  const input = {layer, rows: [1], values: {mode: 'inner', duplicates: 'all'}};
  const matches = {
    first: Uint32Array.of(0),
    counts: Uint32Array.of(2),
    sortedRows: Uint32Array.of(0, 2)
  };
  expect(() => assembleJoin({...input, outputLimits: {rows: 1}}, target, matches)).toThrow(
    '1-row output budget'
  );
  expect(() => assembleJoin({...input, outputLimits: {cells: 17}}, target, matches)).toThrow(
    '17-cell output budget'
  );
  expect(() =>
    assembleJoin({...input, outputLimits: {estimatedBytes: 415}}, target, matches)
  ).toThrow('estimated output memory budget');
  expect(
    assembleJoin(
      {...input, outputLimits: {rows: 2, cells: 18, estimatedBytes: 416}},
      target,
      matches
    ).features
  ).toHaveLength(2);
});

it('checks remaining workflow rows before GPU allocation for Explode and Merge', async () => {
  const multipart = createLayer(
    {
      name: 'Parts',
      features: [
        {
          ...feature({key: 'selected'}),
          geometry: {
            type: 'MultiPoint',
            coordinates: [
              [0, 0],
              [1, 1]
            ]
          }
        }
      ]
    },
    'multipart'
  );
  const device = {
    type: 'webgpu',
    isLost: false,
    limits: {maxStorageBufferBindingSize: 4096, maxBufferSize: 4096}
  } as Device;
  const input = {
    layer: multipart,
    layers: [multipart, target],
    rows: [0],
    kind: multipart.kind,
    values: {target: target.id},
    signal: new AbortController().signal,
    device
  };
  await expect(Promise.resolve(explode.run({...input, outputLimits: {rows: 1}}))).rejects.toThrow(
    '1-row output budget'
  );
  await expect(
    Promise.resolve(mergeLayers.run({...input, outputLimits: {rows: 4}}))
  ).rejects.toThrow('4-row output budget');
});

it('binds a same-named merge target by ID in an automatic recipe', async () => {
  const sameName = {...target, name: layer.name};
  const input = {layer, layers: [layer, sameName], rows: [0], kind: layer.kind};
  const model = preparePipeline(input, [{toolId: 'merge-layers', values: {target: sameName.id}}]);
  expect(Object.hasOwn(model.steps[0], 'engine')).toBe(false);
  const results = await executePipeline(input, model, new AbortController().signal, () => {});
  const merged = results.get('step-1')!.layer;
  expect(merged.features.map(row => row.properties['key'])).toEqual([
    ' 001 ',
    ...target.features.map(row => row.properties['key'])
  ]);
  expect(merged.summary).toContainEqual({label: 'Engine', value: 'CPU'});
});

it('publishes extracted row IDs without changing their shape and rejects missing devices or cancellation', async () => {
  expect(publishExtract(layer, Uint32Array.of(4, 0), ['GPUGather'])).toMatchObject({
    name: 'Extract · Observations',
    features: [layer.features[4], layer.features[0]],
    style: layer.style
  });
  const controller = new AbortController();
  const input = {
    layer,
    rows: [0],
    values: {},
    kind: layer.kind,
    layers: [layer],
    signal: controller.signal
  };
  await expect(Promise.resolve(extract.run(input))).rejects.toThrow('shared WebGPU device');
  controller.abort(new Error('cancelled before submission'));
  await expect(Promise.resolve(extract.run(input))).rejects.toThrow('cancelled before submission');
});
