// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {NullDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/api';
import {GPUGroupStatistics} from '@luma-contributors/analysis/dataframe-analysis';
import {expect, it, vi} from 'vitest';
import type {MapFeature} from '../src/map/features';
import {projectWorkerInput, restoreWorkerInput} from '../src/workspace/processing/cpu/worker-input';
import {
  assemblePatches,
  packPatchClasses,
  packPatchLabels
} from '../src/workspace/processing/gpu/gr-2-patch-output';
import {
  checkRasterCount,
  checkRasterStorage,
  packThreshold
} from '../src/workspace/processing/gpu/gr-2-raster-pass';
import {assembleZones, checkZoneOutput} from '../src/workspace/processing/gpu/gr-2-zone-output';
import {
  checkZoneJoinStatus,
  countZoneVertices,
  packZoneCells
} from '../src/workspace/processing/gpu/gr-2-zonal-pass';
import rasterChange from '../src/workspace/processing/gpu/raster-change';
import * as rasterGraph from '../src/workspace/processing/gpu/raster-graph';
import rasterPatches from '../src/workspace/processing/gpu/raster-patches';
import rasterZones from '../src/workspace/processing/gpu/raster-zones';
import {getToolDefaults} from '../src/workspace/processing/parameters';
import {getGrid, gridPolygon, latticeCellCenter} from '../src/workspace/processing/raster-grid';
import {changeTool, zonesTool} from '../src/workspace/processing/raster-zones';
import {processingTools, runTool} from '../src/workspace/processing/registry';
import type {ToolRun} from '../src/workspace/processing/types';
import {createLayer} from '../src/workspace/session';

function createInput(longitudes = [0, 0.1, 0.2]): ToolRun {
  const layer = createLayer(
    {
      name: 'Raster',
      features: [1, 0].flatMap(latitude =>
        longitudes.map(
          (longitude): MapFeature => ({
            type: 'Feature',
            geometry: {type: 'Point', coordinates: [longitude, latitude]},
            properties: {sample: 1}
          })
        )
      )
    },
    'raster'
  );
  return {
    layer,
    layers: [layer],
    rows: layer.features.map((_, row) => row),
    kind: layer.kind,
    values: {field: 'sample', threshold: 0.1},
    signal: new AbortController().signal
  };
}

it('packs exact categorical identity and assembles the GPU table with one-based IDs and null gaps', () => {
  const band = new Float64Array([1.5, 1.5 + 1e-12, NaN, 0, -0, 1.5]);
  const missing = 0xffffffff;
  const {cells, classCount} = packPatchClasses(band);
  expect(Array.from(cells)).toEqual([0, 1, missing, 2, 2, 0]);
  expect(classCount).toBe(3);
  const labels = packPatchLabels(new Uint32Array([0, 1, missing, 2, 2, 3]));
  expect(Array.from(labels)).toEqual([1, 2, 0, 3, 3, 4]);
  const input = createInput();
  const result = assemblePatches(
    input,
    getGrid(input),
    labels,
    new Uint32Array([0, 1, 2, 0]),
    new Uint32Array([1, 1, 2, 1]),
    new Float32Array([1e6, 1e6, 2e6, 1e6]),
    new Float32Array([1000, 1000, 2000, 1000]),
    new Uint32Array([2, 1, 1]),
    ['GPURasterPatchMetrics']
  );
  expect(result.features.map(({properties}) => properties['Patch cells'])).toEqual([
    1,
    1,
    null,
    2,
    2,
    1
  ]);
  expect(result.features.map(({properties}) => properties['Patch km²'])).toEqual([
    1,
    1,
    null,
    2,
    2,
    1
  ]);
  expect(result.features.map(({properties}) => properties['Patches in class'])).toEqual([
    2,
    1,
    null,
    1,
    1,
    2
  ]);
  expect(result.source).toContain('WebGPU (GPURasterPatchMetrics)');
});

it('packs original raster centers and cell areas in the selected order', () => {
  const longitude = 0.1000003;
  const input = createInput([0, longitude, 0.2]);
  const grid = getGrid(input);
  const {areas, positions} = packZoneCells(grid, [4, 0]);
  expect(Array.from(positions)).toEqual([
    Math.fround(longitude - grid.origin[0]),
    Math.fround(-grid.origin[1]),
    Math.fround(-grid.origin[0]),
    Math.fround(1 - grid.origin[1])
  ]);
  expect(positions[0]).not.toBe(Math.fround(latticeCellCenter(grid, 4)[0] - grid.origin[0]));
  expect(areas[0]).toBeGreaterThan(areas[1]);
  expect(packThreshold(0.1)).toBe(Math.fround(0.1));
  expect(() => packThreshold(1e99)).toThrow(/finite float32 threshold/);
});

it('retains zonal band precision and grid size across filtered CPU worker input', async () => {
  const input = createInput();
  const zones = createLayer(
    {
      name: 'grid zones',
      summary: [
        {
          label: 'grid',
          value: JSON.stringify({
            width: 3,
            height: 1,
            spacing: [1, 1],
            firstCenter: [0.5, 0.5],
            float32Bands: ['Inherited', 'Coverage (%)'],
            float32Cells: {Mixed: [0, 2], 'Zone sum': [0]}
          })
        }
      ],
      features: Array.from(
        {length: 3},
        (_, row): MapFeature => ({
          type: 'Feature',
          geometry: gridPolygon([0, 0, 3, 1], 3, 1, row),
          properties: {
            Inherited: Math.fround(0.3),
            Mixed: row === 1 ? 0.3 : Math.fround(0.3),
            'Coverage (%)': Math.fround(0.2)
          }
        })
      )
    },
    'grid-zones'
  );
  const catchment = createLayer(
    {
      name: 'catchment',
      features: [{type: 'Feature', geometry: gridPolygon([0, 0, 3, 1], 1, 1, 0), properties: {}}]
    },
    'catchment'
  );
  const values = new Float32Array(3).fill(0.7);
  for (const change of [false, true]) {
    const field = change ? 'Mean change' : 'Zone mean';
    const result = assembleZones(
      {...input, values: {...input.values, before: input.layer.id}},
      zones,
      0,
      ['GPUGroupStatistics'],
      {
        assigned: new Uint32Array([1, 1, 1]),
        observed: new Uint32Array([1, 1, 1]),
        sum: values,
        mean: values,
        minimum: values,
        maximum: values,
        above: new Float32Array(3),
        area: new Float32Array(3)
      },
      change
    );
    const layer = createLayer(result, 'published');
    const next: ToolRun = {
      ...input,
      layer,
      layers: [layer, catchment],
      rows: [0, 2],
      kind: layer.kind,
      values: {field, zones: catchment.id, threshold: 0.7}
    };
    const projected = projectWorkerInput(zonesTool, next);
    expect(projected.projected).toBe(true);
    expect(JSON.parse(String(projected.layer.summary?.[0].value)).float32Cells).toEqual({
      Mixed: [0, 2]
    });
    const restored = restoreWorkerInput(projected);
    const layout = getGrid(restored);
    expect(layout.width).toBe(3);
    expect(layout.float32Bands).toEqual([
      change ? 'Changed km²' : 'Above threshold km²',
      'Inherited',
      ...(change ? ['Mean change'] : []),
      'Zone maximum',
      ...(change ? [] : ['Zone mean']),
      'Zone minimum',
      'Zone sum'
    ]);
    const exposure = await zonesTool.run({...restored, signal: input.signal});
    expect(exposure.features[0].properties['Above threshold']).toBe(2);
  }
});

it('preserves unknown, zero and empty-zone population as distinct result values', () => {
  const input = createInput();
  const zones = createLayer(
    {
      name: 'zones',
      features: Array.from(
        {length: 3},
        (_, row): MapFeature => ({
          type: 'Feature',
          geometry: gridPolygon([0, 0, 3, 1], 3, 1, row),
          properties: {}
        })
      )
    },
    'zones'
  );
  const result = assembleZones(
    input,
    zones,
    0,
    ['GPURasterZonalStatistics'],
    {
      assigned: new Uint32Array([2, 1, 0]),
      observed: new Uint32Array([1, 0, 0]),
      sum: new Float32Array([1, 0, 0]),
      mean: new Float32Array([1, NaN, NaN]),
      minimum: new Float32Array([1, NaN, NaN]),
      maximum: new Float32Array([1, NaN, NaN]),
      area: new Float32Array([1, 0, 0]),
      above: new Float32Array([1, 0, 0])
    },
    false,
    {
      known: new Uint32Array([1, 1, 0]),
      jointlyKnown: new Uint32Array([1, 0, 0]),
      total: new Float32Array([0, 10, 0]),
      observed: new Float32Array([0, 0, 0]),
      exposed: new Float32Array([0, 0, 0])
    }
  );
  const values = result.features.map(({properties}) => properties);
  expect(values.map(value => value['Total population'])).toEqual([null, 10, null]);
  expect(values.map(value => value['Observed population'])).toEqual([0, 0, null]);
  expect(values.map(value => value['Exposed population'])).toEqual([0, null, null]);
  expect(values.map(value => value['Exposed share (%)'])).toEqual([null, null, null]);
  expect(values.map(value => value['Coverage (%)'])).toEqual([50, 0, null]);
});

it('filters float32 measurements from irregular zones at the original inclusive threshold', async () => {
  const input = createInput();
  const zones = createLayer(
    {
      name: 'Irregular districts',
      features: [0, 2].map(
        (longitude): MapFeature => ({
          type: 'Feature',
          geometry: {
            type: 'Polygon',
            coordinates: [
              [
                [longitude, 0],
                [longitude + 1, 0],
                [longitude + 0.5, 1],
                [longitude, 0]
              ]
            ]
          },
          properties: {Inherited: Math.fround(0.7), 'Coverage (%)': Math.fround(0.7)}
        })
      ),
      summary: [{label: 'float32Fields', value: JSON.stringify(['Inherited', 'Coverage (%)'])}]
    },
    'irregular'
  );
  const values = Float32Array.of(0.7, 0.6);
  const counts = Uint32Array.of(1, 1);
  const filter = processingTools.find(tool => tool.id === 'filter')!;
  for (const change of [false, true]) {
    const field = change ? 'Mean change' : 'Zone mean';
    const result = assembleZones(
      {...input, values: {...input.values, before: input.layer.id, earlier: 'sample'}},
      zones,
      Math.fround(0.7),
      ['GPUGroupStatistics'],
      {
        assigned: counts,
        observed: counts,
        mean: values,
        sum: values,
        minimum: values,
        maximum: values,
        above: Float32Array.of(1, 0),
        area: Float32Array.of(1, 0)
      },
      change
    );
    expect(result.summary?.some(({label}) => label === 'grid')).toBe(false);
    const fields = JSON.parse(
      String(result.summary?.find(({label}) => label === 'float32Fields')?.value)
    );
    expect(fields).toContain(field);
    expect(fields).toContain('Inherited');
    expect(fields).not.toContain('Coverage (%)');
    const layer = createLayer(result, 'published');
    const selected = await runTool(filter, {
      ...input,
      layer,
      layers: [layer],
      kind: layer.kind,
      rows: [0, 1],
      values: {field, operator: 'atLeast', value: '0.7'},
      engine: 'CPU'
    });
    expect(selected.features.map(feature => feature.properties[field])).toEqual([Math.fround(0.7)]);
  }
});

it('checks row, vertex and byte limits before allocating on the borrowed device', async () => {
  const createBuffer = vi.fn(() => {
    throw new Error('allocated before preflight');
  });
  const device = {
    type: 'webgpu',
    isLost: false,
    createBuffer,
    limits: {maxBufferSize: 1024, maxStorageBufferBindingSize: 512}
  } as unknown as Device;
  const input = createInput();
  await expect(rasterPatches.run({...input, device, rows: Array(65_537).fill(0)})).rejects.toThrow(
    /65,536 limit/
  );
  expect(() => checkRasterCount(65_537, 'Raster cell count')).toThrow(/Raster cell count.*65,536/);
  expect(() => checkRasterStorage(device, 513, 513)).toThrow(/512-byte device buffer limit/);
  expect(() => checkRasterStorage(device, 512, 129 * 1024 ** 2)).toThrow(/128 MiB byte budget/);
  const zone = {
    type: 'Feature',
    geometry: {type: 'Polygon', coordinates: [Array.from({length: 250_001}, () => [0, 0])]},
    properties: {}
  } satisfies MapFeature;
  const oversized = {...input.layer, features: [zone]};
  expect(() => countZoneVertices(oversized)).toThrow(/Zone vertex count.*250,000/);
  expect(createBuffer).not.toHaveBeenCalled();
});

it('limits worst-case zone traversal before allocation and rejects a reported join loss', async () => {
  const input = createInput();
  const createBuffer = vi.fn(() => {
    throw new Error('allocated before pair preflight');
  });
  const device = {type: 'webgpu', isLost: false, createBuffer} as unknown as Device;
  const zone: MapFeature = {
    type: 'Feature',
    geometry: gridPolygon([-1, -1, 2, 2], 1, 1, 0),
    properties: {}
  };
  const zones = createLayer({name: 'overlapping zones', features: Array(101).fill(zone)}, 'zones');
  const run = {
    ...input,
    device,
    layers: [...input.layers, zones],
    rows: Array(5041).fill(0),
    values: {...input.values, zones: zones.id, before: input.layer.id, earlier: 'sample'}
  };
  for (const tool of [rasterZones, rasterChange]) {
    expect(tool.supports(run)).toBe(false);
    expect(() => tool.supports({...run, engine: 'WebGPU'})).toThrow(
      /500,000 possible cell–zone pairs.*choose CPU/
    );
    await expect(tool.run(run)).rejects.toThrow(/500,000 possible cell–zone pairs/);
  }
  expect(createBuffer).not.toHaveBeenCalled();
  expect(() => checkZoneJoinStatus(Uint32Array.of(0), Uint32Array.of(0), 500_000)).not.toThrow();
  expect(() => checkZoneJoinStatus(Uint32Array.of(1), Uint32Array.of(0), 500_000)).toThrow(
    /GPUPointInPolygonJoin.*500,000.*status 1/
  );
});

it('checks the full zonal output against the remaining workflow budget before GPU allocation', async () => {
  const input = createInput();
  const zone: MapFeature = {
    type: 'Feature',
    geometry: gridPolygon([-1, -1, 2, 2], 1, 1, 0),
    properties: {'Zone sum': 10, Owner: 'District'}
  };
  const zones = createLayer(
    {
      name: 'Districts',
      features: Array(7).fill(zone),
      table: [{Note: 'This input report does not appear in the output'}]
    },
    'districts'
  );
  const createBuffer = vi.fn(() => {
    throw new Error('allocated before workflow output preflight');
  });
  const device = {
    type: 'webgpu',
    isLost: false,
    createBuffer,
    limits: {maxBufferSize: 1024, maxStorageBufferBindingSize: 1024}
  } as unknown as Device;
  const run = {
    ...input,
    device,
    layers: [...input.layers, zones],
    values: {...input.values, zones: zones.id}
  };
  const exposure = {...run, values: {...run.values, population: 'sample'}};
  const regional = {
    ...run,
    values: {...run.values, before: input.layer.id, earlier: 'sample'}
  };
  for (const [tool, settings, change, population, cells] of [
    [rasterZones, exposure, false, true, 217],
    [rasterChange, regional, true, false, 147]
  ] as const) {
    const estimatedBytes = 7 * 64 + cells * 16;
    await expect(tool.run({...settings, outputLimits: {rows: 6}})).rejects.toThrow(
      /6-row output budget/
    );
    await expect(tool.run({...settings, outputLimits: {cells: cells - 1}})).rejects.toThrow(
      /cell output budget/
    );
    await expect(
      tool.run({...settings, outputLimits: {estimatedBytes: estimatedBytes - 1}})
    ).rejects.toThrow(/estimated output memory budget/);
    expect(() =>
      checkZoneOutput(
        {...settings, outputLimits: {rows: 7, cells, estimatedBytes}},
        zones,
        change,
        population
      )
    ).not.toThrow();
  }
  expect(createBuffer).not.toHaveBeenCalled();
});

it('names the CPU engine when automatic zonal execution exceeds the WebGPU work limit', async () => {
  const input = createInput(Array.from({length: 2500}, (_, column) => column / 100));
  const zone: MapFeature = {
    type: 'Feature',
    geometry: gridPolygon([-1, -1, 26, 2], 1, 1, 0),
    properties: {}
  };
  const zones = createLayer({name: 'covering zones', features: Array(101).fill(zone)}, 'zones');
  const tool = processingTools.find(candidate => candidate.id === zonesTool.id)!;
  const createBuffer = vi.fn(() => {
    throw new Error('automatic CPU fallback allocated a GPU buffer');
  });
  const device = {type: 'webgpu', isLost: false, createBuffer} as unknown as Device;
  const run = {...input, device, layers: [...input.layers, zones]};
  const values = getToolDefaults(tool, run, {field: 'sample', zones: zones.id});
  const result = await runTool(tool, {...run, values});
  expect(result.summary).toContainEqual({label: 'Engine', value: 'CPU'});
  expect(result.features[0].properties['Assigned cells']).toBe(5000);
  expect(createBuffer).not.toHaveBeenCalled();
});

it('falls back before device allocation for both zonal geometry limits and explicitly reports each limit', async () => {
  const input = createInput();
  const earlier = createLayer({name: 'Earlier raster', features: input.layer.features}, 'earlier');
  const covering: MapFeature = {
    type: 'Feature',
    geometry: gridPolygon([-1, -1, 2, 2], 1, 1, 0),
    properties: {}
  };
  const detailed: MapFeature = {
    type: 'Feature',
    geometry: {
      type: 'Polygon',
      coordinates: [
        [
          ...Array.from({length: 250_001}, (_, index) => [5 + index / 250_000, 5]),
          [6, 6],
          [5, 6],
          [5, 5]
        ]
      ]
    },
    properties: {}
  };
  const createBuffer = vi.fn(() => {
    throw new Error('automatic CPU fallback allocated a GPU buffer');
  });
  const device = {type: 'webgpu', isLost: false, createBuffer} as unknown as Device;
  for (const [features, limit] of [
    [Array<MapFeature>(10_001).fill(covering), /Zone row count.*10,000.*choose CPU/],
    [[covering, detailed], /Zone vertex count.*250,000.*choose CPU/]
  ] as const) {
    const zones = createLayer({name: 'Large zone selection', features}, 'zones');
    const run = {...input, device, layers: [...input.layers, earlier, zones]};
    for (const id of [zonesTool.id, changeTool.id]) {
      const tool = processingTools.find(candidate => candidate.id === id)!;
      const values = getToolDefaults(tool, run, {
        field: 'sample',
        zones: zones.id,
        before: earlier.id,
        earlier: 'sample'
      });
      const result = await runTool(tool, {...run, values});
      expect(result.summary).toContainEqual({label: 'Engine', value: 'CPU'});
      expect(result.features).toHaveLength(features.length);
      expect(result.features[0].properties['Assigned cells']).toBe(input.rows.length);
      await expect(runTool(tool, {...run, values, engine: 'WebGPU'})).rejects.toThrow(limit);
    }
  }
  expect(createBuffer).not.toHaveBeenCalled();
});

it('publishes the float32 cell change readback only when the GPU support counts agree', async () => {
  const input = createInput();
  const run = {
    ...input,
    device: {
      type: 'webgpu',
      isLost: false,
      limits: {maxBufferSize: 1024, maxStorageBufferBindingSize: 1024}
    } as unknown as Device,
    values: {...input.values, before: input.layer.id, earlier: 'sample'}
  };
  function buffer(words: Float32Array | Uint32Array) {
    return {readAsync: async () => new Uint8Array(words.buffer)};
  }
  function support(valid: number) {
    return {count: buffer(Uint32Array.of(valid)), overflow: buffer(Uint32Array.of(0))};
  }
  const difference = new Float32Array(6).fill(0.7);
  let validCount = difference.length;
  const graph = vi
    .spyOn(rasterGraph, 'runRasterGraph')
    .mockImplementation(async (_input, _id, _grid, _build, publish) =>
      publish({
        difference: buffer(difference),
        changed: buffer(new Float32Array(6).fill(1)),
        counts: [support(6), support(validCount)]
      } as never)
    );
  try {
    const result = await rasterChange.run(run);
    expect(result.features.map(({properties}) => properties['Change'])).toEqual(
      Array(6).fill(Math.fround(0.7))
    );
    const published = createLayer(result, 'cell-change');
    expect(getGrid({...run, layer: published}).float32Bands).toEqual(['Change', 'Changed']);

    const source = createInput([-0.1, 0, 0.1]).layer;
    const earlier = createLayer(
      {
        name: 'Earlier mixed band',
        features: source.features,
        summary: [
          {
            label: 'grid',
            value: JSON.stringify({
              width: 3,
              height: 2,
              spacing: [0.1, 1],
              firstCenter: [-0.1, 1],
              float32Cells: {sample: [0, 1, 4, 5]}
            })
          }
        ]
      },
      'earlier'
    );
    const comparison = {
      ...run,
      layers: [...run.layers, earlier],
      rows: [0, 1, 2, 3, 5],
      values: {...run.values, before: earlier.id}
    };
    const tool = processingTools.find(candidate => candidate.id === changeTool.id)!;
    const mixed = await runTool(tool, comparison);
    expect(mixed.summary).toContainEqual({label: 'Engine', value: 'WebGPU'});
    const cpu = await changeTool.run(comparison);
    const precision = (dataset: typeof mixed) =>
      JSON.parse(String(dataset.summary?.find(({label}) => label === 'grid')?.value)).float32Cells;
    expect(precision(mixed)).toEqual({Earlier: [0, 3]});
    expect(precision(mixed)).toEqual(precision(cpu));
    expect(mixed.features.map(({properties}) => properties['Earlier'])).toEqual([
      1,
      1,
      null,
      1,
      null
    ]);

    const declared = createLayer(
      {
        name: 'Earlier declared float32 band',
        features: earlier.features.map(feature =>
          feature.properties['sample'] === 1
            ? {...feature, properties: {...feature.properties, sample: 0.7}}
            : feature
        ),
        summary: [{label: 'float32Fields', value: JSON.stringify(['sample'])}]
      },
      earlier.id
    );
    const float32Change = await runTool(tool, {
      ...comparison,
      layers: [...run.layers, declared]
    });
    expect(float32Change.features[0].properties['Earlier']).toBe(0.7);
    const float32Layer = createLayer(float32Change, 'declared-change');
    const publishedRows = float32Layer.features.map((_, row) => row);
    expect(getGrid({...run, layer: float32Layer, rows: publishedRows}).float32Bands).toContain(
      'Earlier'
    );

    validCount = 5;
    await expect(rasterChange.run(run)).rejects.toThrow(/Raster change exceeds float32 range/);
  } finally {
    graph.mockRestore();
  }
});

it('declares grouped zonal measurements in both GPU engines before compilation', async () => {
  const device = new NullDevice({});
  Object.defineProperty(device, 'type', {value: 'webgpu'});
  Object.assign(device.limits, {
    maxBufferSize: 128 * 1024 * 1024,
    maxStorageBufferBindingSize: 128 * 1024 * 1024,
    maxComputeWorkgroupsPerDimension: 65_535,
    maxComputeInvocationsPerWorkgroup: 256,
    maxComputeWorkgroupSizeX: 256,
    maxComputeWorkgroupStorageSize: 16_384,
    maxStorageBuffersPerShaderStage: 8,
    minStorageBufferOffsetAlignment: 256
  });
  const compile = vi
    .spyOn(GPUCommandGraph.prototype, 'compileAsync')
    .mockRejectedValue(new Error('stop after graph declaration'));
  const group = vi.spyOn(GPUGroupStatistics.prototype, 'getCommandNodes');
  const input = createInput();
  const zones = createLayer(
    {
      name: 'zone',
      features: [{type: 'Feature', geometry: gridPolygon([-1, -1, 1, 2], 1, 1, 0), properties: {}}]
    },
    'zone'
  );
  const run = {
    ...input,
    device,
    layers: [...input.layers, zones],
    values: {
      ...input.values,
      zones: zones.id,
      population: 'sample',
      density: true,
      before: input.layer.id,
      earlier: 'sample'
    }
  };
  try {
    await expect(rasterZones.run(run)).rejects.toThrow('stop after graph declaration');
    await expect(rasterChange.run(run)).rejects.toThrow('stop after graph declaration');
    await expect(rasterChange.run({...run, values: {...run.values, zones: ''}})).rejects.toThrow(
      'stop after graph declaration'
    );
    expect(group).toHaveBeenCalledTimes(2);
    expect(compile).toHaveBeenCalledTimes(3);
  } finally {
    group.mockRestore();
    compile.mockRestore();
    device.destroy();
  }
});

it('requires a borrowed device and observes cancellation before packing for every engine', async () => {
  const input = createInput();
  for (const tool of [rasterPatches, rasterZones, rasterChange]) {
    await expect(tool.run(input)).rejects.toThrow(/requires a live WebGPU device/);
    const signal = AbortSignal.abort(new Error('stopped'));
    await expect(tool.run({...input, signal})).rejects.toThrow('stopped');
  }
});
