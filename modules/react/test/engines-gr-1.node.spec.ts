// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import {type CompiledGPUCommandGraph, GPUCommandGraph} from '@luma.gl/graph/api';
import {
  GPURasterArithmetic,
  GPURasterConditional
} from '@luma-contributors/analysis/raster-analysis';
import {expect, it, vi} from 'vitest';
import {createNullWebGPUDevice} from '../../analysis/test/utils/gpu-contributor-test-utils';
import type {MapFeature} from '../src/map/features';
import {executeTool} from '../src/workspace/processing/execution';
import {assembleFill, prepareFillResult} from '../src/workspace/processing/gpu/gr-1-fill';
import {assembleFocal, prepareFocalCounts} from '../src/workspace/processing/gpu/gr-1-focal';
import {publishGridPrecision} from '../src/workspace/processing/gpu/gr-1-precision';
import {
  checkNeighborhoodCapacity,
  compileNeighborhood,
  runFocal
} from '../src/workspace/processing/gpu/raster-neighborhood';
import {residentRasterLink} from '../src/workspace/processing/gpu/resident-raster-plan';
import {
  runResidentTerrain,
  submitSurface,
  type SurfaceLink
} from '../src/workspace/processing/gpu/surface';
import rasterizeEngine, {
  assembleRasterization,
  packRasterization
} from '../src/workspace/processing/gpu/rasterize-points';
import {
  getBand,
  getGrid,
  getRasterBandPrecision,
  gridPolygon
} from '../src/workspace/processing/raster-grid';
import {focalTool, rasterizeTool} from '../src/workspace/processing/raster-local';
import {zonesTool} from '../src/workspace/processing/raster-zones';
import type {ToolRun, ToolValues} from '../src/workspace/processing/types';
import {emptyWorkflow, runWorkflow} from '../src/workspace/processing/workflow-model';
import {createLayer, type MapDataset} from '../src/workspace/session';

const device = {
  type: 'webgpu',
  limits: {maxBufferSize: 128 * 1024 ** 2, maxStorageBufferBindingSize: 128 * 1024 ** 2}
} as Device;

function makeInput(
  features: MapFeature[],
  values: ToolValues,
  rows = features.map((_, index) => index)
): ToolRun {
  const layer = createLayer({name: 'Fixture', features}, 'fixture');
  return {
    layer,
    layers: [layer],
    rows,
    kind: layer.kind,
    signal: new AbortController().signal,
    values
  };
}

function makePoints() {
  const features: MapFeature[] = [
    {type: 'Feature', geometry: {type: 'Point', coordinates: [10, 1]}, properties: {value: 0.1}},
    {
      type: 'Feature',
      geometry: {
        type: 'MultiPoint',
        coordinates: [
          [10.1, 0.9],
          [10.11, 0.9]
        ]
      },
      properties: {value: 2}
    },
    {
      type: 'Feature',
      geometry: {type: 'Point', coordinates: [10.2, 0.3]},
      properties: {value: null}
    },
    {type: 'Feature', geometry: {type: 'Point', coordinates: [10.4, 0]}, properties: {value: 3}}
  ];
  return makeInput(features, {field: 'value', statistic: 'sum', width: 4, height: 2});
}

function makeGrid() {
  const features: MapFeature[] = [0.1, null, null, 7].map((value, index) => ({
    type: 'Feature',
    geometry: gridPolygon([0, 0, 2, 2], 2, 2, index),
    properties: {value}
  }));
  return makeInput(
    features,
    {field: 'value', passes: 2, minimum: 1, statistic: 'Median', radius: 1},
    [0, 1, 3]
  );
}

function reopenDataset(dataset: MapDataset, values: ToolValues): ToolRun {
  const layer = createLayer(JSON.parse(JSON.stringify(dataset)), 'reopened');
  return {
    layer,
    layers: [layer],
    kind: layer.kind,
    rows: layer.features.map((_, index) => index),
    values,
    signal: new AbortController().signal
  };
}

async function countExposure(dataset: MapDataset, field: string, threshold: number) {
  const input = reopenDataset(dataset, {field, threshold, zones: 'zone'});
  const zones = createLayer(
    {
      name: 'Zone',
      features: [{type: 'Feature', geometry: gridPolygon([-2, -2, 11, 3], 1, 1, 0), properties: {}}]
    },
    'zone'
  );
  const result = await zonesTool.run({...input, layers: [...input.layers, zones]});
  return result.features[0].properties['Above threshold'];
}

function publishFill(input: ToolRun, surface: Float32Array, passes: Float32Array) {
  const layout = getGrid(input);
  const band = getBand(input.layer, layout, input.values['field']);
  const precision = getRasterBandPrecision(layout, input.values['field']);
  const prepared = prepareFillResult(
    layout,
    band,
    precision,
    surface,
    passes,
    Number(input.values['passes'])
  );
  return assembleFill(input, layout, prepared);
}

it('packs multipart rows and exact cell boundaries without quantizing their locations', () => {
  const input = makePoints();
  const packed = packRasterization(input, device);
  expect(packed.keys).toEqual(Uint32Array.of(0, 1, 1, 7));
  expect(packed.samples).toEqual(Float32Array.of(0.1, 2, 2, 3));
  expect(packed.skipped).toBe(1);
  const counted = packRasterization(
    {...input, values: {...input.values, statistic: 'count'}},
    device
  );
  expect(counted.keys).toEqual(Uint32Array.of(0, 1, 1, 6, 7));
  expect(counted.samples).toBeUndefined();
});

it('rejects point and raster allocations outside the group, binding and byte limits', () => {
  const limitedDevice = {
    ...device,
    limits: {...device.limits, maxStorageBufferBindingSize: 64}
  } as Device;
  const input = makePoints();
  expect(() => packRasterization(input, limitedDevice)).toThrow(/grid cell count.*4/);
  const grid = {
    width: 256,
    height: 256,
    affine: [1, 0, 0, 0, -1, 0],
    pixelInterpretation: 'area'
  } as const;
  expect(() =>
    checkNeighborhoodCapacity(
      limitedDevice,
      {grid, steps: [{kind: 'fill', passes: 1, minimum: 1}]},
      true
    )
  ).toThrow(/storage binding limit/);
  expect(() =>
    checkNeighborhoodCapacity(
      device,
      {
        grid,
        steps: [
          {kind: 'fill', passes: 50, minimum: 1},
          {kind: 'fill', passes: 50, minimum: 1}
        ]
      },
      true,
      new Uint32Array(grid.width * grid.height)
    )
  ).toThrow(/estimated raster bytes.*134217728/);
  expect(() =>
    checkNeighborhoodCapacity(
      device,
      {
        grid,
        steps: Array.from({length: 5}, () => ({
          kind: 'focal',
          radius: 5,
          statistic: 'Median'
        }))
      },
      true
    )
  ).toThrow(/rank comparison count.*4294967295/);
});

it('surfaces absent devices and preflight cancellation before packing', async () => {
  const input = makePoints();
  await expect(rasterizeEngine.run(input)).rejects.toThrow(/requires a live WebGPU device/);
  await expect(
    rasterizeEngine.run({
      ...input,
      device,
      signal: AbortSignal.abort(new Error('Cancelled before packing'))
    })
  ).rejects.toThrow('Cancelled before packing');
});

it('rejects dense rasterization before GPU allocation when the workflow output budget is too small', async () => {
  const input = {...makePoints(), device};
  const rows = 8;
  const cells = rows * 7;
  const estimatedBytes = rows * 64 + cells * 16;
  expect(
    packRasterization({...input, outputLimits: {rows, cells, estimatedBytes}}, device).grid.size
  ).toBe(rows);
  for (const [outputLimits, message] of [
    [{rows: rows - 1}, /7-row output budget/],
    [{cells: cells - 1}, /55-cell output budget/],
    [{estimatedBytes: estimatedBytes - 1}, /estimated output memory budget/]
  ] as const) {
    await expect(rasterizeEngine.run({...input, outputLimits})).rejects.toThrow(message);
  }
});

it('records the CPU engine when automatic rasterization cannot use WebGPU', async () => {
  const input = {...makePoints(), device: {...device, isLost: true} as Device};
  const tool = {
    ...rasterizeTool,
    engine: 'WebGPU',
    engines: {CPU: {run: rasterizeTool.run}, WebGPU: rasterizeEngine}
  } as const;
  const result = await executeTool(tool, input);
  expect(result.summary).toContainEqual({label: 'Engine', value: 'CPU'});
  await expect(executeTool(tool, {...input, engine: 'WebGPU'})).rejects.toThrow(
    /WebGPU is unavailable/
  );
});

it('requires a complete dense raster and rejects a nonfinite occupied cell', () => {
  const input = makePoints();
  const packed = packRasterization(input, device);
  const counts = Uint32Array.of(1, 2, 0, 0, 0, 0, 0, 1);
  const summary = Float32Array.of(0.1, 4, NaN, NaN, NaN, NaN, NaN, 3);
  const result = assembleRasterization(input, packed, counts, summary);
  expect(result.features[1].properties).toMatchObject({'Cell value': 4, 'Sample count': 2});
  expect(result.features[5].properties).toMatchObject({'Cell value': null, 'Sample count': 0});
  expect(result.source).toContain('WebGPU (GPUGroupStatistics)');
  expect(() => assembleRasterization(input, packed, new Uint32Array(8), summary)).toThrow(
    /every rasterized location/
  );
  summary[1] = Infinity;
  expect(() => assembleRasterization(input, packed, counts, summary)).toThrow(
    /exceeds float32 range/
  );
});

it('publishes the GPU fill generation and excludes a filtered row from remaining gaps', () => {
  const input = makeGrid();
  const result = publishFill(input, Float32Array.of(0.1, NaN, NaN, 7), Float32Array.of(0, 2, 2, 0));
  expect(result.source).toContain('1 remaining');
  expect(result.features.map(feature => feature.properties['Fill pass'])).toEqual([0, null, 0]);
  expect(result.features.map(feature => feature.properties['Filled'])).toEqual([0.1, null, 7]);
});

it('publishes GPU relative positions and rejects nonfinite defined focal output', () => {
  const input = makeGrid();
  const summary = Float32Array.of(3.55, NaN, NaN, 3.55);
  const positions = Float32Array.of(-6.9, NaN, NaN, 6.9);
  const layout = getGrid(input);
  const source = getBand(input.layer, layout, input.values['field']);
  const step = {kind: 'focal', radius: 1, statistic: 'Median'} as const;
  const counts = Uint32Array.of(2, 2, 2, 2);
  const countsForPublication = prepareFocalCounts(step, source, summary, positions, counts);
  expect(countsForPublication.buffer).toBe(counts.buffer);
  const result = assembleFocal(input, layout, summary, positions, countsForPublication);
  expect(result.features.map(feature => feature.properties['Relative position'])).toEqual([
    Math.fround(-6.9),
    null,
    Math.fround(6.9)
  ]);
  expect(result.features.map(feature => feature.properties['Window count'])).toEqual([2, null, 2]);
  summary[0] = Infinity;
  expect(() =>
    prepareFocalCounts(step, source, summary, positions, Uint32Array.of(2, 2, 2, 2))
  ).toThrow(/exceeds float32 range/);
});

it.each([
  0.7, 0.9
])('preserves rasterized precision for CPU exposure at %s after reopening', async threshold => {
  const below = threshold - Number.EPSILON;
  const input = makeInput(
    [
      {type: 'Feature', geometry: {type: 'Point', coordinates: [0, 1]}, properties: {value: below}},
      {type: 'Feature', geometry: {type: 'Point', coordinates: [1, 0]}, properties: {value: below}}
    ],
    {field: 'value', statistic: 'mean', width: 2, height: 2}
  );
  const packed = packRasterization(input, device);
  const gpu = assembleRasterization(
    input,
    packed,
    Uint32Array.of(1, 0, 0, 1),
    Float32Array.of(threshold, NaN, NaN, threshold)
  );
  const cpu = await rasterizeTool.run(input);
  expect(await countExposure(gpu, 'Cell value', threshold)).toBe(2);
  expect(await countExposure(cpu, 'Cell value', threshold)).toBe(0);
});

it('preserves a reopened float32 source band through fill, including when no cells change', async () => {
  const input = makeGrid();
  const layout = getGrid(input);
  const focal = assembleFocal(
    input,
    layout,
    Float32Array.of(0.7, NaN, NaN, 0.7),
    Float32Array.of(0, NaN, NaN, 0),
    Float32Array.of(2, NaN, NaN, 2)
  );
  const reopened = reopenDataset(focal, {field: 'Focal median', minimum: 1, passes: 2});
  const surface = Float32Array.of(0.7, 0.7, NaN, 0.7);
  const unchanged = publishFill(reopened, Float32Array.of(0.7, NaN, NaN, 0.7), new Float32Array(4));
  const filled = publishFill(reopened, surface, Float32Array.of(0, 1, 0, 0));
  expect(await countExposure(unchanged, 'Filled', 0.7)).toBe(2);
  expect(await countExposure(filled, 'Filled', 0.7)).toBe(3);
});

it('counts every rounded boundary in CPU exposure after reopening', async () => {
  const below = Math.fround(0.7);
  const input = makeInput(
    [0.7, null, below, null].map((value, index) => ({
      type: 'Feature',
      geometry: gridPolygon([0, 0, 2, 2], 2, 2, index),
      properties: {value}
    })),
    {field: 'value', minimum: 1, passes: 2}
  );
  const result = publishFill(input, new Float32Array(4).fill(below), Float32Array.of(0, 1, 0, 2));
  const reopened = reopenDataset(result, {field: 'Filled', minimum: 1, passes: 2});
  const layout = getGrid(reopened);
  const precision = getRasterBandPrecision(layout, 'Filled');
  const values = Array.from(getBand(reopened.layer, layout, 'Filled'));
  expect(values).toEqual([0.7, below, below, below]);
  expect(precision).toEqual(new Set([1, 3]));
  expect(await countExposure(result, 'Filled', 0.7)).toBe(4);
  const repeated = reopenDataset(
    publishFill(reopened, new Float32Array(4).fill(below), new Float32Array(4)),
    {field: 'Filled'}
  );
  expect(getRasterBandPrecision(getGrid(repeated), 'Filled')).toEqual(new Set([1, 3]));
  expect(await countExposure(repeated.layer, 'Filled', 0.7)).toBe(4);
});

it('preserves validated cell masks during raster publication and keeps independent field markers', async () => {
  const rounded = Math.fround(0.7);
  const input = makeInput(
    [rounded, rounded, 0.7, rounded].map((value, index) => ({
      type: 'Feature',
      geometry: gridPolygon([0, 0, 2, 2], 2, 2, index),
      properties: {value, calculated: rounded, replaced: rounded}
    })),
    {field: 'value'}
  );
  const dataset = {
    ...input.layer,
    summary: [
      {
        label: 'grid',
        value: JSON.stringify({
          width: 2,
          height: 2,
          spacing: [1, 1],
          firstCenter: [0.5, 1.5],
          float32Cells: {value: [1, 3], replaced: [0]}
        })
      },
      {label: 'float32Fields', value: JSON.stringify(['calculated', 'replaced'])}
    ]
  };
  const restored = reopenDataset(dataset, input.values);
  const layout = getGrid(restored);
  const result = publishGridPrecision(
    {name: 'Retained', features: restored.layer.features},
    layout,
    ['replaced'],
    []
  );
  expect(await countExposure(result, 'value', 0.7)).toBe(4);
  expect(getGrid(reopenDataset(result, input.values)).float32Cells).toEqual({value: [1, 3]});
  const withFields = publishGridPrecision(
    {name: 'Retained fields', features: restored.layer.features},
    layout,
    ['replaced'],
    [],
    restored.layer
  );
  expect(withFields.summary).toContainEqual({label: 'float32Fields', value: '["calculated"]'});
});

it.each([
  'encode',
  'readback'
] as const)('preserves a linked terrain %s failure when terrain teardown also fails', async phase => {
  const declarationDevice = createNullWebGPUDevice();
  const grid = {
    width: 3,
    height: 3,
    affine: [1, 0, 0, 0, -1, 3],
    pixelInterpretation: 'area'
  } as const;
  const operationFailure = new Error('Terrain ' + phase + ' failed');
  const cleanupFailure = new Error('Terrain teardown failed');
  const destroyTerrain = vi.fn(() => {
    throw cleanupFailure;
  });
  const compile = vi.spyOn(GPUCommandGraph.prototype, 'compileAsync').mockResolvedValue({
    encode() {
      if (phase === 'encode') throw operationFailure;
    },
    destroy: destroyTerrain
  } as unknown as CompiledGPUCommandGraph);
  const createBuffer = declarationDevice.createBuffer.bind(declarationDevice);
  const allocate = vi.spyOn(declarationDevice, 'createBuffer').mockImplementation(properties => {
    const buffer = createBuffer(properties);
    Object.defineProperty(buffer, 'handle', {value: Symbol(buffer.id), writable: true});
    if (buffer.id === 'terrain-slope' && phase === 'readback')
      vi.spyOn(buffer, 'readAsync').mockRejectedValue(operationFailure);
    return buffer;
  });
  const encoder = declarationDevice.createCommandEncoder();
  const destroyEncoder = vi.spyOn(encoder, 'destroy');
  const createEncoder = vi
    .spyOn(declarationDevice, 'createCommandEncoder')
    .mockReturnValue(encoder);
  const elevation = declarationDevice.createBuffer({usage: Buffer.STORAGE, byteLength: 36});
  const release = vi.fn();
  const encode = () => ({grid, values: elevation, retain: () => release});
  const link: SurfaceLink = {target: 'terrain', field: 'Filled', settings: {}};
  try {
    const execution =
      phase === 'encode'
        ? runResidentTerrain(declarationDevice, encode)
        : submitSurface(link, declarationDevice, new AbortController().signal, encode);
    await expect(execution).rejects.toMatchObject({cause: operationFailure});
    expect(destroyTerrain).toHaveBeenCalledOnce();
    expect(destroyEncoder).toHaveBeenCalledOnce();
    expect(release).toHaveBeenCalledOnce();
    expect(link.bands).toBeUndefined();
    expect(elevation.destroyed).toBe(false);
    expect(declarationDevice.isLost).toBe(false);
  } finally {
    createEncoder.mockRestore();
    destroyEncoder.mockRestore();
    allocate.mockRestore();
    compile.mockRestore();
    elevation.destroy();
    declarationDevice.destroy();
  }
});

it('reaches an individual WebGPU submission when an automatic workflow chain exceeds its budget', async () => {
  const size = 100;
  const input = makeInput(
    Array.from({length: size ** 2}, (_, index) => ({
      type: 'Feature',
      geometry: gridPolygon([0, 0, 1, 1], size, size, index),
      properties: {value: 1}
    })),
    {}
  );
  const workflow = emptyWorkflow('Oversized fusion');
  workflow.steps = Array.from({length: 32}, (_, index) => ({
    id: 'step-' + (index + 1),
    source: index === 0 ? 'active' : 'step-' + index,
    name: '',
    keep: true,
    engine: 'WebGPU',
    toolId: 'raster-focal',
    values: {field: index === 0 ? 'value' : 'Focal median', statistic: 'Median', radius: 5}
  }));
  const declarationDevice = createNullWebGPUDevice();
  const boundary = new Error('Reached individual graph compilation');
  const compile = vi
    .spyOn(GPUCommandGraph.prototype, 'compileAsync')
    .mockRejectedValueOnce(boundary);
  try {
    await expect(
      runWorkflow(
        workflow,
        input,
        {
          processingTools: [{...focalTool, engines: {WebGPU: {run: runFocal}}}],
          runTool: async (_, run) => {
            expect(run[residentRasterLink]?.plan.steps).toHaveLength(32);
            return runFocal({...run, device: declarationDevice});
          }
        },
        {signal: input.signal}
      )
    ).rejects.toBe(boundary);
    expect(compile).toHaveBeenCalledTimes(1);
  } finally {
    compile.mockRestore();
    declarationDevice.destroy();
  }
});

it('declares rasterization and resident neighborhoods through public contributors', async () => {
  const declarationDevice = createNullWebGPUDevice();
  const compile = vi.spyOn(GPUCommandGraph.prototype, 'compileAsync');
  compile.mockRejectedValueOnce(new Error('Stopped after graph declaration'));
  const conditional = vi.spyOn(GPURasterConditional.prototype, 'getCommandNodes');
  const arithmetic = vi.spyOn(GPURasterArithmetic.prototype, 'getCommandNodes');
  const allocate = vi.spyOn(declarationDevice, 'createBuffer');
  try {
    const grid = {
      width: 3,
      height: 3,
      affine: [1, 0, 0, 0, -1, 3],
      pixelInterpretation: 'area'
    } as const;
    await expect(
      compileNeighborhood(
        declarationDevice,
        {
          grid,
          steps: [
            {kind: 'fill', passes: 2, minimum: 1},
            {kind: 'focal', statistic: 'Median', radius: 1},
            {kind: 'focal', statistic: 'Relative position', radius: 1}
          ]
        },
        true,
        Uint32Array.of(1, 1, 1, 1, 0, 1, 1, 1, 1)
      )
    ).rejects.toThrow('Stopped after graph declaration');
    expect(conditional).toHaveBeenCalledTimes(8);
    expect(arithmetic).toHaveBeenCalledTimes(7);
    compile.mockRejectedValueOnce(new Error('Stopped after rasterize declaration'));
    await expect(rasterizeEngine.run({...makePoints(), device: declarationDevice})).rejects.toThrow(
      'Stopped after rasterize declaration'
    );
    expect(allocate.mock.results.length).toBeGreaterThan(0);
    expect(allocate.mock.results.every(result => result.value?.destroyed)).toBe(true);
    expect(declarationDevice.isLost).toBe(false);
  } finally {
    allocate.mockRestore();
    arithmetic.mockRestore();
    conditional.mockRestore();
    compile.mockRestore();
    declarationDevice.destroy();
  }
});
