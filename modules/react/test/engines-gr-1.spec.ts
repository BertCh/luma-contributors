// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it, vi} from 'vitest';
import type {MapFeature} from '../src/map/features';
import fillEngine from '../src/workspace/processing/gpu/raster-fill';
import focalEngine from '../src/workspace/processing/gpu/raster-focal';
import rasterizeEngine from '../src/workspace/processing/gpu/rasterize-points';
import {getGrid, gridPolygon} from '../src/workspace/processing/raster-grid';
import {fillTool, focalTool, rasterizeTool} from '../src/workspace/processing/raster-local';
import type {ToolRun, ToolValues} from '../src/workspace/processing/types';
import {emptyWorkflow, runWorkflow} from '../src/workspace/processing/workflow-model';
import {createLayer, getInputKind, type MapDataset} from '../src/workspace/session';

async function requireWebGPU() {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('GR-1 raster engines require WebGPU.');
  return device;
}

function makeInput(
  features: MapFeature[],
  values: ToolValues,
  rows = features.map((_, index) => index)
): ToolRun {
  const layer = createLayer({name: 'Raster fixture', features}, 'fixture');
  return {
    layer,
    layers: [layer],
    rows,
    kind: layer.kind,
    signal: new AbortController().signal,
    values
  };
}

function point(longitude: number, latitude: number, value: number | null): MapFeature {
  return {
    type: 'Feature',
    geometry: {type: 'Point', coordinates: [longitude, latitude]},
    properties: {value}
  };
}

function raster(values: (number | null)[], width: number, height: number): MapFeature[] {
  return values.map((value, index) => ({
    type: 'Feature',
    geometry: gridPolygon([0, 0, width, height], width, height, index),
    properties: {value}
  }));
}

function column(dataset: MapDataset, field: string) {
  return dataset.features.map(feature => feature.properties[field]);
}

function loadGrid(dataset: MapDataset) {
  const layer = createLayer(JSON.parse(JSON.stringify(dataset)), 'published');
  return getGrid({
    layer,
    layers: [layer],
    kind: layer.kind,
    rows: layer.features.map((_, index) => index)
  });
}

function trackMeasurementReads(input: ToolRun) {
  const column = input.layer.columns.find(item => item.key === input.values['field'])!;
  const values = column.values;
  const read = vi.fn(() => values);
  Object.defineProperty(column, 'values', {get: read});
  return read;
}

it('reduces every rasterize statistic on WebGPU, with identical decimal-edge ownership', async () => {
  const device = await requireWebGPU();
  const features = [
    point(10, 1, 16_777_217),
    point(10.1, 0.75, 2),
    point(10.11, 0.75, 6),
    point(10.22, 0.4, null),
    point(10.4, 0, 4)
  ];
  const summaries = {count: 2, min: 2, max: 6, sum: 8, mean: 4};
  const progress = vi.fn();
  const destroy = vi.spyOn(device, 'destroy');
  try {
    for (const [statistic, expected] of Object.entries(summaries)) {
      const input = makeInput(features, {field: 'value', width: 4, height: 2, statistic});
      const cpu = await rasterizeTool.run(input);
      const gpu = await rasterizeEngine.run({...input, device, progress});
      expect(gpu.features.map(feature => feature.geometry)).toEqual(
        cpu.features.map(feature => feature.geometry)
      );
      const cpuGrid = loadGrid(cpu);
      const gpuGrid = loadGrid(gpu);
      expect(gpuGrid).toMatchObject({
        width: cpuGrid.width,
        height: cpuGrid.height,
        spacing: cpuGrid.spacing.map(value => expect.closeTo(value, 12)),
        firstCenter: cpuGrid.firstCenter.map(value => expect.closeTo(value, 12))
      });
      expect(cpuGrid.float32Bands).toEqual([]);
      expect(gpuGrid.float32Bands).toEqual(statistic === 'count' ? [] : ['Cell value']);
      expect(gpu.source).toContain('WebGPU (GPUGroupStatistics)');
      expect(column(gpu, 'Sample count')).toEqual(column(cpu, 'Sample count'));
      expect(column(gpu, 'Sample count')).toEqual([
        1,
        2,
        0,
        0,
        0,
        0,
        statistic === 'count' ? 1 : 0,
        1
      ]);
      expect(column(gpu, 'Cell value')[1]).toBe(expected);
      expect(column(gpu, 'Cell value').slice(1)).toEqual(column(cpu, 'Cell value').slice(1));
      if (statistic !== 'count') {
        // At this magnitude the float32 spacing is two.
        expect(column(cpu, 'Cell value')[0]).toBe(16_777_217);
        expect(column(gpu, 'Cell value')[0]).toBe(Math.fround(16_777_217));
      }
    }
    expect(progress).toHaveBeenCalledWith(1, 'Rasterization complete');
    expect(destroy).not.toHaveBeenCalled();
  } finally {
    destroy.mockRestore();
  }
}, 120_000);

it('fills simultaneous generations, keeps omitted cells out and preserves measured values', async () => {
  const device = await requireWebGPU();
  const features = raster([0.1, null, null, null, null, null, null, null, null, null], 5, 2);
  const input = makeInput(
    features,
    {field: 'value', minimum: 1, passes: 3},
    [0, 1, 2, 4, 5, 6, 7, 9]
  );
  const cpu = await fillTool.run(input);
  const read = trackMeasurementReads(input);
  const gpu = await fillEngine.run({...input, device});
  expect(read).toHaveBeenCalledTimes(input.rows.length);
  expect(gpu.source).toContain('WebGPU (GPUFocalStatistics, GPURasterConditional)');
  expect(gpu.source).toContain('2 remaining');
  const cpuGrid = loadGrid(cpu);
  expect(cpuGrid.float32Cells).toBeUndefined();
  expect(loadGrid(gpu)).toEqual({...cpuGrid, float32Cells: {Filled: [1, 2, 5, 6, 7]}});
  expect(column(gpu, 'Fill pass')).toEqual(column(cpu, 'Fill pass'));
  expect(column(gpu, 'Fill pass')).toEqual([0, 1, 2, null, 1, 1, 2, null]);
  expect(column(gpu, 'Still missing')).toEqual([0, 0, 0, 1, 0, 0, 0, 1]);
  expect(column(gpu, 'Filled')).toEqual([
    0.1,
    Math.fround(0.1),
    Math.fround(0.1),
    null,
    Math.fround(0.1),
    Math.fround(0.1),
    Math.fround(0.1),
    null
  ]);
  // A tolerance of 1e-7 covers float32 rounding of this constant surface.
  const cpuValues = column(cpu, 'Filled');
  for (const [index, value] of column(gpu, 'Filled').entries()) {
    if (typeof value === 'number')
      expect(Math.abs(value - Number(cpuValues[index]))).toBeLessThan(1e-7);
    else expect(value).toBe(cpuValues[index]);
  }
  const minimumInput = makeInput(raster([1, null, 3, null, null, null, 7, null, 9], 3, 3), {
    field: 'value',
    minimum: 3,
    passes: 2
  });
  const minimumCPU = await fillTool.run(minimumInput);
  const minimumGPU = await fillEngine.run({...minimumInput, device});
  expect(column(minimumGPU, 'Fill pass')).toEqual(column(minimumCPU, 'Fill pass'));
  expect(column(minimumGPU, 'Fill pass')).toEqual([0, 2, 0, 2, 1, 2, 0, 2, 0]);
  expect(column(minimumGPU, 'Filled')[4]).toBe(5);
}, 120_000);

it('retains small cell sums beside a cell with a very large measurement', async () => {
  const device = await requireWebGPU();
  const input = makeInput([point(0, 1, 1), point(1, 0, 2 ** 100)], {
    field: 'value',
    width: 2,
    height: 2,
    statistic: 'sum'
  });
  const cpu = await rasterizeTool.run(input);
  const gpu = await rasterizeEngine.run({...input, device});
  expect(column(gpu, 'Cell value')).toEqual([1, null, null, 2 ** 100]);
  expect(column(gpu, 'Cell value')).toEqual(column(cpu, 'Cell value'));
}, 60_000);

it('preserves small signed sums and means in one cell in both observation orders', async () => {
  const device = await requireWebGPU();
  for (const values of [
    [1e16, 1, -1e16],
    [1e16, -1e16, 1]
  ]) {
    const features = [...values.map(value => point(0, 1, value)), point(1, 0, 4)];
    for (const statistic of ['sum', 'mean']) {
      const input = makeInput(features, {field: 'value', width: 2, height: 2, statistic});
      const output = await rasterizeEngine.run({...input, device});
      expect(column(output, 'Sample count')).toEqual([3, 0, 0, 1]);
      if (statistic === 'sum') expect(column(output, 'Cell value')[0]).toBe(1);
      else expect(column(output, 'Cell value')[0]).toBeCloseTo(1 / 3, 7);
    }
  }
}, 120_000);

it('clips focal windows, averages even medians and leaves invalid centers missing', async () => {
  const device = await requireWebGPU();
  const features = raster([1, 2, null, 8, 9, null, null, null, null], 3, 3);
  const expected = {
    Mean: 5,
    Minimum: 1,
    Maximum: 9,
    Range: 8,
    Median: 5,
    'Standard deviation': Math.sqrt(12.5),
    'Relative position': -16 / 3
  };
  for (const [statistic, value] of Object.entries(expected)) {
    const input = makeInput(features, {field: 'value', radius: 1, statistic});
    const cpu = await focalTool.run(input);
    const read = trackMeasurementReads(input);
    const gpu = await focalEngine.run({...input, device});
    expect(read).toHaveBeenCalledTimes(input.rows.length);
    const field = String(cpu.style?.field);
    expect(gpu.style?.field).toBe(field);
    expect(gpu.summary?.map(entry => entry.label)).toEqual(cpu.summary?.map(entry => entry.label));
    expect(gpu.source).toContain('WebGPU (GPUFocalStatistics');
    expect(column(gpu, 'Window count')).toEqual(column(cpu, 'Window count'));
    expect(column(gpu, 'Window count')).toEqual([4, 4, null, 4, 4, null, null, null, null]);
    const gpuValues = column(gpu, field);
    const cpuValues = column(cpu, field);
    if (statistic === 'Relative position' || statistic === 'Standard deviation') {
      // This fixture uses integer samples. Only the fractional float32 results may differ.
      expect(Math.abs(Number(gpuValues[0]) - value)).toBeLessThan(1e-6);
      for (const [index, reference] of cpuValues.entries()) {
        const actual = gpuValues[index];
        if (typeof reference === 'number') {
          expect(Number.isFinite(actual)).toBe(true);
          expect(Math.abs(Number(actual) - reference)).toBeLessThan(1e-6);
        } else expect(actual).toBeNull();
      }
    } else {
      expect(gpuValues[0]).toBe(value);
      expect(gpuValues).toEqual(cpuValues);
    }
    expect(gpuValues[2]).toBeNull();
    expect(Math.abs(Number(column(gpu, 'Relative position')[0]) + 16 / 3)).toBeLessThan(1e-6);
  }
}, 120_000);

it('retains the original lattice across a filtered mixed-layer WebGPU fill-to-focal workflow', async () => {
  const device = await requireWebGPU();
  const features = [
    ...[1, 0].flatMap(latitude =>
      [0, 1, 2].map(longitude => point(longitude, latitude, [1, 5, 9][longitude]))
    ),
    ...raster([0], 1, 1)
  ];
  const input = makeInput(features, {}, [0, 2, 3, 5]);
  input.kind = getInputKind(input.layer, input.rows);
  const workflow = emptyWorkflow('Filtered mixed lattice');
  workflow.steps = [
    {
      id: 'step-1',
      source: 'active',
      toolId: fillTool.id,
      engine: 'WebGPU',
      name: '',
      keep: true,
      values: {field: 'value', minimum: 1, passes: 2}
    },
    {
      id: 'step-2',
      source: 'step-1',
      toolId: focalTool.id,
      engine: 'WebGPU',
      name: '',
      keep: true,
      values: {field: 'Filled', statistic: 'Mean', radius: 1}
    }
  ];
  const results = await runWorkflow(
    workflow,
    input,
    {
      processingTools: [
        {...fillTool, engines: {WebGPU: fillEngine}},
        {...focalTool, engines: {WebGPU: focalEngine}}
      ],
      runTool: async (tool, run) =>
        (tool.id === fillTool.id ? fillEngine : focalEngine).run({...run, device})
    },
    {signal: input.signal}
  );
  const filled = results.get('step-1')!.layer;
  const focal = results.get('step-2')!.layer;
  expect(column(filled, 'Filled')).toEqual([1, 9, 1, 9]);
  expect(column(focal, 'Focal mean')).toEqual([1, 9, 1, 9]);
  expect(column(focal, 'Window count')).toEqual([2, 2, 2, 2]);
  expect(loadGrid(focal)).toMatchObject({width: 3, height: 2, spacing: [1, 1]});
}, 60_000);

it('calculates relative position at float32 precision and keeps single-sample diagnostics null', async () => {
  const device = await requireWebGPU();
  const input = makeInput(raster([16_777_217, 16_777_216, null, null, 4], 5, 1), {
    field: 'value',
    radius: 1,
    statistic: 'Relative position'
  });
  const cpu = await focalTool.run(input);
  const gpu = await focalEngine.run({...input, device});
  expect(column(cpu, 'Relative position')).toEqual([1, -1, null, null, null]);
  expect(column(gpu, 'Relative position')).toEqual([0, 0, null, null, null]);
  expect(column(gpu, 'Window count')).toEqual([2, 2, null, null, 1]);
}, 60_000);

it('reports empty selections before submitting any commands', async () => {
  const device = await requireWebGPU();
  const submit = vi.spyOn(device, 'submit');
  try {
    const points = makeInput(
      [point(0, 0, 1), point(1, 1, null)],
      {
        statistic: 'count',
        width: 2,
        height: 2
      },
      []
    );
    const cells = makeInput(
      raster([1, null, 3, 4], 2, 2),
      {
        field: 'value',
        radius: 1,
        statistic: 'Mean',
        passes: 2,
        minimum: 1
      },
      []
    );
    for (const [tool, engine, input, expected] of [
      [rasterizeTool, rasterizeEngine, points, /No usable observations/],
      [focalTool, focalEngine, cells, /1 to 65,536 cells/],
      [fillTool, fillEngine, cells, /1 to 65,536 cells/]
    ] as const) {
      await expect(Promise.resolve().then(() => tool.run(input))).rejects.toThrow(expected);
      await expect(engine.run({...input, device})).rejects.toThrow(expected);
    }
    expect(submit).not.toHaveBeenCalled();
  } finally {
    submit.mockRestore();
  }
});
