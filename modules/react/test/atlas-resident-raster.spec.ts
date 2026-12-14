// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it, vi} from 'vitest';
import type {MapFeature} from '../src/map/features';
import {createLayer} from '../src/workspace/session';
import {gridPolygon} from '../src/workspace/processing/raster-grid';
import {processingTools, runTool} from '../src/workspace/processing/registry';
import {preparePipeline} from '../src/workspace/processing/pipeline';
import {runWorkflow} from '../src/workspace/processing/workflow-model';
import {readFloat32Buffer} from '../src/workspace/processing/gpu/pack';
import {createResidentRasterSession} from '../src/workspace/processing/gpu/resident-raster';
import {
  planResidentRaster,
  residentRasterLink
} from '../src/workspace/processing/gpu/resident-raster-plan';
import {runResidentTerrain, surfaceLink} from '../src/workspace/processing/gpu/surface';

const grid = {
  width: 3,
  height: 3,
  affine: [1, 0, 0, 0, -1, 3],
  pixelInterpretation: 'area'
} as const;
const samples = Float32Array.of(1, 2, 3, 4, NaN, 6, 7, 8, 9);

it('chains a borrowed raster through fill, median and range, rebinds gaps and retains only the output', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Resident Atlas raster requires WebGPU.');
  const session = await createResidentRasterSession(device, {
    grid,
    steps: [
      {kind: 'fill', passes: 2, minimum: 1},
      {kind: 'focal', statistic: 'Median', radius: 1},
      {kind: 'focal', statistic: 'Range', radius: 1}
    ]
  });
  const signal = new AbortController().signal;
  const source = device.createBuffer({usage: Buffer.STORAGE | Buffer.COPY_SRC, data: samples});
  const alternate = device.createBuffer({
    usage: Buffer.STORAGE,
    data: Float32Array.of(2, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN)
  });
  try {
    const read = vi.spyOn(Object.getPrototypeOf(source) as Buffer, 'readAsync');
    const submit = vi.spyOn(device, 'submit');
    const first = session.run({values: source});
    expect(submit).toHaveBeenCalledTimes(1);
    expect(read).not.toHaveBeenCalled();
    expect(Array.from(await readFloat32Buffer(first.values, signal))).toEqual([
      2, 2.5, 2, 3.5, 4, 3.5, 2, 2.5, 2
    ]);
    expect(await readFloat32Buffer(source, signal)).toEqual(samples);
    read.mockClear();
    submit.mockClear();
    const result = await runResidentTerrain(device, encoder =>
      session.encode(encoder, {values: alternate})
    );
    try {
      expect(submit).toHaveBeenCalledTimes(1);
      expect(read).not.toHaveBeenCalled();
      expect(result.terrain.elevation).toBe(first.values);
      expect(first.isCurrent()).toBe(false);
      expect(result.source.isCurrent()).toBe(true);
      expect(await readFloat32Buffer(result.terrain.slope, signal)).toEqual(new Float32Array(9));
      expect(() => session.run({values: first.values})).toThrow(/alias/);
      session.destroy();
      expect(first.values.destroyed).toBe(false);
    } finally {
      result.destroy();
    }
    expect(first.values.destroyed).toBe(true);
    expect(source.destroyed || alternate.destroyed).toBe(false);
  } finally {
    vi.restoreAllMocks();
    session.destroy();
    source.destroy();
    alternate.destroy();
  }
}, 60000);

function createFixture() {
  const features = Array.from(
    samples,
    (value, index): MapFeature => ({
      type: 'Feature',
      geometry: gridPolygon([0, 0, 3, 3], 3, 3, index),
      properties: {height: Number.isFinite(value) ? value : null}
    })
  );
  const layer = createLayer({name: 'Grid', features}, 'grid');
  const input = {layer, layers: [layer], kind: layer.kind, rows: features.map((_, index) => index)};
  const model = preparePipeline(input, [
    {toolId: 'raster-fill', values: {field: 'height', minimum: 1, passes: 2}},
    {toolId: 'raster-focal', values: {field: 'Filled', statistic: 'Mean'}},
    {toolId: 'raster-focal', values: {field: 'Focal mean', statistic: 'Maximum'}},
    {toolId: 'terrain-derivatives', values: {field: 'Focal maximum'}}
  ]);
  return {input, model};
}

it('publishes the same fields as four separate Atlas runs while sharing the elevation and neighborhood bands', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Resident Atlas raster requires WebGPU.');
  const {input, model} = createFixture();
  const signal = new AbortController().signal;
  const execute = (fused: boolean) => {
    return runWorkflow(
      model,
      input,
      {
        processingTools,
        runTool: (tool, run) =>
          runTool(tool, {
            ...run,
            device,
            engine: 'WebGPU',
            ...(!fused && {[residentRasterLink]: undefined, [surfaceLink]: undefined})
          })
      },
      {signal}
    );
  };
  const linked = await execute(true);
  const standalone = await execute(false);
  for (const [id, result] of linked) {
    expect(result.layer.features).toEqual(standalone.get(id)!.layer.features);
    if (id !== 'step-1')
      expect(result.layer.summary).toContainEqual({
        label: id === 'step-4' ? 'Elevation input' : 'Raster input',
        value: 'GPU buffer shared with the preceding step'
      });
  }
}, 60000);

it('ends a raster chain at independent inputs, CPU stages, cached results or preview boundaries', () => {
  const {
    model: {steps}
  } = createFixture();
  const requested = new Set(steps.map(step => step.id));
  const plan = () => planResidentRaster(steps, 0, steps[0].values, requested, new Map());
  expect(plan()?.targets).toEqual(['step-1', 'step-2', 'step-3']);
  expect(plan()?.terrain?.target).toBe('step-4');
  steps[3].values['noDataValue'] = 0;
  expect(plan()?.terrain).toBeUndefined();
  delete steps[3].values['noDataValue'];
  steps[2].values['noDataValue'] = -9999;
  expect(plan()?.targets).toEqual(['step-1', 'step-2']);
  delete steps[2].values['noDataValue'];
  steps[2].engine = 'CPU';
  expect(plan()?.targets).toEqual(['step-1', 'step-2']);
  delete steps[2].engine;
  requested.delete('step-2');
  expect(plan()).toBeUndefined();
  requested.add('step-2');
  expect(
    planResidentRaster(
      steps,
      0,
      steps[0].values,
      requested,
      new Map([
        [
          'step-2',
          {layer: createFixture().input.layer, rows: [], values: {}, inputCount: 0, milliseconds: 0}
        ]
      ])
    )
  ).toBeUndefined();
  steps[1].values['field'] = 'height';
  expect(plan()).toBeUndefined();
});
