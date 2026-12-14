// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {Buffer} from '@luma.gl/core/api';
import {expect, test, vi} from 'vitest';
import {createIDWSession} from '../src/interpolation/session';
import {parseMapFeatures} from '../src/map/features';
import {createLayer} from '../src/workspace/session';
import {runResidentTerrain} from '../src/workspace/processing/gpu/surface';
import {processingTools, runTool} from '../src/workspace/processing/registry';
import {preparePipeline} from '../src/workspace/processing/pipeline';
import {runWorkflow} from '../src/workspace/processing/workflow-model';

test('the terrain chain keeps its source alive across layer replacement and never maps the intermediate', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Atlas terrain requires WebGPU');
  const session = await createIDWSession(device, {
    sampleCount: 4,
    width: 5,
    height: 5,
    bounds: [0, 0, 1, 1],
    geographic: true
  });
  const positions = device.createBuffer({
    usage: Buffer.STORAGE,
    data: new Float32Array([0, 0, 1, 0, 0, 1, 1, 1])
  });
  const values = device.createBuffer({
    usage: Buffer.STORAGE,
    data: new Float32Array([10, 20, 10, 20])
  });
  const submit = vi.spyOn(device, 'submit');
  try {
    const result = await runResidentTerrain(device, encoder => {
      const source = session.encode(encoder, {positions, values, settings: {searchRadius: 200000}});
      vi.spyOn(source.values, 'readAsync');
      return source;
    });
    try {
      session.destroy();
      expect(submit).toHaveBeenCalledTimes(1);
      expect(result.terrain.elevation).toBe(result.source.values);
      const release = result.terrain.retain();
      try {
        result.destroy();
        expect(result.source.values.destroyed).toBe(false);
        const bytes = await result.terrain.slope.readAsync(12 * 4, 4);
        expect(new DataView(bytes.buffer, bytes.byteOffset).getFloat32(0, true)).toBeGreaterThan(0);
        expect(result.source.values.readAsync).not.toHaveBeenCalled();
      } finally {
        release();
      }
      expect(result.source.values.destroyed).toBe(true);
    } finally {
      result.destroy();
    }
  } finally {
    vi.restoreAllMocks();
    session.destroy();
    positions.destroy();
    values.destroy();
  }
}, 60000);

test('workflow links the actual estimate or band and leaves masked terrain inputs unlinked', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Atlas terrain requires WebGPU');
  const layer = createLayer(
    {
      name: 'Stations',
      features: parseMapFeatures(
        'lon,lat,elevation,base\n0,0,10,1\n0.01,0,20,2\n0.02,0,30,3\n0,0.01,10,1\n0.01,0.01,20,2\n0.02,0.01,30,3\n0,0.02,10,1\n0.01,0.02,20,2\n0.02,0.02,30,3'
      )
    },
    'stations'
  );
  const input = {
    layer,
    layers: [layer],
    kind: layer.kind,
    rows: layer.features.map((_, index) => index)
  };
  const signal = new AbortController().signal;
  for (const toolId of ['idw-surface', 'kriging-with-diagnostics', 'band-math']) {
    const band = toolId === 'band-math';
    const model = preparePipeline(input, [
      {
        toolId,
        values: band
          ? {field: 'elevation', second: 'base', operation: 'subtract'}
          : {
              field: 'elevation',
              resolution: 4,
              radius: 10,
              ...(toolId.startsWith('kriging') && {manual: true, range: 1})
            }
      },
      {
        toolId: 'terrain-derivatives',
        values: {field: band ? 'Band result' : 'Estimate', azimuth: 270, zFactor: 2}
      }
    ]);
    const runtime = {
      processingTools,
      runTool: (tool: Parameters<typeof runTool>[0], run: Parameters<typeof runTool>[1]) =>
        runTool(tool, {...run, device})
    };
    const linked = (await runWorkflow(model, input, runtime, {signal})).get('step-2')!.layer;
    expect(linked.summary).toContainEqual({
      label: 'Elevation input',
      value: 'GPU buffer shared with the preceding step'
    });
    model.steps[1].values['noDataValue'] = -9999;
    const standalone = (await runWorkflow(model, input, runtime, {signal})).get('step-2')!.layer;
    expect(standalone.summary?.some(item => item.label === 'Elevation input')).toBe(false);
    expect(linked.features).toEqual(standalone.features);
  }
}, 60000);

test('a GeoArrow brush feeds masked interpolation and relief without a host selection or raster', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Atlas requires WebGPU');
  const arrow = await import('apache-arrow');
  const {createResidentPoints, createMapRangeSession} = await import('../src/workspace');
  const geometry = new arrow.FixedSizeList(2, new arrow.Field('xy', new arrow.Float64(), false));
  const table = new arrow.Table({
    points: arrow.vectorFromArray(
      [
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1],
        [0.5, 0.5],
        [0.5, 0.5]
      ],
      geometry
    ),
    elevation: arrow.vectorFromArray([10, 10, 10, 10, 1000, 2000], new arrow.Float32()),
    valid: arrow.vectorFromArray([true, true, true, true, true, false], new arrow.Bool())
  });
  table.schema.fields[0].metadata.set('ARROW:extension:name', 'geoarrow.point');
  const points = await createResidentPoints(device, table, {
    valueColumn: 'elevation',
    maskColumn: 'valid'
  });
  const release = [points.destroy];
  try {
    // The two coincident outliers must be excluded by different masks.
    expect(points.mask).toBeDefined();
    const brush = await createMapRangeSession(device, {
      values: [0, 1, 2, 3, 4, 0],
      mask: points.mask
    });
    release.push(brush.destroy);
    const predictions = await createIDWSession(device, {
      sampleCount: points.sampleCount,
      masked: true,
      geographic: true,
      width: 5,
      height: 5,
      bounds: [0, 0, 1, 1]
    });
    release.push(predictions.destroy);
    const submit = vi.spyOn(device, 'submit');
    const buffers = [points.positions, points.values, points.mask!];
    const result = await runResidentTerrain(device, encoder => {
      const selection = brush.encode(encoder, {maximum: 3});
      const source = predictions.encode(encoder, {
        positions: points.positions,
        values: points.values,
        mask: selection.mask,
        settings: {searchRadius: 200000}
      });
      buffers.push(selection.mask, selection.rows, selection.count, source.values);
      for (const buffer of buffers) vi.spyOn(buffer, 'readAsync');
      return source;
    });
    release.push(result.destroy);
    expect(submit).toHaveBeenCalledTimes(1);
    const sample = await result.terrain.elevation.readAsync(12 * 4, 4);
    expect(new DataView(sample.buffer, sample.byteOffset).getFloat32(0, true)).toBeCloseTo(10, 4);
    for (const buffer of buffers)
      expect(buffer.readAsync).toHaveBeenCalledTimes(buffer === result.terrain.elevation ? 1 : 0);
  } finally {
    vi.restoreAllMocks();
    for (const destroy of release.reverse()) destroy();
  }
}, 60000);
