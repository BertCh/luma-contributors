// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {Device} from '@luma.gl/core/api';
import {beforeAll, expect, it, vi} from 'vitest';
import type {MapFeature} from '../src/map/features';
import drainageNetwork from '../src/workspace/processing/gpu/drainage-network';
import filter from '../src/workspace/processing/gpu/filter';
import rasterContours from '../src/workspace/processing/gpu/raster-contours';
import streamReaches from '../src/workspace/processing/gpu/stream-reaches';
import {contourTool} from '../src/workspace/processing/raster-contours';
import {drainageTool, reachTool} from '../src/workspace/processing/raster-flow';
import {gridPolygon} from '../src/workspace/processing/raster-grid';
import type {ToolRun, ToolValues} from '../src/workspace/processing/types';
import {createLayer} from '../src/workspace/session';

let device: Device;
beforeAll(async () => {
  const available = await getWebGPUTestDevice();
  if (!available) throw new Error('The GR-3 raster engine specs require WebGPU.');
  device = available;
});

function makeRun(
  elevations: (number | null)[],
  width: number,
  height: number,
  values: ToolValues = {field: 'elevation', fill: false, threshold: 2}
): ToolRun {
  const layer = createLayer(
    {
      name: 'Raster fixture',
      features: elevations.map((elevation, cell) => ({
        type: 'Feature',
        id: cell,
        geometry: gridPolygon(
          [0, (-height * 0.01) / 2, width * 0.01, (height * 0.01) / 2],
          width,
          height,
          cell
        ),
        properties: {elevation}
      }))
    },
    'raster-fixture'
  );
  return {
    layer,
    kind: layer.kind,
    layers: [layer],
    rows: elevations.map((_, cell) => cell),
    values,
    signal: new AbortController().signal,
    device
  };
}

function contourRun(elevations: (number | null)[], level = 0) {
  return makeRun(elevations, 2, 2, {field: 'elevation', mode: 'single', level});
}

function segmentBoundaryPairs(feature: MapFeature) {
  if (feature.geometry.type !== 'MultiLineString') throw new Error('Expected contour segments.');
  return feature.geometry.coordinates
    .map(segment =>
      segment
        .map(([x, y]) =>
          Math.abs(x - 0.005) < 1e-7
            ? 'west'
            : Math.abs(x - 0.015) < 1e-7
              ? 'east'
              : Math.abs(y - 0.005) < 1e-7
                ? 'north'
                : 'south'
        )
        .sort()
        .join(',')
    )
    .sort();
}

it('agrees on D8 counts, bearings, stream threshold, basin IDs and missing cells', async () => {
  const input = makeRun([3, 2, 1, 3, 2, 1, null, 2, 1], 3, 3);
  const cpu = await drainageTool.run(input);
  const gpu = await drainageNetwork.run(input);
  expect(gpu.source).toContain('WebGPU · GPUTerrainFlow');
  expect(gpu.summary?.map(item => item.label)).toEqual(cpu.summary?.map(item => item.label));
  expect(gpu.features.map(feature => feature.properties['Contributing cells'])).toEqual([
    1,
    2,
    3,
    1,
    2,
    3,
    null,
    1,
    2
  ]);
  for (const [index, feature] of gpu.features.entries()) {
    const expected = cpu.features[index].properties;
    expect(feature.geometry).toEqual(cpu.features[index].geometry);
    expect({...feature.properties, 'Upstream km²': expected['Upstream km²']}).toEqual(expected);
    // Near the equator the WGS84 upstream area is about 0.45 percent smaller.
    const area = feature.properties['Upstream km²'];
    if (expected['Upstream km²'] === null) expect(area).toBeNull();
    else expect(Number(area) / Number(expected['Upstream km²'])).toBeCloseTo(0.9955, 4);
  }
  const firstArea = Number(gpu.features[0].properties['Upstream km²']);
  expect(Number(gpu.features[1].properties['Upstream km²']) / firstArea).toBeCloseTo(2, 6);
  expect(Number(gpu.features[2].properties['Upstream km²']) / firstArea).toBeCloseTo(3, 6);
  const masked = {...input, rows: input.rows.filter(row => row !== 7)};
  const maskedCpu = await drainageTool.run(masked);
  const maskedGpu = await drainageNetwork.run(masked);
  expect(maskedGpu.features.map(feature => feature.properties['Contributing cells'])).toEqual([
    1,
    2,
    3,
    1,
    2,
    3,
    null,
    1
  ]);
  expect(maskedGpu.features[6].properties['Upstream km²']).toBeNull();
  expect(
    Number(maskedGpu.features[7].properties['Upstream km²']) /
      Number(maskedCpu.features[7].properties['Upstream km²'])
  ).toBeCloseTo(0.9955, 4);
}, 120_000);

it('agrees on reach geometry, endpoints and order at a confluence', async () => {
  const input = makeRun([null, 4, null, 4, 2, 1.5, null, null, null], 3, 3, {
    field: 'elevation',
    fill: false,
    threshold: 1
  });
  const cpu = await reachTool.run(input);
  const denseReadbacks: string[] = [];
  const createBuffer = device.createBuffer.bind(device);
  const trackBuffers = vi.spyOn(device, 'createBuffer').mockImplementation(properties => {
    const buffer = createBuffer(properties);
    const id = 'id' in properties ? properties.id : undefined;
    if (id === 'directions' || id === 'streams') {
      const read = buffer.readAsync.bind(buffer);
      buffer.readAsync = (...parameters) => {
        denseReadbacks.push(id);
        return read(...parameters);
      };
    }
    return buffer;
  });
  const gpu = await Promise.resolve(streamReaches.run(input)).finally(() =>
    trackBuffers.mockRestore()
  );
  expect(denseReadbacks).toEqual([]);
  expect(gpu.source).toContain('GPUTerrainStreamNetwork');
  expect(gpu.summary).toEqual([
    ...(cpu.summary ?? []),
    {label: 'float32Fields', value: '["Length (m)"]'}
  ]);
  expect(gpu.features.map(feature => [feature.id, feature.properties['Stream order']])).toEqual([
    [2, 1],
    [4, 1],
    [5, 2]
  ]);
  for (const [index, feature] of gpu.features.entries()) {
    const expected = cpu.features[index].properties;
    expect(feature.geometry).toEqual(cpu.features[index].geometry);
    expect({...feature.properties, 'Length (m)': expected['Length (m)']}).toEqual(expected);
  }
  // North-south WGS84 length near the equator differs by about 0.56 percent from the sphere.
  expect(
    Number(gpu.features[0].properties['Length (m)']) /
      Number(cpu.features[0].properties['Length (m)'])
  ).toBeCloseTo(0.9944, 4);
}, 120_000);

it('routes equal D8 slopes east-first and uses a different filled-flat gradient', async () => {
  const ties = makeRun([2, 2, 2, 0, 1, 0, 2, 2, 2], 3, 3, {
    field: 'elevation',
    fill: false,
    threshold: 1
  });
  const cpuTies = await drainageTool.run(ties);
  const gpuTies = await drainageNetwork.run(ties);
  expect(cpuTies.features[4].properties['Direction (°)']).toBe(270);
  expect(gpuTies.features[4].properties['Direction (°)']).toBe(90);
  const cpuReaches = await reachTool.run(ties);
  const gpuReaches = await streamReaches.run(ties);
  expect(cpuReaches.features.find(feature => feature.id === 5)?.properties.Basin).toBe(4);
  expect(gpuReaches.features.find(feature => feature.id === 5)?.properties.Basin).toBe(6);

  // These east and north drops differ by less than the change in their distance ratio.
  const geographic = makeRun([3, 1, 3, 3, 2, 0.997, 3, 3, 3], 3, 3);
  expect((await drainageTool.run(geographic)).features[4].properties['Direction (°)']).toBe(90);
  expect((await drainageNetwork.run(geographic)).features[4].properties['Direction (°)']).toBe(0);

  const flat = makeRun(Array(9).fill(5), 3, 3, {field: 'elevation', fill: true, threshold: 1});
  const cpuFlat = await drainageTool.run(flat);
  const gpuFlat = await drainageNetwork.run(flat);
  expect(cpuFlat.features[4].properties['Direction (°)']).toBe(315);
  expect(gpuFlat.features[4].properties['Direction (°)']).toBe(90);
  expect(gpuFlat.features[4].properties['Fill depth']).toBe(0);
  expect((await reachTool.run(flat)).features[0].properties.Basin).toBe(1);
  expect((await streamReaches.run(flat)).features[0].properties.Basin).toBe(6);
}, 120_000);

it('checks the published reach count against the remaining workflow budget', async () => {
  const input = makeRun([null, 4, null, 4, 2, 1.5, null, null, null], 3, 3, {
    field: 'elevation',
    fill: false,
    threshold: 1
  });
  const limited = {...input, outputLimits: {rows: 2}};
  await expect(streamReaches.run(limited)).rejects.toThrow(/2-row output budget/);
  limited.outputLimits.rows = 3;
  expect((await streamReaches.run(limited)).features).toHaveLength(3);
}, 120_000);

it('fills a closed depression to its spill elevation and preserves the fill depth', async () => {
  const bowl = makeRun([4, 4, 4, 4, -1, 4, 4, 4, 2], 3, 3, {
    field: 'elevation',
    fill: true,
    threshold: 1
  });
  const cpu = await drainageTool.run(bowl);
  const gpu = await drainageNetwork.run(bowl);
  expect(cpu.features[4].properties['Filled elevation']).toBe(2);
  expect(gpu.features[4].properties['Filled elevation']).toBe(2);
  expect(gpu.features[4].properties['Fill depth']).toBe(3);
  expect(gpu.features[4].properties['Contributing cells']).toBe(7);
  expect(gpu.features[8].properties['Contributing cells']).toBe(9);
  const cellArea = Number(gpu.features[0].properties['Upstream km²']);
  expect(Number(gpu.features[4].properties['Upstream km²']) / cellArea).toBeCloseTo(7, 5);
  expect(Number(gpu.features[8].properties['Upstream km²']) / cellArea).toBeCloseTo(9, 5);
  const unfilled = await drainageNetwork.run({...bowl, values: {...bowl.values, fill: false}});
  expect(unfilled.features[4].properties['Filled elevation']).toBe(-1);
  expect(unfilled.features[4].properties['Fill depth']).toBe(0);
}, 120_000);

it('uses the packed float32 surface when a small slope rounds to a flat', async () => {
  const input = makeRun([1 + 1e-8, 1, null, null], 2, 2, {
    field: 'elevation',
    fill: false,
    threshold: 1
  });
  expect((await drainageTool.run(input)).features[0].properties['Direction (°)']).toBe(90);
  expect((await drainageNetwork.run(input)).features[0].properties['Direction (°)']).toBeNull();
  expect((await reachTool.run(input)).features).toHaveLength(1);
  await expect(streamReaches.run(input)).rejects.toThrow(/No stream segments/);
}, 120_000);

it('agrees on a known contour and supports automatic levels', async () => {
  const input = contourRun([0, 2, -2, 0]);
  const cpu = await contourTool.run(input);
  const gpu = await rasterContours.run(input);
  expect(gpu.source).toContain('WebGPU · GPUIsolines');
  expect(gpu.source).toContain('GPUGeometryMeasures');
  expect(gpu.summary).toEqual([
    ...(cpu.summary ?? []),
    {label: 'float32Fields', value: '["Level","Length (m)"]'}
  ]);
  expect(gpu.features).toHaveLength(1);
  const expectedLength = cpu.features[0].properties['Length (m)'];
  expect({...gpu.features[0].properties, 'Length (m)': expectedLength}).toEqual(
    cpu.features[0].properties
  );
  expect(Number(gpu.features[0].properties['Length (m)']) / Number(expectedLength)).toBeCloseTo(
    1,
    5
  );
  expect(segmentBoundaryPairs(gpu.features[0])).toEqual(['east,west']);
  const gradient = makeRun([0, 6, 0, 6], 2, 2, {field: 'elevation', mode: 'auto', count: 2});
  const cpuAutomatic = await contourTool.run(gradient);
  const gpuAutomatic = await rasterContours.run(gradient);
  expect(gpuAutomatic.features.map(feature => feature.properties.Level)).toEqual([2, 4]);
  expect(gpuAutomatic.features.map(feature => feature.properties.Segments)).toEqual([1, 1]);
  expect(cpuAutomatic.features.map(feature => feature.properties.Segments)).toEqual([2, 2]);
  // Float32 crossing fractions move the longitude by less than 1e-9 degrees on this grid.
  for (const [index, feature] of gpuAutomatic.features.entries()) {
    if (feature.geometry.type !== 'MultiLineString') throw new Error('Expected contour segments.');
    expect(feature.geometry.coordinates[0][0][0]).toBeCloseTo(0.005 + (0.01 * (index + 1)) / 3, 9);
    expect(
      Number(feature.properties['Length (m)']) /
        Number(cpuAutomatic.features[index].properties['Length (m)'])
    ).toBeCloseTo(1, 5);
  }
}, 120_000);

it('retains a published WebGPU contour when filtered at its original decimal level', async () => {
  const input = contourRun([0, 2, 0, 2], 0.7);
  const dataset = await rasterContours.run(input);
  const layer = createLayer(dataset, 'published-contour');
  expect(layer.features[0].properties.Level).toBe(Math.fround(0.7));
  expect(Number(layer.features[0].properties.Level)).toBeLessThan(0.7);
  const retained = await filter.run({
    ...input,
    layer,
    layers: [layer],
    rows: [0],
    kind: layer.kind,
    values: {field: 'Level', operator: 'atLeast', value: '0.7'}
  });
  expect(retained.features).toEqual(layer.features);
}, 120_000);

it('preserves both near-level ridge crossings and measures their combined length on WebGPU', async () => {
  const width = 128;
  const values = Array<number>(2 * width).fill(-200);
  values[90] = values[width + 90] = 200.001;
  const input = makeRun(values, width, 2, {field: 'elevation', mode: 'single', level: 200});
  const cpu = (await contourTool.run(input)).features[0];
  const gpu = (await rasterContours.run(input)).features[0];
  expect(cpu.properties.Segments).toBe(4);
  expect(gpu.properties.Segments).toBe(2);
  expect(Number(gpu.properties['Length (m)']) / Number(cpu.properties['Length (m)'])).toBeCloseTo(
    1,
    5
  );
}, 120_000);

it('shows the bilinear saddle, float32 equality and missing-corner contour rules', async () => {
  const saddle = contourRun([1, -2, -2, 1]);
  expect(segmentBoundaryPairs((await contourTool.run(saddle)).features[0])).toEqual([
    'east,north',
    'south,west'
  ]);
  expect(segmentBoundaryPairs((await rasterContours.run(saddle)).features[0])).toEqual([
    'east,south',
    'north,west'
  ]);

  const equal = contourRun([0.1, 0.1, -1, -1], 0.1);
  await expect(contourTool.run(equal)).rejects.toThrow(/No contour lines/);
  const equality = await rasterContours.run(equal);
  expect(equality.features[0].properties.Level).toBe(Math.fround(0.1));
  expect(segmentBoundaryPairs(equality.features[0])).toEqual(['east,west']);

  const missing = contourRun([0, 2, null, 0]);
  expect((await contourTool.run(missing)).features).toHaveLength(1);
  await expect(rasterContours.run(missing)).rejects.toThrow(/No contour lines/);
}, 120_000);

it('refuses a contour result whose packed segment output would be truncated', async () => {
  const size = 68;
  const checkerboard = Array.from(
    {length: size * size},
    (_, cell) => (Math.floor(cell / size) + (cell % size)) % 2
  );
  const input = makeRun(checkerboard, size, size, {field: 'elevation', mode: 'auto', count: 32});
  // The contributor finds two segments per square and level, exceeding the 250,000-row budget.
  await expect(rasterContours.run(input)).rejects.toThrow(/GPUIsolines segment capacity/);
}, 120_000);

it('honors cancellation between tracing and measuring contours', async () => {
  const input = contourRun([0, 2, -2, 0]);
  const controller = new AbortController();
  const messages: string[] = [];
  await expect(
    rasterContours.run({
      ...input,
      signal: controller.signal,
      progress(_fraction, message) {
        messages.push(message);
        if (message === 'Measuring contours')
          controller.abort(new Error('Cancelled before measuring'));
      }
    })
  ).rejects.toThrow('Cancelled before measuring');
  expect(messages).toEqual(['Tracing contours', 'Reading WebGPU results', 'Measuring contours']);
  expect(device.isLost).toBe(false);
}, 120_000);

it('rejects an empty selection and honors cancellation before submitting the graph', async () => {
  const input = makeRun([0, 1, 2, 3], 2, 2);
  for (const [cpu, gpu] of [
    [drainageTool, drainageNetwork],
    [reachTool, streamReaches],
    [contourTool, rasterContours]
  ]) {
    const empty = {...input, rows: []};
    await expect(async () => cpu.run(empty)).rejects.toThrow();
    await expect(gpu.run(empty)).rejects.toThrow(/selected row count/);
    const controller = new AbortController();
    await expect(
      gpu.run({
        ...input,
        values: {...input.values, mode: 'single', level: 1},
        signal: controller.signal,
        progress() {
          controller.abort(new Error('Cancelled before WebGPU submission'));
        }
      })
    ).rejects.toThrow('Cancelled before WebGPU submission');
    expect(device.isLost).toBe(false);
  }
}, 120_000);
