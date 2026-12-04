// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUNetworkSnapping} from '@luma-contributors/analysis/gpu-network';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, test} from 'vitest';
import {requireTestDevice} from '../../analysis/test/utils/require-test-device';
import {getCatalogBinding, runCatalogOperationAsync} from '../src/analysis/catalog-bindings';
import type {CatalogFeatureCollection} from '../src/analysis/catalog-geojson';
import {withCatalogGpuSession} from '../src/analysis/catalog-gpu-session';
import {
  ANTIMERIDIAN_INPUTS,
  computeDirectSnapTwin,
  EXPECTED_SNAPS,
  makeLength49SnapInputs,
  makeSnapInputs,
  SNAP_DISTANCE,
  SNAP_POINTS
} from './catalog-snapping-twins.test-utils';

test('the default GPU path agrees with the CPU twin and keeps the invalid middle row', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const inputs = makeSnapInputs(true);
  const parameters = {coordinateSystem: 'planar', maximumSnapDistance: SNAP_DISTANCE};
  const binding = getCatalogBinding('network-snap-points')!;
  const gpu = await runCatalogOperationAsync(binding, parameters, inputs, {device});
  const cpu = await runCatalogOperationAsync(binding, parameters, inputs, {device, engine: 'cpu'});
  expect(gpu.engine, gpu.fallbackReason).toBe('gpu');
  expect(gpu.dispatchedContributors).toEqual(['GPUNetworkSnapping']);
  expect(gpu.summary['snap_search']).toBe('scan');
  expect(cpu.engine).toBe('cpu-reference');
  expect(cpu.dispatchedContributors).toEqual([]);

  const gpuColumns = gpu.tables[0].columns;
  const cpuColumns = cpu.tables[0].columns;
  expect(gpu.tables[0].columnTypes).toEqual(cpu.tables[0].columnTypes);
  expect(gpuColumns['source_id']).toEqual([
    'multipoint',
    'multipoint',
    'multipoint',
    '19',
    'corner-tie',
    'parallel'
  ]);
  expect(gpuColumns['edge_source_id']).toEqual([
    'z-bend',
    null,
    'z-bend',
    null,
    'z-bend',
    'a-parallel'
  ]);
  for (const column of [
    'point_index',
    'source_index',
    'source_id',
    'status',
    'edge_id',
    'edge_source_index',
    'edge_source_id'
  ]) {
    expect(gpuColumns[column]).toEqual(cpuColumns[column]);
  }
  expect(gpuColumns['status'][1]).toBe('unsnapped');
  expect(gpuColumns['fraction'][1]).toBeNull();
  expect(gpuColumns['distance'][1]).toBeNull();
  expect(JSON.parse(String(gpuColumns['geometry'][1])).coordinates).toEqual([null, 2]);

  const twin = computeDirectSnapTwin();
  const segmentEdges = ['0:0:0', '0:0:0', '1:0:0'];
  EXPECTED_SNAPS.forEach((expected, twinRow) => {
    const row = twinRow === 0 ? 0 : twinRow + 1;
    const coordinates = JSON.parse(String(gpuColumns['geometry'][row])).coordinates;
    expect(gpuColumns['edge_id'][row]).toBe(segmentEdges[twin.matchedEdges[twinRow]] ?? null);
    if (!expected) {
      expect(gpuColumns['status'][row]).toBe('unsnapped');
      expect(gpuColumns['fraction'][row]).toBeNull();
      expect(gpuColumns['distance'][row]).toBeNull();
      expect(coordinates).toEqual(SNAP_POINTS[twinRow]);
      return;
    }
    // Compare finite float32 results to within 0.000005 in this local frame.
    expect(gpuColumns['status'][row]).toBe('snapped');
    expect(gpuColumns['fraction'][row]).toBeCloseTo(expected.fraction, 5);
    expect(gpuColumns['distance'][row]).toBeCloseTo(twin.snapDistances[twinRow], 5);
    expect(coordinates[0]).toBeCloseTo(expected.position[0], 5);
    expect(coordinates[1]).toBeCloseTo(expected.position[1], 5);
  });

  // The same float32 radius would accept row 0 on the old GPU path in both calls.
  const below = await runCatalogOperationAsync(
    binding,
    {...parameters, maximumSnapDistance: 2 - 2 ** -25},
    inputs,
    {device}
  );
  expect(below.engine, below.fallbackReason).toBe('gpu');
  expect(gpuColumns['edge_id'][0]).toBe('0:0:0');
  expect(gpuColumns['distance'][0]).toBe(2);
  expect(below.tables[0].columns['status'][0]).toBe('unsnapped');
  expect(below.tables[0].columns['edge_id'][0]).toBeNull();
  expect(below.tables[0].columns['distance'][0]).toBeNull();
});

test('the GPU snap kernel writes the raw missing-edge, fraction and distance words', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const result = await withCatalogGpuSession(device, 'snap-sentinel-test', async session => {
    const edges = session.output('edges', 'uint32', 2);
    const fractions = session.output('fractions', 'float32', 2);
    const distances = session.output('distances', 'float32', 2);
    session.graph.add(
      new GPUNetworkSnapping({
        positions: session.input('points', Float32Array.of(3, 2, 3, -3), 'float32x2'),
        topology: {
          offsets: session.input('offsets', Uint32Array.of(0, 1, 1), 'uint32'),
          neighbors: session.input('neighbors', Uint32Array.of(1), 'uint32'),
          weights: session.input('weights', Float32Array.of(8), 'float32'),
          nodePositions: session.input('nodes', Float32Array.of(0, 0, 8, 0), 'float32x2')
        },
        maximumSnapDistance: session.input('limit', Float32Array.of(2), 'float32'),
        output: {
          snappedEdges: edges.view,
          snapFractions: fractions.view,
          snapDistances: distances.view
        }
      })
    );
    session.run();
    return {
      edges: await session.readUint32(edges),
      fractions: await session.readFloat32(fractions),
      distances: await session.readFloat32(distances)
    };
  });
  expect(result.edges).toEqual(Uint32Array.of(0, 0xffffffff));
  expect(result.fractions).toEqual(Float32Array.of(3 / 8, -1));
  expect(result.distances).toEqual(Float32Array.of(2, -1));
});

test('GPU snapping publishes the geographic midpoint at the antimeridian', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const result = await runCatalogOperationAsync(
    getCatalogBinding('network-snap-points')!,
    {coordinateSystem: 'EPSG:4326', maximumSnapDistance: 1},
    ANTIMERIDIAN_INPUTS,
    {device}
  );
  expect(result.engine, result.fallbackReason).toBe('gpu');
  const {columns} = result.tables[0];
  expect(columns['edge_source_id']).toEqual(['date-line']);
  expect(columns['fraction'][0]).toBeCloseTo(0.5, 6);
  expect(columns['distance'][0]).toBeCloseTo(0, 5);
  const [longitude, latitude] = JSON.parse(String(columns['geometry'][0])).coordinates;
  expect(Math.abs(longitude)).toBeCloseTo(180, 6);
  expect(latitude).toBeCloseTo(0, 6);
});

test('the GPU binding resolves on-road points at zero radius and coincident reversed roads', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const binding = getCatalogBinding('network-snap-points')!;
  for (const {maximumSnapDistance, includeReverse} of [
    {maximumSnapDistance: 0, includeReverse: false},
    {maximumSnapDistance: 0.5, includeReverse: true}
  ]) {
    const result = await runCatalogOperationAsync(
      binding,
      {coordinateSystem: 'planar', maximumSnapDistance},
      makeLength49SnapInputs(includeReverse),
      {device}
    );
    expect(result.engine, result.fallbackReason).toBe('gpu');
    expect(result.tables[0].columns['edge_id']).toEqual(['0:0:0']);
    expect(result.tables[0].columns['edge_source_id']).toEqual(['first-road']);
    expect(result.tables[0].columns['distance']).toEqual([0]);
    expect(result.tables[0].columns['geometry']).toEqual(['{"type":"Point","coordinates":[1,0]}']);
  }
});

test('CPU and GPU select the closer road when float32 packing creates an interior tie', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const lines: CatalogFeatureCollection = {
    type: 'FeatureCollection',
    features: [
      {
        id: 'lower-road',
        geometry: {
          type: 'LineString',
          coordinates: [
            [0, 500000],
            [100, 500000]
          ]
        }
      },
      {
        id: 'upper-road',
        geometry: {
          type: 'LineString',
          coordinates: [
            [0, 500020],
            [100, 500020]
          ]
        }
      }
    ]
  };
  const points: CatalogFeatureCollection = {
    type: 'FeatureCollection',
    features: [{id: 'fix', geometry: {type: 'Point', coordinates: [50, 500010.01]}}]
  };
  const binding = getCatalogBinding('network-snap-points')!;
  const parameters = {coordinateSystem: 'planar', snapTolerance: 0, maximumSnapDistance: 30};
  const gpu = await runCatalogOperationAsync(binding, parameters, {lines, points}, {device});
  const cpu = await runCatalogOperationAsync(binding, parameters, {lines, points}, {engine: 'cpu'});
  expect(gpu.engine, gpu.fallbackReason).toBe('gpu');
  expect(gpu.dispatchedContributors).toEqual(['GPUNetworkSnapping']);
  expect(cpu.engine).toBe('cpu-reference');
  // Float32 rounds the northing to 500010. On the original input the upper road is closer.
  for (const result of [gpu, cpu]) {
    const {columns} = result.tables[0];
    expect(columns['status']).toEqual(['snapped']);
    expect(columns['edge_id']).toEqual(['1:0:0']);
    expect(columns['edge_source_id']).toEqual(['upper-road']);
    expect(columns['distance'][0]).toBeCloseTo(9.99, 8);
  }
});
