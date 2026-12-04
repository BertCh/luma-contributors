// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as networkAnalysis from '@luma-contributors/analysis/gpu-network';
import {beforeEach, expect, test, vi, type MockInstance} from 'vitest';
import {createNullWebGPUDevice} from '../../analysis/test/utils/gpu-contributor-test-utils';
import {
  getCatalogBinding,
  runCatalogOperation,
  runCatalogOperationAsync
} from '../src/analysis/catalog-bindings';
import * as gpuSessions from '../src/analysis/catalog-gpu-session';
import type {CatalogFeatureCollection} from '../src/analysis/catalog-geojson';
import {snapCatalogPoints, snapCatalogPointsOnCpu} from '../src/analysis/catalog-gpu-snapping';
import * as catalogNetwork from '../src/analysis/catalog-network';
import {
  computeDirectSnapTwin,
  EXPECTED_SNAPS,
  LENGTH_49_FIRST_FIX,
  LENGTH_49_ROAD,
  makeLength49SnapInputs,
  makeSnapInputs,
  SNAP_DISTANCE,
  SNAP_LINES,
  SNAP_NETWORK_PARAMETERS,
  SNAP_POINTS
} from './catalog-snapping-twins.test-utils';

let twin: MockInstance<typeof networkAnalysis.computeMapMatchingOnCPU>;
beforeEach(() => {
  // Observe the live export even when a previous spec has already loaded the catalog bindings.
  twin = vi.spyOn(networkAnalysis, 'computeMapMatchingOnCPU');
  return () => {
    twin.mockRestore();
  };
});

test('CPU snapping decodes the same winners as the direct twin and the Kepler reference', async () => {
  const graph = catalogNetwork.buildNetworkGraph(SNAP_LINES, SNAP_NETWORK_PARAMETERS, 2);
  const twin = computeDirectSnapTwin();
  expect(Array.from(twin.matchedEdges)).toEqual([0, 1, 0xffffffff, 0, 2]);
  expect(twin.matchedFractions).toEqual(Float32Array.of(3 / 8, 1 / 2, -1, 3 / 4, 4 / 6));
  expect(twin.snapDistances).toEqual(Float32Array.of(2, 2, -1, 2, 0));
  expect(twin.breaks).toEqual(new Uint32Array(5));
  const reference = SNAP_POINTS.map(point =>
    catalogNetwork.snapPointToNetwork(graph, point, SNAP_DISTANCE)
  );
  const result = await snapCatalogPoints(undefined, graph, SNAP_POINTS, SNAP_DISTANCE);
  expect(result).toEqual({
    engine: 'cpu-reference',
    fallbackReason: 'no GPU device',
    snapped: EXPECTED_SNAPS
  });
  expect(result.snapped).toEqual(reference);
});

test('the CPU path keeps the inclusive host radius and float64 inputs around rounding ties', () => {
  const graph = catalogNetwork.buildNetworkGraph(SNAP_LINES, SNAP_NETWORK_PARAMETERS, 2);
  expect(snapCatalogPointsOnCpu(graph, [[-1, -1]], Math.SQRT2)).toEqual([
    {edge: 0, fraction: 0, distance: Math.SQRT2, position: [0, 0]}
  ]);
  expect(snapCatalogPointsOnCpu(graph, [[-1, -1]], Math.SQRT2 - Number.EPSILON)).toEqual([null]);
  expect(
    snapCatalogPointsOnCpu(
      graph,
      [
        [4, 0],
        [4, 2 ** -149]
      ],
      0
    )
  ).toEqual([{edge: 0, fraction: 4 / 14, distance: 0, position: [4, 0]}, null]);
  // Rounding the second query to float32 would make it a tie and pick the bend.
  expect(
    snapCatalogPointsOnCpu(
      graph,
      [
        [3, 2],
        [3, 2 + 2 ** -30]
      ],
      SNAP_DISTANCE
    )
  ).toEqual([
    EXPECTED_SNAPS[0],
    {edge: 1, fraction: 1 / 2, distance: 2 - 2 ** -30, position: [3, 4]}
  ]);
  // Rounding the network instead would erase this closer segment.
  const height = 4 - 2 ** -30;
  const lossyGraph = catalogNetwork.buildNetworkGraph(
    {
      ...SNAP_LINES,
      features: [
        SNAP_LINES.features[0],
        {
          id: 'closer',
          geometry: {
            type: 'LineString',
            coordinates: [
              [0, height],
              [6, height]
            ]
          }
        }
      ]
    },
    SNAP_NETWORK_PARAMETERS,
    2
  );
  expect(snapCatalogPointsOnCpu(lossyGraph, [[3, 2]], SNAP_DISTANCE)).toEqual([
    {edge: 1, fraction: 1 / 2, distance: height - 2, position: [3, height]}
  ]);
});

test('the catalog CPU binding preserves multipart rows, caller identities and missing values', async () => {
  const binding = getCatalogBinding('network-snap-points')!;
  const inputs = makeSnapInputs(true);
  const parameters = {coordinateSystem: 'planar', maximumSnapDistance: SNAP_DISTANCE};
  const direct = runCatalogOperation(binding, parameters, inputs);
  expect(twin).toHaveBeenCalledTimes(1);
  expect(twin.mock.calls[0][0].positions).toEqual(Float32Array.of(3, 2, 10, 3, 3, -3, 6, 2, 4, 4));
  const automatic = await runCatalogOperationAsync(binding, parameters, inputs);
  expect(twin).toHaveBeenCalledTimes(2);
  expect(automatic).toEqual({...direct, fallbackReason: 'No GPU device supplied'});
  expect(automatic.engine).toBe('cpu-reference');
  expect(automatic.dispatchedContributors).toEqual([]);
  const table = direct.tables[0];
  expect(table.rowCount).toBe(6);
  expect(table.geometryColumn).toBe('geometry');
  expect(table.columns).toEqual({
    point_index: [0, 1, 2, 3, 4, 5],
    source_index: [0, 0, 0, 1, 2, 3],
    source_id: ['multipoint', 'multipoint', 'multipoint', '19', 'corner-tie', 'parallel'],
    status: ['snapped', 'unsnapped', 'snapped', 'unsnapped', 'snapped', 'snapped'],
    edge_id: ['0:0:0', null, '0:0:0', null, '0:0:0', '1:0:0'],
    edge_source_index: [0, null, 0, null, 0, 1],
    edge_source_id: ['z-bend', null, 'z-bend', null, 'z-bend', 'a-parallel'],
    fraction: [3 / 14, null, 11 / 14, null, 6 / 14, 4 / 6],
    distance: [2, null, 2, null, 2, 0],
    geometry: [
      [3, 0],
      [null, 2],
      [8, 3],
      [3, -3],
      [6, 0],
      [4, 4]
    ].map(coordinates => JSON.stringify({type: 'Point', coordinates}))
  });
  expect(direct.summary).toEqual({pointCount: 6, snappedCount: 4, edgeCount: 2});
  expect(
    direct.diagnostics.find(diagnostic => diagnostic.code === 'point-not-snapped')?.count
  ).toBe(2);
});

test('a GPU failure at the public binding uses the twin and preserves caller rows', async () => {
  const device = createNullWebGPUDevice();
  const failure = vi
    .spyOn(gpuSessions, 'withCatalogGpuSession')
    .mockRejectedValueOnce(new Error('simulated snapping failure'));
  try {
    const result = await runCatalogOperationAsync(
      getCatalogBinding('network-snap-points')!,
      {coordinateSystem: 'planar', maximumSnapDistance: SNAP_DISTANCE},
      makeSnapInputs(true),
      {device}
    );
    expect(failure).toHaveBeenCalledTimes(1);
    expect(twin).toHaveBeenCalledTimes(1);
    expect(result.engine).toBe('cpu-reference');
    expect(result.fallbackReason).toBe('simulated snapping failure');
    expect(result.dispatchedContributors).toEqual([]);
    expect(result.diagnostics).toContainEqual(
      expect.objectContaining({
        code: 'gpu-fallback',
        severity: 'warning',
        message: expect.stringContaining('simulated snapping failure')
      })
    );
    const {columns} = result.tables[0];
    expect(columns['point_index']).toEqual([0, 1, 2, 3, 4, 5]);
    expect(columns['source_id']).toEqual([
      'multipoint',
      'multipoint',
      'multipoint',
      '19',
      'corner-tie',
      'parallel'
    ]);
    expect(columns['edge_source_id']).toEqual([
      'z-bend',
      null,
      'z-bend',
      null,
      'z-bend',
      'a-parallel'
    ]);
  } finally {
    failure.mockRestore();
    device.destroy();
  }
});

test.each([
  {maximumSnapDistance: 0, includeReverse: false},
  {maximumSnapDistance: 0.5, includeReverse: true}
])('a point on a length-49 road selects the first road at radius $maximumSnapDistance', ({
  maximumSnapDistance,
  includeReverse
}) => {
  const result = runCatalogOperation(
    getCatalogBinding('network-snap-points')!,
    {coordinateSystem: 'planar', maximumSnapDistance},
    makeLength49SnapInputs(includeReverse)
  );
  const {columns} = result.tables[0];
  expect(columns['edge_id']).toEqual(['0:0:0']);
  expect(columns['edge_source_id']).toEqual(['first-road']);
  expect(columns['distance']).toEqual([0]);
  expect(columns['geometry']).toEqual(['{"type":"Point","coordinates":[1,0]}']);
});

test('zero-radius snapping distinguishes a diagonal from a point one float64 step away', () => {
  const graph = catalogNetwork.buildNetworkGraph(
    {
      type: 'FeatureCollection',
      features: [
        {
          geometry: {
            type: 'LineString',
            coordinates: [
              [0, 0],
              [1, 1]
            ]
          }
        }
      ]
    },
    SNAP_NETWORK_PARAMETERS,
    1
  );
  expect(
    snapCatalogPointsOnCpu(
      graph,
      [
        [0.5, 0.5],
        [0.5, 0.5 + 2 ** -53]
      ],
      0
    )
  ).toEqual([{edge: 0, fraction: 0.5, distance: 0, position: [0.5, 0.5]}, null]);
});

test.each([
  {name: 'antimeridian', start: [179, 0], end: [-179, 0], midpoint: [180, 0], radius: 1},
  {name: 'latitude 60', start: [-5, 60], end: [5, 60], midpoint: [0, 60], radius: 20_000}
])('the published snap matches the start of a route at $name', ({
  name,
  start,
  end,
  midpoint,
  radius
}) => {
  const lines: CatalogFeatureCollection = {
    type: 'FeatureCollection',
    features: [{id: 'road', geometry: {type: 'LineString', coordinates: [start, end]}}]
  };
  const origin: CatalogFeatureCollection = {
    type: 'FeatureCollection',
    features: [{id: 'midpoint', geometry: {type: 'Point', coordinates: midpoint}}]
  };
  const destinations: CatalogFeatureCollection = {
    type: 'FeatureCollection',
    features: [{id: 'end', geometry: {type: 'Point', coordinates: end}}]
  };
  const parameters = {coordinateSystem: 'EPSG:4326', snapTolerance: 0, maximumSnapDistance: radius};
  const snap = runCatalogOperation(getCatalogBinding('network-snap-points')!, parameters, {
    lines,
    points: origin
  });
  const route = runCatalogOperation(getCatalogBinding('network-shortest-path')!, parameters, {
    lines,
    origin,
    destinations
  });
  const snapColumns = snap.tables[0].columns;
  const routeColumns = route.tables[0].columns;
  expect(snapColumns['edge_source_id']).toEqual(['road']);
  expect(snapColumns['fraction'][0]).toBeCloseTo(0.5, 8);
  if (name === 'antimeridian') expect(snapColumns['distance'][0]).toBeCloseTo(0, 5);
  else expect(snapColumns['distance'][0]).toBeGreaterThan(0);
  expect(routeColumns['status']).toEqual(['ok']);
  const snappedPosition = JSON.parse(String(snapColumns['geometry'][0])).coordinates;
  const routePositions = JSON.parse(String(routeColumns['geometry'][0])).coordinates;
  expect(routePositions[0]).toEqual(snappedPosition);
  expect(routePositions[routePositions.length - 1]).toEqual(end);
  // A source midpoint has linear latitude, and a longitude of ±180 at the dateline.
  expect(Math.abs(snappedPosition[0])).toBeCloseTo(midpoint[0], 6);
  expect(snappedPosition[1]).toBeCloseTo(midpoint[1], 6);
});

test('an empty network reports no GPU contributor or search', async () => {
  const device = createNullWebGPUDevice();
  const session = vi.spyOn(gpuSessions, 'withCatalogGpuSession');
  try {
    const output = await runCatalogOperationAsync(
      getCatalogBinding('network-snap-points')!,
      {coordinateSystem: 'planar', maximumSnapDistance: 0},
      {
        lines: {
          type: 'FeatureCollection',
          features: [
            {
              geometry: {
                type: 'LineString',
                coordinates: [
                  [0, 0],
                  [0, 0]
                ]
              }
            }
          ]
        },
        points: {type: 'FeatureCollection', features: [LENGTH_49_FIRST_FIX]}
      },
      {device}
    );
    expect(session).not.toHaveBeenCalled();
    expect(output.tables[0].columns['status']).toEqual(['unsnapped']);
    expect(output.dispatchedContributors).toEqual([]);
    expect(output.summary['snap_search']).toBeUndefined();
  } finally {
    session.mockRestore();
    device.destroy();
  }
});

test('flow and cost bindings batch valid snaps with stable caller row mapping', () => {
  const lines: CatalogFeatureCollection = {type: 'FeatureCollection', features: [LENGTH_49_ROAD]};
  const origins: CatalogFeatureCollection = {
    type: 'FeatureCollection',
    features: [
      LENGTH_49_FIRST_FIX,
      {id: 'missing-fix', geometry: null},
      {id: 'last-fix', geometry: {type: 'Point', coordinates: [5, 0]}}
    ]
  };
  const destinations: CatalogFeatureCollection = {
    type: 'FeatureCollection',
    features: [
      {id: 'first-end', geometry: {type: 'Point', coordinates: [15, 0]}},
      {id: 'middle-end', geometry: {type: 'Point', coordinates: [35, 0]}},
      {id: 'last-end', geometry: {type: 'Point', coordinates: [25, 0]}}
    ]
  };
  const parameters = {coordinateSystem: 'planar', maximumSnapDistance: 0};

  const flow = runCatalogOperation(getCatalogBinding('network-flow-aggregation')!, parameters, {
    lines,
    origins,
    destinations
  });
  expect(twin).toHaveBeenCalledTimes(1);
  expect(twin.mock.calls[0][0].positions).toEqual(Float32Array.of(1, 0, 15, 0, 5, 0, 25, 0));
  const flowPairs = flow.tables[1].columns;
  expect(flowPairs['pair_index']).toEqual([0, 1, 2]);
  expect(flowPairs['origin_id']).toEqual(['first-fix', 'missing-fix', 'last-fix']);
  expect(flowPairs['destination_id']).toEqual(['first-end', 'middle-end', 'last-end']);
  expect(flowPairs['status']).toEqual(['ok', 'invalid-pair', 'ok']);
  expect(flowPairs['cost'][0]).toBeCloseTo(14, 10);
  expect(flowPairs['cost'][2]).toBeCloseTo(20, 10);
  expect(flow.tables[0].columns['source_id']).toEqual(['first-road']);

  twin.mockClear();
  const costs = runCatalogOperation(getCatalogBinding('network-cost-matrix')!, parameters, {
    lines,
    origins,
    destinations
  });
  expect(twin).toHaveBeenCalledTimes(1);
  expect(twin.mock.calls[0][0].positions).toEqual(Float32Array.of(1, 0, 5, 0, 15, 0, 35, 0, 25, 0));
  const costPairs = costs.tables[0].columns;
  expect(costPairs['pair_id']).toEqual(['0:0', '0:1', '0:2', '1:0', '1:1', '1:2']);
  expect(costPairs['origin_source_id']).toEqual([
    'first-fix',
    'first-fix',
    'first-fix',
    'last-fix',
    'last-fix',
    'last-fix'
  ]);
  expect(costPairs['destination_source_id']).toEqual([
    'first-end',
    'middle-end',
    'last-end',
    'first-end',
    'middle-end',
    'last-end'
  ]);
  expect(costPairs['status']).toEqual(Array(6).fill('ok'));
  [14, 34, 24, 10, 30, 20].forEach((cost, row) => {
    expect(costPairs['total_cost'][row]).toBeCloseTo(cost, 10);
  });
});

test.each([
  [-1, 'must be at least 0'],
  [1_000_001, 'must be at most 1000000'],
  [Infinity, 'must be a finite number']
])('the catalog refuses maximumSnapDistance %s before snapping', (maximumSnapDistance, message) => {
  const binding = getCatalogBinding('network-snap-points')!;
  expect(() =>
    runCatalogOperation(
      binding,
      {coordinateSystem: 'planar', maximumSnapDistance},
      makeSnapInputs(false)
    )
  ).toThrow(`network-snap-points: maximumSnapDistance ${message}`);
});
