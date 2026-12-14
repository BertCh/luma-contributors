// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {computeNetworkServiceAreasOnCPU} from '@luma-contributors/analysis/gpu-network';
import type {Device} from '@luma.gl/core/api';
import {expect, test, vi} from 'vitest';
import {parseMapFeatures} from '../src/map/features';
import {loadMapProject, saveMapProject} from '../src/workspace/project';
import {
  createLayer,
  DEFAULT_FILTERS,
  filterRows,
  loadLayers,
  saveLayers
} from '../src/workspace/session';
import {executeTool} from '../src/workspace/processing/execution';
import {networkSamples, networkTools} from '../src/workspace/processing/network';
import {createNetworkEngine, runNetwork} from '../src/workspace/processing/network-analysis';
import {getToolDefaults, getToolIssue} from '../src/workspace/processing/parameters';
import {getReportSummary} from '../src/workspace/processing/result-data';
import type {ToolValues} from '../src/workspace/processing/types';
import {vectorTools} from '../src/workspace/processing/vector';

vi.mock(import('@luma-contributors/analysis/gpu-network'), {spy: true});

const roads = createLayer(
  {
    name: 'Streets',
    features: [
      {
        type: 'Feature',
        geometry: {
          type: 'LineString',
          coordinates: [
            [0, 0],
            [0.01, 0],
            [0.02, 0]
          ]
        },
        properties: {minutes: 10, reverse: 20, closed: 1, oneWay: 1}
      },
      {
        type: 'Feature',
        geometry: {
          type: 'LineString',
          coordinates: [
            [0.02, 0],
            [0.03, 0]
          ]
        },
        properties: {minutes: 4, reverse: 3, closed: 0, oneWay: 0}
      }
    ]
  },
  'roads'
);
const facilities = createLayer(
  {
    name: 'Facilities',
    features: parseMapFeatures('lon,lat,name,capacity\n0.005,0,Park,50\n0.03,0,Museum,20')
  },
  'facilities'
);
const demand = createLayer(
  {
    name: 'Demand',
    features: parseMapFeatures('lon,lat,name,residents\n0.0075,0,A,100\n0.01,0,B,80\n0.02,0,C,30')
  },
  'demand'
);

function run(
  task: string,
  values: ToolValues = {},
  rows = [0, 1],
  signal = new AbortController().signal
) {
  const tool = networkTools.find(item => item.id === 'network-' + task)!;
  return tool.run({
    layer: roads,
    layers: [roads, facilities, demand],
    rows,
    kind: 'line',
    values: {
      facilities: 'facilities',
      demand: 'demand',
      cost: 'field',
      minutes: 'minutes',
      reverse: 'reverse',
      oneWay: 'oneWay',
      weight: 'residents',
      budget: 3,
      ...values
    },
    signal
  });
}

test('directed street routing splits feature costs over vertices and snapped sites', async () => {
  const route = await run('route', {snap: 0});
  expect(route.features[0].properties).toMatchObject({from: 'Park', to: 'A', travelMinutes: 1.25});
  expect(route.features[0].geometry).toMatchObject({
    type: 'LineString',
    coordinates: [
      [0.005, 0],
      [expect.closeTo(0.0075, 12), 0]
    ]
  });
  await expect(run('route', {origin: 2})).rejects.toThrow(/No directed route/);
  const reverse = await run('route', {origin: 2, oneWay: ''});
  expect(reverse.features[0].properties['travelMinutes']).toBeCloseTo(15.5);
  expect(roads.features[0].properties).not.toHaveProperty('travelMinutes');
});

test('nearest travels toward facilities, bands travel outward and catchments may overlap', async () => {
  const nearest = await run('nearest');
  expect(nearest.features.map(feature => feature.properties['travelMinutes'])).toEqual([
    10.25, 9, 4
  ]);
  expect(nearest.features[0].properties['facility']).toBe('Museum');
  const bands = await run('bands', {bands: '1.25, 3'});
  expect(bands.features.map(feature => feature.properties['bandMinutes'])).toEqual([1.25, 3, 3]);
  expect(bands.features[2].properties).toMatchObject({bandDemand: 110, bandCount: 2});
  expect(bands.table).toEqual([
    {throughMinutes: 1.25, points: 1, demand: 100},
    {throughMinutes: 3, points: 2, demand: 110}
  ]);
  const catchment = await run('catchment', {budget: 9});
  expect(catchment.features.map(feature => feature.properties['reachableDemand'])).toEqual([
    210, 30
  ]);
});

test('decimal network budgets include the float32 boundary in features and totals', async () => {
  const street = createLayer(
    {
      name: 'Street',
      features: [
        {
          type: 'Feature',
          geometry: {
            type: 'LineString',
            coordinates: [
              [0, 0],
              [0.01, 0]
            ]
          },
          properties: {minutes: 0.1, closed: 1}
        }
      ]
    },
    'street'
  );
  const start = createLayer(
    {name: 'Start', features: parseMapFeatures('lon,lat,capacity\n0,0,8')},
    'start'
  );
  const end = createLayer(
    {
      name: 'End',
      features: parseMapFeatures('lon,lat,residents\n0.01,0,12'),
      summary: [{label: 'float32Fields', value: '["residents"]'}]
    },
    'end'
  );
  const input = {
    layer: street,
    layers: [street, start, end],
    rows: [0],
    kind: street.kind,
    signal: new AbortController().signal,
    values: {
      facilities: start.id,
      demand: end.id,
      cost: 'field',
      minutes: 'minutes',
      weight: 'residents',
      opportunities: 'capacity',
      budget: 0.1,
      bands: '0.09, 0.1',
      closure: 'closed',
      snap: 0
    }
  };
  const bands = await runNetwork('bands', input);
  expect(bands.features[0].properties).toMatchObject({
    travelMinutes: Math.fround(0.1),
    bandMinutes: 0.1,
    bandCount: 1,
    bandDemand: 12
  });
  expect(bands.table).toEqual([
    {throughMinutes: 0.09, points: 0, demand: 0},
    {throughMinutes: 0.1, points: 1, demand: 12}
  ]);
  expect(bands.summary).toContainEqual({label: 'Outside bands', value: 0});
  const published = createLayer(bands, 'bands');
  const [restored] = loadMapProject(
    saveMapProject(
      {layers: [published], active: published.id, filters: DEFAULT_FILTERS, selected: null},
      {
        camera: {longitude: 0, latitude: 0, zoom: 3},
        basemap: 'None',
        showLabels: false,
        showGrid: false,
        comparison: '',
        split: 0.5
      }
    )
  ).layers;
  const filter = vectorTools.find(candidate => candidate.id === 'filter')!;
  const selected = await filter.run({
    layer: restored,
    layers: [restored],
    rows: [0],
    kind: restored.kind,
    values: {field: 'travelMinutes', operator: 'atMost', value: '0.1'},
    signal: input.signal
  });
  expect(selected.features).toEqual(restored.features);
  expect(selected.summary).toContainEqual({
    label: 'float32Fields',
    value: '["residents","travelMinutes"]'
  });
  const catchment = await runNetwork('catchment', input);
  expect(catchment.features[0].properties).toMatchObject({pointsReached: 1, reachableDemand: 12});
  const closure = await runNetwork('disruption', input);
  expect(closure.features[0].properties).toMatchObject({
    cutOff: true,
    beforeAccess: 8,
    afterAccess: 0,
    accessLost: 8
  });
  expect(closure.summary).toContainEqual({
    label: 'float32Fields',
    value: '["residents","travelMinutes","afterMinutes"]'
  });
  expect(getReportSummary(closure)).toEqual([
    {label: 'Cut off', value: 1},
    {label: 'Points losing access', value: 1},
    {label: 'Delayed trips', value: 0}
  ]);
});

test.each([
  ['nearest', 'demand'],
  ['catchment', 'facilities'],
  ['bands', 'demand'],
  ['disruption', 'demand']
] as const)('%s retains the mixed-precision lattice on copied %s', async (task, binding) => {
  const grid = createLayer(
    {
      name: 'Filled point grid',
      features: [0, 1, 2, 3].map(cell => ({
        type: 'Feature',
        id: cell,
        geometry: {
          type: 'Point',
          coordinates: [0.005 + 0.005 * (cell % 2), cell < 2 ? 0.001 : 0]
        },
        properties: {Filled: cell === 0 ? 0.7 : Math.fround(0.7)}
      })),
      summary: [
        {
          label: 'grid',
          value: JSON.stringify({
            width: 2,
            height: 2,
            spacing: [0.005, 0.001],
            firstCenter: [0.005, 0.001],
            float32Cells: {Filled: [1, 3]}
          })
        }
      ]
    },
    'filled-grid'
  );
  const result = await runNetwork(task, {
    layer: roads,
    layers: [roads, facilities, demand, grid],
    kind: roads.kind,
    rows: [0, 1],
    values: {
      facilities: facilities.id,
      demand: demand.id,
      [binding]: grid.id,
      cost: 'field',
      minutes: 'minutes',
      closure: 'closed',
      budget: 9
    },
    signal: new AbortController().signal
  });
  const [reopened] = loadLayers(saveLayers([createLayer(result, 'network-result')]));
  expect(reopened.summary).toContainEqual(grid.summary?.find(item => item.label === 'grid'));
  expect(
    filterRows(reopened, {
      attributes: {match: 'all', rules: [{field: 'Filled', operator: 'atLeast', value: 0.7}]}
    })
  ).toEqual([0, 1, 2, 3]);
});

test('WebGPU reachability checks the snapped output before creating a GPU session', async () => {
  const session = await import('../src/network/gpu');
  const setupError = new Error('Reached WebGPU session setup');
  const create = vi
    .spyOn(session, 'createNetworkReachabilitySession')
    .mockRejectedValue(setupError);
  const input = {
    layer: roads,
    layers: [roads, facilities],
    rows: [0, 1],
    kind: roads.kind,
    values: {facilities: facilities.id, cost: 'field', minutes: 'minutes'},
    signal: new AbortController().signal,
    device: {} as Device
  };
  // Snapping the origin adds a fifth node to the four street vertices.
  try {
    await expect(runNetwork('reachability', {...input, outputLimits: {rows: 4}})).rejects.toThrow(
      /4-row output budget/
    );
    await expect(runNetwork('reachability', {...input, outputLimits: {cells: 44}})).rejects.toThrow(
      /44-cell output budget/
    );
    expect(create).not.toHaveBeenCalled();
    await expect(
      runNetwork('reachability', {...input, outputLimits: {rows: 5, cells: 45}})
    ).rejects.toBe(setupError);
    expect(create).toHaveBeenCalledOnce();
  } finally {
    create.mockRestore();
  }
});

test('network services reject partial tie labels on a long zero-cost chain', async () => {
  const coordinates = Array.from({length: 1800}, (_, index) => [index / 10000, 0]);
  const street = createLayer(
    {
      name: 'Zero-cost chain',
      features: [
        {
          type: 'Feature',
          geometry: {type: 'LineString', coordinates},
          properties: {minutes: 0, closed: 1}
        }
      ]
    },
    'chain'
  );
  const starts = createLayer(
    {
      name: 'Start points',
      features: coordinates.map(position => ({
        type: 'Feature',
        geometry: {type: 'Point', coordinates: position},
        properties: {}
      }))
    },
    'starts'
  );
  const end = createLayer({name: 'End', features: parseMapFeatures('lon,lat\n0.1799,0')}, 'end');
  const input = {
    layer: street,
    layers: [street, starts, end],
    rows: [0],
    kind: street.kind,
    signal: new AbortController().signal,
    values: {facilities: starts.id, demand: end.id, cost: 'field', minutes: 'minutes', snap: 0}
  };
  await expect(runNetwork('nearest', input)).rejects.toThrow(/label propagation limit/);
  await expect(runNetwork('bands', input)).rejects.toThrow(/label propagation limit/);
  const singleStart = createLayer(
    {name: 'Single start', features: starts.features.slice(0, 1)},
    starts.id
  );
  const nearest = await runNetwork('nearest', {...input, layers: [street, singleStart, end]});
  expect(nearest.features[0].properties).toMatchObject({facilityRow: 1, travelMinutes: 0});
  const serviceAreas = vi.mocked(computeNetworkServiceAreasOnCPU);
  expect(serviceAreas).toHaveBeenCalled();
  serviceAreas.mockClear();
  await expect(
    runNetwork('disruption', {...input, values: {...input.values, closure: 'closed'}})
  ).rejects.toThrow(/exceed 5 million/);
  expect(serviceAreas).not.toHaveBeenCalled();
});

test('weighted engines reuse the column check and preserve CPU fallback for tiny weights', async () => {
  const reads = vi.fn();
  const weights = new Proxy([1, 2, 1e-45], {
    get(column, property, receiver) {
      if (property === '0' || property === '1' || property === '2') reads();
      return Reflect.get(column, property, receiver);
    }
  });
  const weightedDemand = {...demand, columns: [{key: 'residents', values: weights}]};
  const catchment = networkTools.find(tool => tool.id === 'network-catchment')!;
  const gpu = createNetworkEngine('catchment', ['GPUNetworkAccessibility']);
  const tool = {
    ...catchment,
    engine: 'WebGPU' as const,
    engines: {CPU: {run: catchment.run}, WebGPU: gpu}
  };
  const input = {
    layer: roads,
    layers: [roads, facilities, weightedDemand],
    rows: [0, 1],
    kind: roads.kind,
    values: {
      facilities: facilities.id,
      demand: demand.id,
      cost: 'field',
      minutes: 'minutes',
      reverse: 'reverse',
      oneWay: 'oneWay',
      snap: 250,
      weight: 'residents',
      budget: 9
    },
    signal: new AbortController().signal
  };
  expect(gpu.supports?.(input)).toBe(false);
  expect(gpu.supports?.(input)).toBe(false);
  expect(reads).toHaveBeenCalledTimes(3);
  await expect(executeTool(tool, {...input, engine: 'WebGPU'})).rejects.toThrow(/on WebGPU/);
  await expect(gpu.run(input)).rejects.toThrow(/Use the CPU engine/);
  expect(reads).toHaveBeenCalledTimes(3);
  const result = await executeTool(tool, input);
  expect(result.features[0].properties).toMatchObject({reachableDemand: 3, pointsReached: 3});
  expect(result.summary).toContainEqual({label: 'Engine', value: 'CPU'});
  // Only the four reachable demand visits read weights during CPU execution.
  expect(reads).toHaveBeenCalledTimes(7);
});

test('closures preserve disconnected demand and distinguish budget loss from route loss', async () => {
  const result = await run('disruption', {
    closure: 'closed',
    opportunities: 'capacity',
    budget: 12
  });
  expect(result.features[0].properties).toMatchObject({
    travelMinutes: 10.25,
    beforeAccess: 20,
    afterAccess: 0,
    cutOff: true,
    afterMinutes: null,
    delayMinutes: null
  });
  expect(result.features[2].properties).toMatchObject({
    travelMinutes: 4,
    beforeAccess: 20,
    afterAccess: 20,
    cutOff: false,
    afterMinutes: 4,
    delayMinutes: 0
  });
  const changed = await run('disruption', {closure: 'closed', budget: 16, oneWay: ''});
  expect(changed.features[2].properties).toMatchObject({cutOff: false, accessLost: 1});
});

test('invalid fields, off-network points, invalid bands and cancellation fail before publication', async () => {
  await expect(run('route', {minutes: 'missing'})).rejects.toThrow(/Invalid travel time/);
  // An unrelated facility outside the filtered streets does not invalidate a single route.
  const route = await run('route', {}, [0]);
  expect(route.features[0].properties['travelMinutes']).toBe(1.25);
  await expect(run('nearest', {}, [0])).rejects.toThrow(/outside the snap distance/);
  await expect(run('bands', {bands: '5, 2'})).rejects.toThrow(/increasing/);
  const controller = new AbortController();
  controller.abort();
  await expect(run('route', {}, [0, 1], controller.signal)).rejects.toMatchObject({
    name: 'AbortError'
  });
  const junctions = await run('junctions', {}, [0]);
  expect(junctions.features.map(feature => feature.properties['degree'])).toEqual([1, 2, 1]);
  expect(junctions.features[2].properties['outgoing']).toBe(0);
});

test('the synthetic bridge scenario runs every CPU tool with the form defaults', async () => {
  const layers = networkSamples.map((dataset, index) => createLayer(dataset, String(index)));
  const layer = layers[0];
  const input = {
    layer,
    layers,
    kind: layer.kind,
    rows: layer.features.map((_, index) => index),
    signal: new AbortController().signal
  };
  for (const tool of networkTools.filter(item => item.engine === 'CPU')) {
    const values = getToolDefaults(tool, input);
    expect(getToolIssue(tool, input, values)).toBeUndefined();
    const data = await tool.run({...input, values});
    expect(createLayer(data, 'result').count).toBeGreaterThan(0);
    if (tool.id === 'network-disruption')
      expect(data.features.some(feature => Number(feature.properties['accessLost']) > 0)).toBe(
        true
      );
  }
});
