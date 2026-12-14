// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, test, vi} from 'vitest';
import {parseMapFeatures} from '../src/map/features';
import {createLayer} from '../src/workspace/session';
import {networkSamples, networkTools} from '../src/workspace/processing/network';
import {runNetwork} from '../src/workspace/processing/network-analysis';
import {getToolDefaults} from '../src/workspace/processing/parameters';
import {processingTools, runTool} from '../src/workspace/processing/registry';

test('WebGPU street reachability returns the correct directed travel times and inclusive budget', async () => {
  const layers = networkSamples.map((dataset, index) => createLayer(dataset, String(index)));
  const layer = layers[0];
  const input = {
    layer,
    layers,
    rows: layer.features.map((_, index) => index),
    kind: layer.kind,
    signal: new AbortController().signal
  };
  const tool = networkTools.find(item => item.id === 'network-reachability')!;
  const values = {...getToolDefaults(tool, input), cost: 'field', budget: 1};
  const result = await tool.run({...input, values});
  function vertex(column: number, row: number) {
    return result.features.find(feature => {
      const {geometry} = feature;
      return (
        geometry.type === 'Point' &&
        geometry.coordinates[0] === -87.658 + column * 0.009 &&
        geometry.coordinates[1] === 41.865 + row * 0.006
      );
    })?.properties;
  }
  expect(vertex(1, 1)).toMatchObject({origin: true, travelMinutes: 0});
  expect(vertex(1, 2)).toMatchObject({withinBudget: true, travelMinutes: 1});
  // The street at column 1 goes north, so reaching the south neighbor takes a detour.
  expect(vertex(1, 0)).toMatchObject({withinBudget: false, travelMinutes: 4});
  expect(vertex(3, 1)).toMatchObject({withinBudget: false, travelMinutes: 3.5});
}, 30000);

test('WebGPU network budgets include decimal boundaries on the borrowed device', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Network budget regression requires WebGPU');
  const submit = vi.spyOn(device, 'submit');
  const destroy = vi.spyOn(device, 'destroy');
  try {
    const layer = createLayer(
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
          },
          {
            type: 'Feature',
            geometry: {
              type: 'LineString',
              coordinates: [
                [0.01, 0],
                [0.02, 0]
              ]
            },
            properties: {minutes: 0.2, closed: 0}
          },
          {
            type: 'Feature',
            geometry: {
              type: 'LineString',
              coordinates: [
                [1, 0],
                [1.01, 0]
              ]
            },
            properties: {minutes: 0.1, closed: 0}
          }
        ]
      },
      'street'
    );
    const start = createLayer({name: 'Start', features: parseMapFeatures('lon,lat\n0,0')}, 'start');
    const end = createLayer({name: 'End', features: parseMapFeatures('lon,lat\n0.01,0')}, 'end');
    const bandDemand = createLayer(
      {
        name: 'Band demand',
        features: parseMapFeatures('lon,lat,residents\n0.01,0,8\n0.02,0,12\n1,0,4')
      },
      'band-demand'
    );
    const input = {
      layer,
      layers: [layer, start, end, bandDemand],
      rows: [0, 1, 2],
      kind: layer.kind,
      signal: new AbortController().signal,
      device,
      engine: 'WebGPU' as const,
      values: {
        facilities: start.id,
        demand: end.id,
        cost: 'field',
        minutes: 'minutes',
        budget: 0.1,
        bands: '0.1',
        closure: 'closed',
        snap: 0
      }
    };
    const reachability = await runNetwork('reachability', input);
    expect(reachability.features.map(feature => feature.properties)).toContainEqual(
      expect.objectContaining({travelMinutes: Math.fround(0.1), withinBudget: true})
    );
    expect(submit).toHaveBeenCalled();
    const filter = processingTools.find(candidate => candidate.id === 'filter')!;
    const applyBudgetFilter = (dataset: typeof reachability) => {
      const selectedLayer = createLayer(dataset, 'budget-result');
      return runTool(filter, {
        layer: selectedLayer,
        layers: [selectedLayer],
        rows: selectedLayer.features.map((_, row) => row),
        kind: selectedLayer.kind,
        values: {field: 'travelMinutes', operator: 'atMost', value: '0.1'},
        engine: 'WebGPU',
        device,
        signal: input.signal
      });
    };
    const reachable = await applyBudgetFilter(reachability);
    expect(reachable.features).toEqual(
      reachability.features.filter(feature => feature.properties['withinBudget'])
    );
    submit.mockClear();
    const bands = await runNetwork('bands', {
      ...input,
      values: {...input.values, demand: bandDemand.id, weight: 'residents'}
    });
    expect(bands.source).toContain('GPUClassAssignment, GPUGroupStatistics');
    expect(bands.table).toEqual([{throughMinutes: 0.1, points: 1, demand: 8}]);
    expect(bands.summary).toEqual([
      {label: 'Outside bands', value: 1},
      {label: 'Disconnected', value: 1},
      {label: 'float32Fields', value: '["travelMinutes","bandDemand"]'}
    ]);
    expect(bands.features.map(feature => feature.properties['band'])).toEqual([
      '0–0.1',
      'Over 0.1',
      'Unreachable'
    ]);
    expect(submit).toHaveBeenCalled();
    expect((await applyBudgetFilter(bands)).features).toEqual(bands.features.slice(0, 1));
    submit.mockClear();
    const catchment = await runNetwork('catchment', input);
    expect(catchment.features[0].properties).toMatchObject({pointsReached: 1, reachableDemand: 1});
    expect(submit).toHaveBeenCalled();
    submit.mockClear();
    const closure = await runNetwork('disruption', input);
    expect(closure.features[0].properties).toMatchObject({
      cutOff: true,
      beforeAccess: 1,
      afterAccess: 0,
      accessLost: 1
    });
    expect(submit).toHaveBeenCalled();
    expect(destroy).not.toHaveBeenCalled();
  } finally {
    submit.mockRestore();
    destroy.mockRestore();
  }
}, 60000);
