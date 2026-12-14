// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {latLngToCell} from 'h3-js';
import {test, expect, vi} from 'vitest';
import {parseMapFeatures} from '../src/map/features';
import {
  createLayer,
  filterRows,
  getInputKind,
  loadLayers,
  saveLayers,
  type MapLayer
} from '../src/workspace/session';
import {projectWorkerInput, restoreWorkerInput} from '../src/workspace/processing/cpu/worker-input';
import {motionTools, motionSamples} from '../src/workspace/processing/motion';
import {packReturns} from '../src/workspace/processing/motion-cloud';
import {resolveTimeColumn} from '../src/workspace/processing/motion-time';
import {getToolDefaults, getToolIssue} from '../src/workspace/processing/parameters';
import {processingTools, runTool} from '../src/workspace/processing/registry';
import type {ToolEngine, ToolRun, ToolValues} from '../src/workspace/processing/types';

const [fleet, zones, canopy] = motionSamples.map(dataset => createLayer(dataset, dataset.name));

function settings(layer: MapLayer, rows = layer.features.map((_, index) => index), target = zones) {
  return {layer, rows, kind: getInputKind(layer, rows), layers: [layer, target]};
}

async function run(id: string, input = settings(fleet), changes: ToolValues = {}) {
  const tool = motionTools.find(tool => tool.id === id)!;
  const values = {...getToolDefaults(tool, input), ...changes};
  const issue = getToolIssue(tool, input, values);
  if (issue) throw new Error(issue);
  const progress: number[] = [];
  const dataset = await tool.run({
    ...input,
    values,
    signal: new AbortController().signal,
    progress: fraction => progress.push(fraction)
  });
  expect(progress.length).toBeGreaterThan(0);
  expect(
    progress.every(
      (item, index) => item >= 0 && item <= 1 && (!index || item >= progress[index - 1])
    )
  ).toBe(true);
  createLayer(dataset, 'result');
  return dataset.features;
}

function importTable(data: string) {
  return createLayer(
    {name: 'Observations', features: parseMapFeatures('lon,lat,Track,Time\n' + data)},
    'points'
  );
}

test('Harbor example exposes a displaced fix, a time gap and two stops per track', async () => {
  const quality = await run('track-quality');
  expect(quality.map(item => item.properties['qualityFlags']).filter(Boolean)).toEqual([4, 8]);
  expect(quality[16].properties).toMatchObject({
    quality: 'Excess speed',
    trackFlagged: 1,
    trackObservations: 40
  });
  expect(quality[17].properties['needsReview']).toBe(0);
  const arrivals = await run('track-quality', settings(fleet), {mode: 'step'});
  expect(arrivals[17].properties['needsReview']).toBe(1);
  expect(fleet.features[17].properties).not.toHaveProperty('needsReview');
  expect(await run('track-paths')).toHaveLength(7);
  const stops = await run('track-stops');
  expect(stops).toHaveLength(12);
  expect(stops[0].properties).toMatchObject({dwellMinutes: 9, observations: 10});
  expect(stops[1].properties).toMatchObject({dwellMinutes: 11, observations: 12});
  const summary = await run('fleet-dwell');
  for (const zone of summary)
    expect(zone.properties).toMatchObject({
      visits: 6,
      tracks: 6,
      dwellMinutes: 60,
      meanMinutes: 10
    });
});

test('selection keeps source row order and ties in time break paths', async () => {
  const source = importTable('0,0,01,1\n1,0,1,1\n0,0,01,1\n0.001,0,01,11\n0,0,1,42');
  const points = await run('track-quality', settings(source, [3, 1, 2, 0]));
  expect(points.map(item => item.properties['Track'])).toEqual(['01', '1', '01', '01']);
  expect(points[1].properties).toMatchObject({trackObservations: 1, stepSeconds: null});
  expect(points[3].properties).toMatchObject({qualityFlags: 2, speedMetersPerSecond: null});
  const paths = await run('track-paths', settings(source, [0, 2, 3]));
  expect(paths).toHaveLength(1);
  expect(paths[0].properties).toMatchObject({observations: 2, seconds: 10});
  expect(paths[0].properties['meters']).toBeCloseTo(111.195, 3);
});

test('zone assignment uses the first polygon, accounts for unassigned stops and supports empty summaries', async () => {
  const duplicate = createLayer(
    {name: 'Two', features: [zones.features[0], zones.features[0]]},
    'duplicates'
  );
  const input = settings(
    fleet,
    fleet.features.slice(0, 40).map((_, index) => index),
    duplicate
  );
  const summary = await run('fleet-dwell', input);
  expect(summary[0].properties).toMatchObject({visits: 1, dwellMinutes: 9});
  expect(summary[1].properties).toMatchObject({visits: 0, meanMinutes: null});
  const empty = await run('fleet-dwell', input, {minutes: 300});
  expect(empty[0].properties['visits']).toBe(0);
});

test('date line paths split at the seam, interpolation uses the shortest longitude span and never bridges a gap', async () => {
  const input = settings(importTable('179,0,A,0\n-179,1,A,60000\n-160,0,A,4000000'));
  const [path] = await run('track-paths', input, {unit: 'milliseconds'});
  expect(path.geometry).toEqual({
    type: 'MultiLineString',
    coordinates: [
      [
        [179, 0],
        [180, 0.5]
      ],
      [
        [-180, 0.5],
        [-179, 1]
      ]
    ]
  });
  const points = await run('track-resample', input, {unit: 'milliseconds'});
  expect(points).toHaveLength(3);
  expect(points[1].geometry).toEqual({type: 'Point', coordinates: [180, 0.5]});
  expect(points[1].properties).toMatchObject({
    interpolated: true,
    time: '1970-01-01T00:00:30.000Z'
  });
  const [stop] = await run('track-stops', input, {unit: 'milliseconds', slow: 5000, minutes: 1});
  expect(stop.geometry).toEqual({type: 'Point', coordinates: [180, 0.5]});
});

test('incomplete timestamps, too many samples and cancellation prevent publication', async () => {
  await expect(run('track-quality', settings(importTable('0,0,A,0\n0,0,A,')))).rejects.toThrow(
    'Invalid timestamp'
  );
  await expect(
    run('track-resample', settings(importTable('0,0,A,0\n0,0,A,200000')), {gap: 5000, interval: 1})
  ).rejects.toThrow('100,000');
  const input = settings(fleet);
  const tool = motionTools.find(item => item.id === 'track-quality')!;
  const controller = new AbortController();
  await expect(
    tool.run({
      ...input,
      values: getToolDefaults(tool, input),
      signal: controller.signal,
      progress: () => controller.abort()
    })
  ).rejects.toMatchObject({name: 'AbortError'});
});

test('projected CPU resampling enforces the remaining row, cell and memory budgets', async () => {
  const layer = importTable('0,0,A,0\n0.000001,0,A,60\n0,0,excluded,0\n0,0,B,0\n0.000002,0,B,60');
  const tool = motionTools.find(candidate => candidate.id === 'track-resample')!;
  const input = settings(layer, [0, 1, 3, 4]);
  const values = getToolDefaults(tool, input, {interval: 30});
  const signal = new AbortController().signal;
  function runProjected(outputLimits: ToolRun['outputLimits']) {
    const projected = projectWorkerInput(tool, {...input, values, signal, outputLimits});
    expect(projected.projected).toBe(true);
    const restored = restoreWorkerInput(structuredClone(projected));
    expect(restored.outputLimits).toEqual(outputLimits);
    return tool.run({...restored, signal});
  }
  await expect(runProjected({rows: 5})).rejects.toThrow(/5-row output budget/);
  await expect(runProjected({cells: 65})).rejects.toThrow(/65-cell output budget/);
  await expect(runProjected({estimatedBytes: 1439})).rejects.toThrow(/output memory budget/);
  const samples = await runProjected({rows: 6, cells: 66, estimatedBytes: 1440});
  expect(samples.features.map(feature => feature.properties['elapsedSeconds'])).toEqual([
    0, 30, 60, 0, 30, 60
  ]);
});

test('H3 flow balances preserve self and distant amounts, shared edges merge both directions, invalid IDs stay visible', async () => {
  const first = '892a30661d7ffff';
  const second = '892a30661d3ffff';
  const distant = '892a306618bffff';
  const data = [
    [first, second, 4],
    [second, first, 1],
    [first, first, 3],
    [second, distant, 6],
    [first + '0', second, 8],
    [first, second, -4],
    [Number.parseInt(first, 16), second, 1]
  ];
  const layer = createLayer(
    {
      name: 'Flows',
      features: data.map(([Origin, Destination, Flow]) => ({
        type: 'Feature',
        geometry: {type: 'Point', coordinates: [0, 0]},
        properties: {Origin, Destination, Flow}
      }))
    },
    'flows'
  );
  const cells = await run('cell-flow-topology', settings(layer));
  expect(cells).toHaveLength(3);
  expect(cells[0].properties).toMatchObject({cell: first, outflow: 7, inflow: 4, balance: -3});
  expect(cells[1].properties).toMatchObject({cell: second, outflow: 7, inflow: 4, balance: -3});
  const borders = await run('cell-flow-topology', settings(layer), {product: 'borders'});
  expect(borders).toHaveLength(1);
  expect(borders[0].properties).toMatchObject({
    exchange: 5,
    first: second,
    second: first,
    firstToSecond: 1,
    secondToFirst: 4
  });
  const audit = await run('cell-flow-topology', settings(layer), {product: 'audit'});
  expect(audit.map(row => row.properties['flowStatus'])).toEqual([
    'Neighbors',
    'Neighbors',
    'Same cell',
    'Distant',
    'Invalid origin',
    'Invalid flow',
    'Invalid origin'
  ]);
});

test('H3 bins preserve exact keys, missing measurements and multipoint weights', async () => {
  const layer = createLayer(
    {
      name: 'Points',
      features: [
        {
          type: 'Feature',
          geometry: {
            type: 'MultiPoint',
            coordinates: [
              [-71.048, 42.3578],
              [-71.048, 42.3578]
            ]
          },
          properties: {value: 3}
        },
        {
          type: 'Feature',
          geometry: {type: 'Point', coordinates: [-71.048, 42.3578]},
          properties: {value: null}
        }
      ]
    },
    'points'
  );
  const cells = await run('h3-aggregate', settings(layer), {resolution: 9, weight: 'value'});
  expect(cells[0].properties).toMatchObject({
    cell: '892a30661d7ffff',
    count: 3,
    validCount: 2,
    sum: 6,
    mean: 3
  });
});

test('cloud packing uses selected local coordinates, permits raw XYZ and checks classification, bounds and capacities', () => {
  const input = settings(canopy);
  const tool = motionTools.find(item => item.id === 'cloud-surfaces')!;
  const values = getToolDefaults(tool, input);
  expect(values).toMatchObject({
    elevation: 'Elevation',
    classification: 'Classification',
    groundClass: 2
  });
  const packed = packReturns(input, values);
  expect(packed.positions.slice(0, 3)).toEqual(new Float32Array([0, 0, 4]));
  expect(packed.grid).toMatchObject({width: 27, height: 20});
  const bare = packReturns(input, {...values, elevation: '', classification: ''});
  expect(bare.positions).toEqual(packed.positions);
  expect(bare.classifications.every(code => code === 2)).toBe(true);
  expect(() => packReturns(input, {...values, groundClass: 7})).toThrow('No ground returns');
  expect(() => packReturns(input, {...values, meters: 0.1})).toThrow('65,536');
  expect(() => packReturns(settings(fleet), {...values, elevation: ''})).toThrow(
    'Missing or invalid elevation'
  );
});

test('cloud packing only rereads returns after source settings or the feature snapshot change', () => {
  const layer = createLayer(
    {
      name: 'Returns',
      features: parseMapFeatures(
        'lon,lat,Elevation,Alternate,Classification\n0,0,1,2,2\n0.001,0,3,4,5'
      )
    },
    'returns'
  );
  const readAttribute = vi.fn();
  const features = layer.features.map(feature => ({
    ...feature,
    properties: new Proxy(feature.properties, {
      get(properties, key, receiver) {
        readAttribute(key);
        return Reflect.get(properties, key, receiver);
      }
    })
  }));
  const input = settings({...layer, features});
  const values = {
    elevation: 'Elevation',
    classification: 'Classification',
    groundClass: 2,
    meters: 40
  };
  const first = packReturns(input, values);
  expect(readAttribute).toHaveBeenCalledTimes(4);
  const wider = packReturns(input, {...values, meters: 60});
  expect(wider.grid.width).toBeLessThan(first.grid.width);
  expect(wider.positions).toBe(first.positions);
  expect(wider.classifications).toBe(first.classifications);
  expect(readAttribute).toHaveBeenCalledTimes(4);
  const alternate = packReturns(input, {...values, elevation: 'Alternate', units: 'feet'});
  expect(alternate.positions[2]).toBe(Math.fround(2 * 0.3048));
  expect(readAttribute).toHaveBeenCalledTimes(8);
  const changed = {...input, layer: {...input.layer, features: [...features]}};
  packReturns(changed, {...values, elevation: 'Alternate', units: 'feet'});
  expect(readAttribute).toHaveBeenCalledTimes(12);
  const invalid = {...values, groundClass: 9};
  expect(() => packReturns(changed, invalid)).toThrow(/No ground returns/);
  expect(() => packReturns(changed, {...invalid, meters: 60})).toThrow(/No ground returns/);
  expect(readAttribute).toHaveBeenCalledTimes(16);
});

test.each([
  {toolId: 'cloud-surfaces', sampleHeights: false, surfaceNoData: 'nan'},
  {toolId: 'cloud-heights', sampleHeights: true, surfaceNoData: 'coverage'}
])('$toolId configures surface publication and releases resources after a destructor throws', async ({
  toolId,
  sampleHeights,
  surfaceNoData
}) => {
  const [devices, sessions] = await Promise.all([
    import('../src/workspace/processing/gpu/device'),
    import('../src/pointcloud')
  ]);
  const operationError = new Error('session setup failed');
  const cleanupError = new Error('classification destruction failed');
  const release = vi.fn();
  const destroyPositions = vi.fn();
  const destroyClassifications = vi.fn(() => {
    throw cleanupError;
  });
  const createBuffer = vi
    .fn()
    .mockReturnValueOnce({destroy: destroyPositions})
    .mockReturnValueOnce({destroy: destroyClassifications});
  const device = {createBuffer} as unknown as Device;
  const acquire = vi.spyOn(devices, 'acquireSharedDevice').mockResolvedValueOnce({device, release});
  const create = vi
    .spyOn(sessions, 'createPointCloudSurfacesSession')
    .mockRejectedValueOnce(operationError);
  try {
    await expect(run(toolId, settings(canopy))).rejects.toMatchObject({
      cause: operationError,
      errors: [operationError, expect.objectContaining({errors: [cleanupError]})]
    });
    expect(create).toHaveBeenCalledExactlyOnceWith(
      device,
      expect.objectContaining({sampleHeights, surfaceNoData})
    );
    expect(destroyClassifications).toHaveBeenCalledOnce();
    expect(destroyPositions).toHaveBeenCalledOnce();
    expect(release).toHaveBeenCalledOnce();
  } finally {
    acquire.mockRestore();
    create.mockRestore();
  }
});

test.each([
  {toolId: 'cloud-surfaces', outputRows: 4, outputCells: 36},
  {toolId: 'cloud-heights', outputRows: 2, outputCells: 14}
])('$toolId checks output limits before acquiring a device', async ({
  toolId,
  outputRows,
  outputCells
}) => {
  const layer = createLayer(
    {
      name: 'Cloud returns',
      features: [
        {
          type: 'Feature',
          geometry: {type: 'Point', coordinates: [0, 0, 3]},
          properties: {Reading: 1, heightStatus: 9}
        },
        {
          type: 'Feature',
          geometry: {type: 'Point', coordinates: [0.001, 0.001, 4]},
          properties: {Reading: 2}
        },
        {
          type: 'Feature',
          geometry: {type: 'Point', coordinates: [1, 1, 5]},
          properties: {Unselected: 3}
        }
      ]
    },
    'budgeted-cloud'
  );
  const input = settings(layer, [0, 1]);
  const tool = motionTools.find(candidate => candidate.id === toolId)!;
  const values = getToolDefaults(tool, input, {meters: 100});
  const signal = new AbortController().signal;
  const devices = await import('../src/workspace/processing/gpu/device');
  const setupError = new Error('Reached WebGPU device acquisition');
  const acquire = vi.spyOn(devices, 'acquireSharedDevice').mockRejectedValue(setupError);
  try {
    await expect(
      tool.run({...input, values, signal, outputLimits: {rows: outputRows - 1}})
    ).rejects.toThrow(/row output budget/);
    await expect(
      tool.run({...input, values, signal, outputLimits: {cells: outputCells - 1}})
    ).rejects.toThrow(/cell output budget/);
    expect(acquire).not.toHaveBeenCalled();
    await expect(
      tool.run({...input, values, signal, outputLimits: {rows: outputRows, cells: outputCells}})
    ).rejects.toBe(setupError);
    expect(acquire).toHaveBeenCalledOnce();
  } finally {
    acquire.mockRestore();
  }
});

test.each<{
  toolId: string;
  engine?: ToolEngine;
  settings: ToolValues;
  overwrittenMixed: string;
  overwrittenUniform: string;
  published: string[];
}>([
  {
    toolId: 'cloud-heights',
    engine: 'CPU',
    settings: {meters: 200},
    overwrittenMixed: 'heightMeters',
    overwrittenUniform: 'heightStatus',
    published: ['heightMeters']
  },
  {
    toolId: 'rolling-window',
    engine: 'CPU',
    settings: {measurement: 'Reading', minutes: 1},
    overwrittenMixed: 'windowSum',
    overwrittenUniform: 'windowMean',
    published: []
  },
  {
    toolId: 'cell-flow-topology',
    settings: {product: 'audit', origin: 'Origin', destination: 'Destination', flow: 'Flow'},
    overwrittenMixed: 'invalidFlow',
    overwrittenUniform: 'flowStatus',
    published: []
  },
  {
    toolId: 'track-quality',
    engine: 'CPU',
    settings: {},
    overwrittenMixed: 'stepMeters',
    overwrittenUniform: 'trackMeters',
    published: []
  }
])('$toolId retains the mixed grid and clears overwritten field precision on CPU', async ({
  toolId,
  engine,
  settings: overrides,
  overwrittenMixed,
  overwrittenUniform,
  published
}) => {
  const layer = createLayer(
    {
      name: 'Mixed precision observations',
      features: [0, 1, 2, 3].map(cell => {
        const identifier = latLngToCell(42, -71, cell % 2 === 0 ? 8 : 9);
        return {
          type: 'Feature',
          id: cell,
          geometry: {type: 'Point', coordinates: [(cell % 2) * 0.001, cell < 2 ? 0.001 : 0, cell]},
          properties: {
            Track: 'A',
            Time: cell * 10,
            Reading: cell === 0 ? 0.7 : Math.fround(0.7),
            Origin: identifier,
            Destination: identifier,
            Flow: 1,
            [overwrittenMixed]: Math.fround(0.7),
            [overwrittenUniform]: Math.fround(0.7)
          }
        };
      }),
      summary: [
        {
          label: 'grid',
          value: JSON.stringify({
            width: 2,
            height: 2,
            spacing: [0.001, 0.001],
            firstCenter: [0, 0.001],
            float32Cells: {Reading: [1, 3], [overwrittenMixed]: [1, 3]}
          })
        },
        {label: 'float32Fields', value: JSON.stringify([overwrittenUniform])}
      ]
    },
    'observations'
  );
  const tool = processingTools.find(candidate => candidate.id === toolId)!;
  const input = settings(layer, [3, 2, 1]);
  const result = await runTool(tool, {
    ...input,
    ...(engine && {engine}),
    values: getToolDefaults(tool, input, overrides),
    signal: new AbortController().signal
  });
  expect(result.summary).toContainEqual({label: 'Engine', value: 'CPU'});
  if (!engine)
    expect(result.summary?.find(item => item.label === 'Engine selection')?.value).toMatch(
      /does not support these inputs/
    );
  const [restored] = loadLayers(saveLayers([createLayer(result, 'result')]));
  expect(
    JSON.parse(String(restored.summary?.find(item => item.label === 'grid')?.value)).float32Cells
  ).toEqual({Reading: [1, 3]});
  expect(restored.summary?.find(item => item.label === 'float32Fields')?.value).toBe(
    published.length ? JSON.stringify(published) : undefined
  );
  const selected = filterRows(restored, {
    attributes: {match: 'all', rules: [{field: 'Reading', operator: 'atLeast', value: 0.7}]}
  });
  expect(selected.map(row => restored.features[row].id)).toEqual([3, 2, 1]);
});

test('CPU dwell preserves zone precision with no detected stops', async () => {
  const target = createLayer(
    {
      name: 'Measured zones',
      features: zones.features.map(feature => ({
        ...feature,
        properties: {...feature.properties, Reading: Math.fround(0.7), visits: Math.fround(0.7)}
      })),
      summary: [{label: 'float32Fields', value: '["Reading","visits"]'}]
    },
    'measured-zones'
  );
  const layer = importTable('0,0,A,0\n0.001,0,A,10');
  const tool = motionTools.find(candidate => candidate.id === 'fleet-dwell')!;
  const input = settings(layer, [0, 1], target);
  const result = await tool.run({
    ...input,
    signal: new AbortController().signal,
    values: getToolDefaults(tool, input, {zones: target.id})
  });
  expect(result.summary).toContainEqual({label: 'Detected stops', value: 0});
  expect(result.summary).toContainEqual({label: 'float32Fields', value: '["Reading"]'});
  expect(result.features.every(feature => feature.properties['visits'] === 0)).toBe(true);
});

test('rolling windows include tied times, both endpoints and only the same station', async () => {
  const layer = createLayer(
    {
      name: 'Stations',
      features: parseMapFeatures(
        'lon,lat,Station,Time,Reading\n0,0,A,60,8\n0,1,A,0,2\n0,2,A,60,5\n0,3,A,120,\n1,0,B,0,9\n0,4,A,181,6'
      )
    },
    'stations'
  );
  const points = await run('rolling-window', settings(layer), {
    minutes: 1,
    group: 'Station',
    measurement: 'Reading'
  });
  expect(points.map(point => point.properties['windowMean'])).toEqual([5, 2, 5, 6.5, 9, 6]);
  expect(points[3].properties).toMatchObject({
    windowCount: 3,
    windowValid: 2,
    windowSum: 13,
    differenceFromMean: null
  });
  expect(points[0].properties['differenceFromMean']).toBe(3);
});

test('temporal analysis resolves date and Unix time from selected rows', async () => {
  const layer = createLayer(
    {
      name: 'Stations',
      features: parseMapFeatures(
        'lon,lat,Time,Reading\n0,0,2024-01-01T00:00:00.000Z,8\n0,0,1704067200,4\n0,0,1704067210,6\n0,0,2024-01-01T00:00:10.000Z,10'
      )
    },
    'times'
  );
  const changes = {measurement: 'Reading', minutes: 1};
  expect(resolveTimeColumn(layer, [1, 2], 'Time')).toEqual({
    column: expect.objectContaining({values: [NaN, 1704067200, 1704067210, NaN]}),
    representation: 'numeric'
  });
  expect(resolveTimeColumn(layer, [0, 3], 'Time')?.representation).toBe('date');
  const unixObservations = await run('rolling-window', settings(layer, [1, 2]), {
    ...changes,
    unit: 'seconds'
  });
  expect(unixObservations.map(point => point.properties['windowMean'])).toEqual([4, 5]);
  const dates = settings(layer, [0, 3]);
  const tool = motionTools.find(candidate => candidate.id === 'rolling-window')!;
  expect(getToolDefaults(tool, dates)['unit']).toBe('auto');
  const dateObservations = await run('rolling-window', dates, changes);
  expect(dateObservations.map(point => point.properties['windowMean'])).toEqual([8, 9]);
  const withNumericOverride = await run('rolling-window', dates, {...changes, unit: 'seconds'});
  expect(withNumericOverride.map(point => point.properties['windowMean'])).toEqual([8, 9]);
  await expect(run('rolling-window', settings(layer), changes)).rejects.toThrow(
    /mixes dates \(2 rows\) and numeric times \(2 rows\)/
  );
});

test.each([
  {unit: 'milliseconds', times: [0, 120600, 120601]},
  {unit: 'seconds', times: [1080000000.001, 1080000120.601, 1080000120.602]}
])('decimal rolling windows include the exact boundary for Unix $unit', async ({unit, times}) => {
  const layer = createLayer(
    {
      name: 'Stations',
      features: parseMapFeatures(
        'lon,lat,Time,Reading\n' +
          times.map((time, index) => `0,0,${time},${8 + index * 2}`).join('\n')
      )
    },
    'window'
  );
  const observations = await run('rolling-window', settings(layer), {
    minutes: 2.01,
    measurement: 'Reading',
    unit
  });
  expect(observations.map(point => point.properties['windowCount'])).toEqual([1, 2, 2]);
  expect(observations.map(point => point.properties['windowMean'])).toEqual([8, 9, 11]);
});

test.each([
  {unit: 'milliseconds', times: [0, 42600, 85201]},
  {unit: 'seconds', times: [1080000000.001, 1080000042.601, 1080000085.202]}
])('decimal track gaps connect the exact boundary for Unix $unit', async ({unit, times}) => {
  const layer = importTable(
    times.map((time, index) => `${index * 0.000001},0,A,${time}`).join('\n')
  );
  const options = {gap: 0.71, unit};
  const quality = await run('track-quality', settings(layer), options);
  expect(quality.map(point => point.properties['quality'])).toEqual(['OK', 'OK', 'Long gap']);
  const paths = await run('track-paths', settings(layer), options);
  expect(paths).toHaveLength(1);
  expect(paths[0].geometry).toEqual({
    type: 'LineString',
    coordinates: [
      [0, 0],
      [0.000001, 0]
    ]
  });
});

test.each([
  {unit: 'milliseconds', times: [0, 498000, 497999]},
  {unit: 'seconds', times: [14.002, 512.002, 512.001]}
])('decimal stop duration includes the exact minimum for Unix $unit', async ({unit, times}) => {
  const [start, included, excluded] = times;
  const layer = importTable(`0,0,A,${start}\n0,0,A,${included}\n0,0,B,${start}\n0,0,B,${excluded}`);
  const stops = await run('track-stops', settings(layer), {minutes: 8.3, unit});
  expect(stops.map(point => point.properties)).toEqual([
    expect.objectContaining({track: 'A', dwellMinutes: 8.3})
  ]);
});

test('all track tools reject selected multipart fixes during preflight', async () => {
  const pointLayer = importTable('0,0,A,0\n0.000001,0,A,60');
  const layer = createLayer(
    {
      name: 'Tracks with a multipart fix',
      features: [
        ...pointLayer.features,
        {
          type: 'Feature',
          geometry: {
            type: 'MultiPoint',
            coordinates: [
              [0, 0],
              [1, 1]
            ]
          },
          properties: {Track: 'A', Time: 120}
        }
      ]
    },
    'multipart'
  );
  for (const toolId of [
    'track-quality',
    'track-paths',
    'track-stops',
    'fleet-dwell',
    'track-resample'
  ]) {
    const tool = motionTools.find(candidate => candidate.id === toolId)!;
    expect(getToolIssue(tool, settings(layer, [0, 2]))).toMatch(/Split multipart features/);
    expect(getToolIssue(tool, settings(layer, [0, 1]))).toBeUndefined();
  }
});

test('series trend measures daily change, excludes missing values and keeps station gaps explicit', async () => {
  const layer = createLayer(
    {
      name: 'Stations',
      features: parseMapFeatures(
        'lon,lat,Station,Time,Reading\n0,1,A,2025-01-02,8\n0,2,A,2025-01-01,2\n0,3,A,2025-01-04,\n1,0,B,2025-01-01,4'
      )
    },
    'stations'
  );
  const result = await run('series-trend', settings(layer), {
    group: 'Station',
    measurement: 'Reading'
  });
  expect(result[0].properties).toMatchObject({
    valid: 2,
    observations: 3,
    changePerDay: 6,
    rSquared: 1
  });
  expect(result[0].geometry).toBe(layer.features[2].geometry);
  expect(result[1].properties['changePerDay']).toBeNull();
});

test('point cloud elevations convert declared vertical units independently of cell width', () => {
  const input = settings(canopy, [0, 1, 2]);
  const feet = packReturns(input, {meters: 20, units: 'feet'});
  expect(feet.positions[2]).toBeCloseTo(4 * 0.3048, 6);
  const survey = packReturns(input, {meters: 20, units: 'survey-feet'});
  expect(survey.positions[2]).toBeCloseTo((4 * 1200) / 3937, 6);
  expect(feet.grid).toEqual(survey.grid);
});
