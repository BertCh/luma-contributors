// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test, vi} from 'vitest';
import type {MapFeature} from '../src/map/features';
import {EARTH_CIRCUMFERENCE_METERS} from '../src/map/projection';
import cloudHeights from '../src/workspace/processing/cpu/cloud-heights';
import cloudSurfaces from '../src/workspace/processing/cpu/cloud-surfaces';
import networkReachability from '../src/workspace/processing/cpu/network-reachability';
import {getToolDefaults, processingTools, runTool} from '../src/workspace/processing/registry';
import {gridPolygon} from '../src/workspace/processing/raster-grid';
import type {ToolRun} from '../src/workspace/processing/types';
import {loadMapProject, saveMapProject} from '../src/workspace/project';
import {
  createLayer,
  DEFAULT_FILTERS,
  loadLayers,
  saveLayers,
  type MapDataset
} from '../src/workspace/session';

function point(
  coordinates: number[],
  id: number,
  properties: MapFeature['properties'] = {}
): MapFeature {
  return {type: 'Feature', id, geometry: {type: 'Point', coordinates}, properties};
}

function street(west: number, east: number, minutes: number): MapFeature {
  return {
    type: 'Feature',
    geometry: {
      type: 'LineString',
      coordinates: [
        [west, 0],
        [east, 0]
      ]
    },
    properties: {minutes, direction: 'forward'}
  };
}

function networkRun(streets: MapFeature[]): ToolRun {
  const layer = createLayer({name: 'Streets', features: streets}, 'streets');
  const facilities = createLayer(
    {name: 'Starts', features: [point([1, 0], 0), point([0, 0], 1)]},
    'starts'
  );
  return {
    layer,
    layers: [layer, facilities],
    rows: streets.map((_, row) => row),
    kind: layer.kind,
    values: {
      cost: 'field',
      minutes: 'minutes',
      oneWay: 'direction',
      facilities: facilities.id,
      origin: 2,
      snap: 0,
      budget: 0.1
    },
    signal: new AbortController().signal
  };
}

function cloudRun(features: MapFeature[], rows = features.map((_, row) => row)): ToolRun {
  const layer = createLayer({name: 'Survey', features}, 'survey');
  return {
    layer,
    layers: [layer],
    rows,
    kind: layer.kind,
    values: {meters: 100, classification: 'Classification', groundClass: 2, band: 'canopy'},
    signal: new AbortController().signal
  };
}

function classifiedCloud() {
  return cloudRun(
    [
      point([0, 0, 0], 0, {Classification: 2}),
      point([0, 0, 6], 1, {Classification: 5}),
      point([0, 0.001, -3], 2, {Classification: 2}),
      point([0.001, 0.001, 5], 3, {Classification: 5}),
      point([0.001, 0, -10], 4, {Classification: 2, Unselected: 100}),
      point([0, 0.001, -5], 5, {Classification: 5})
    ],
    [3, 5, 2, 1, 0]
  );
}

function decimalCloud(heights: readonly number[]) {
  return cloudRun(
    heights.flatMap((height, index) => {
      const longitude = (index % 2) * 0.001;
      const latitude = Math.floor(index / 2) * 0.001;
      return [
        point([longitude, latitude, 0], index * 2, {Classification: 2}),
        point([longitude, latitude, height], index * 2 + 1, {Classification: 5})
      ];
    })
  );
}

function runProcessingTool(id: string, input: ToolRun) {
  const tool = processingTools.find(candidate => candidate.id === id);
  if (!tool) throw new Error('Unknown processing tool ' + id);
  const values = getToolDefaults(tool, input, input.values);
  return runTool(tool, {...input, values});
}

function reopenProjectLayer(dataset: MapDataset) {
  const layer = createLayer(dataset, 'published');
  return loadMapProject(
    saveMapProject(
      {layers: [layer], active: layer.id, filters: DEFAULT_FILTERS, selected: null},
      {
        camera: {longitude: 0, latitude: 0, zoom: 3},
        basemap: 'None',
        showLabels: false,
        showGrid: false,
        comparison: '',
        split: 0.5
      }
    )
  ).layers[0];
}

test('reachability includes an exact decimal budget and preserves directed and disconnected nodes', async () => {
  const input = networkRun([
    street(-0.01, 0, 0.1),
    street(0, 0.01, 0.1),
    street(0.01, 0.02, 0.2),
    street(1, 1.01, 0.1)
  ]);
  const result = await networkReachability.run(input);
  expect(result.name).toBe('Reachability · Streets');
  expect(result.features.map(({properties}) => properties)).toEqual([
    {node: 0, travelMinutes: null, withinBudget: false, origin: false},
    {node: 1, travelMinutes: 0, withinBudget: true, origin: true},
    {node: 2, travelMinutes: Math.fround(0.1), withinBudget: true, origin: false},
    {node: 3, travelMinutes: Math.fround(0.3), withinBudget: false, origin: false},
    {node: 4, travelMinutes: null, withinBudget: false, origin: false},
    {node: 5, travelMinutes: null, withinBudget: false, origin: false}
  ]);
});

test('reachability rounds each leg before accumulating the next cost', async () => {
  const input = networkRun([
    street(0, 0.01, 1),
    street(0.01, 0.02, 2 ** -24),
    street(0.02, 0.03, 2 ** -24)
  ]);
  const result = await networkReachability.run({...input, values: {...input.values, budget: 1}});
  expect(result.features[3].properties).toEqual({
    node: 3,
    travelMinutes: 1,
    withinBudget: true,
    origin: false
  });
});

test('reachability keeps unreachable nodes outside a budget that rounds to infinity', async () => {
  const input = networkRun([street(0, 0.01, 0.1), street(1, 1.01, 0.1)]);
  const result = await networkReachability.run({
    ...input,
    values: {...input.values, budget: Number.MAX_VALUE}
  });
  expect(result.features.map(({properties}) => properties['withinBudget'])).toEqual([
    true,
    true,
    false,
    false
  ]);
});

test('a reopened reachability result filters travel minutes at the original decimal budget', async () => {
  const input = networkRun([street(0, 0.01, 0.1), street(0.01, 0.02, 0.1), street(1, 1.01, 0.1)]);
  const result = await runProcessingTool('network-reachability', {...input, engine: 'CPU'});
  const layer = reopenProjectLayer(result);
  const selected = await runProcessingTool('filter', {
    layer,
    layers: [layer],
    rows: layer.features.map((_, row) => row),
    kind: layer.kind,
    values: {field: 'travelMinutes', operator: 'atMost', value: '0.1'},
    engine: 'CPU',
    signal: input.signal
  });
  expect(selected.features).toEqual(
    layer.features.filter(({properties}) => properties['withinBudget'])
  );
  expect(selected.features.map(({properties}) => properties['travelMinutes'])).toEqual([
    0,
    Math.fround(0.1)
  ]);
});

test('cloud surfaces rasterize the selection north first and distinguish empty and ungrounded cells', async () => {
  const result = await cloudSurfaces.run(classifiedCloud());
  expect(result.features.map(({properties}) => properties)).toEqual([
    {terrain: -3, surface: -3, canopy: 0, coverage: 3},
    {terrain: null, surface: 5, canopy: null, coverage: 1},
    {terrain: 0, surface: 6, canopy: 6, coverage: 3},
    {terrain: null, surface: null, canopy: null, coverage: 0}
  ]);
  const northwest = result.features[0].geometry;
  const southwest = result.features[2].geometry;
  if (northwest.type !== 'Polygon' || southwest.type !== 'Polygon')
    throw new Error('Expected raster cell polygons.');
  expect(northwest.coordinates[0][0][1]).toBeGreaterThan(southwest.coordinates[0][0][1]);
  expect(result.summary?.filter(({label}) => label !== 'grid')).toEqual([
    {label: 'Grid', value: '2 × 2'},
    {label: 'Occupied cells', value: 3},
    {label: 'Ground cells', value: 2}
  ]);
  expect(result.style).toEqual({field: 'canopy', palette: 'Viridis', outline: false});
});

test.each([
  {heights: [0.7], qualifying: 1},
  {heights: [0, 0.7, 0, 0.7], qualifying: 2}
])('published and reloaded cloud surfaces count $qualifying canopy cells at a decimal threshold', async ({
  heights,
  qualifying
}) => {
  const cloud = decimalCloud(heights);
  const dataset = await runProcessingTool('cloud-surfaces', {...cloud, engine: 'CPU'});
  const published = createLayer(dataset, 'surfaces');
  const [reloaded] = loadLayers(saveLayers([published]));
  const zones = createLayer(
    {
      name: 'Survey zone',
      features: [
        {
          type: 'Feature',
          geometry: gridPolygon([-0.001, -0.001, 0.003, 0.003], 1, 1, 0),
          properties: {}
        }
      ]
    },
    'zones'
  );
  for (const layer of [published, reloaded]) {
    const result = await runProcessingTool('raster-zones', {
      layer,
      layers: [layer, zones],
      rows: layer.features.map((_, row) => row),
      kind: layer.kind,
      engine: 'CPU',
      values: {field: 'canopy', threshold: 0.7, zones: zones.id},
      signal: cloud.signal
    });
    expect(result.features[0].properties).toMatchObject({
      'Observed cells': heights.length,
      'Above threshold': qualifying
    });
  }
});

test('reloaded cloud surfaces have no contour crossings at their float32 maximum', async () => {
  const cloud = decimalCloud([0.1, 0, 0.1, 0]);
  const dataset = await runProcessingTool('cloud-surfaces', {...cloud, engine: 'CPU'});
  const [layer] = loadLayers(saveLayers([createLayer(dataset, 'surfaces')]));
  await expect(
    runProcessingTool('raster-contours', {
      layer,
      layers: [layer],
      rows: [0, 1, 2, 3],
      kind: layer.kind,
      engine: 'CPU',
      values: {field: 'canopy', mode: 'single', level: 0.1},
      signal: cloud.signal
    })
  ).rejects.toThrow(/No contour lines crossed valid cells/);
});

test('cloud membership rounds the float32 quotient before selecting the half-open cell', async () => {
  const northScale = EARTH_CIRCUMFERENCE_METERS / 360;
  const position = Math.fround(0.9);
  const cellSize = Math.fround(0.1);
  expect(position / cellSize).toBeLessThan(9);
  expect(Math.fround(position / cellSize)).toBe(9);
  const input = cloudRun([
    point([0, 0, 1], 0, {Classification: 2}),
    point([position / northScale, 0, 2], 1, {Classification: 2})
  ]);
  const result = await cloudSurfaces.run({...input, values: {...input.values, meters: 0.1}});
  expect(result.features).toHaveLength(10);
  expect(result.features[8].properties).toMatchObject({terrain: null, coverage: 0});
  expect(result.features[9].properties).toMatchObject({terrain: 2, coverage: 3});
});

test('cloud heights preserve original returns and report missing ground separately from signed heights', async () => {
  const input = classifiedCloud();
  const result = await cloudHeights.run(input);
  expect(result.features.map(({id}) => id)).toEqual(input.rows);
  expect(result.features.map(({geometry}) => geometry)).toEqual(
    input.rows.map(row => input.layer.features[row].geometry)
  );
  expect(result.features.map(({properties}) => properties)).toEqual([
    {Classification: 5, heightMeters: null, heightStatus: 2},
    {Classification: 5, heightMeters: -2, heightStatus: 0},
    {Classification: 2, heightMeters: 0, heightStatus: 0},
    {Classification: 5, heightMeters: 6, heightStatus: 0},
    {Classification: 2, heightMeters: 0, heightStatus: 0}
  ]);
  expect(result.summary).toEqual([
    {label: 'Returns', value: 5},
    {label: 'Heights available', value: 4},
    {label: 'float32Fields', value: '["heightMeters"]'}
  ]);
});

test('reopened cloud heights retain threshold precision for new heights and copied fields', async () => {
  const input = cloudRun(
    [
      point([0, 0, 0], 0, {Classification: 2, Estimate: Math.fround(0.2), heightStatus: 0}),
      point([0, 0, 0.7], 1, {Classification: 5, Estimate: Math.fround(0.1), heightStatus: 1}),
      point([0, 0, -3], 2, {Classification: 2})
    ],
    [1, 0]
  );
  const source = {
    ...input.layer,
    summary: [{label: 'float32Fields', value: '["Estimate","heightStatus"]'}]
  };
  const result = await runProcessingTool('cloud-heights', {
    ...input,
    layer: source,
    layers: [source],
    engine: 'CPU'
  });
  const layer = reopenProjectLayer(result);
  for (const values of [
    {field: 'heightMeters', operator: 'atLeast', value: '0.7'},
    {field: 'Estimate', operator: 'atMost', value: '0.1'}
  ]) {
    const selected = await runProcessingTool('filter', {
      layer,
      layers: [layer],
      rows: [0, 1],
      kind: layer.kind,
      values,
      engine: 'CPU',
      signal: input.signal
    });
    expect(selected.features.map(({id}) => id)).toEqual([1]);
  }
  expect(layer.summary).toContainEqual({
    label: 'float32Fields',
    value: '["Estimate","heightMeters"]'
  });
});

test('cloud engines convert the elevation field to meters and use every return without classification', async () => {
  const input = cloudRun([
    point([0, 0, 0], 0, {Elevation: 0}),
    point([0, 0, 0], 1, {Elevation: 10})
  ]);
  const run = {
    ...input,
    values: {
      ...input.values,
      classification: '',
      elevation: 'Elevation',
      units: 'feet',
      band: 'surface'
    }
  };
  const surface = await cloudSurfaces.run(run);
  const heights = await cloudHeights.run(run);
  const meters = Math.fround(3.048);
  expect(surface.features[0].properties).toEqual({
    terrain: 0,
    surface: meters,
    canopy: meters,
    coverage: 3
  });
  expect(surface.style?.field).toBe('surface');
  expect(heights.features[1].properties).toMatchObject({heightMeters: meters, heightStatus: 0});
});

test('cloud engines retain finite extrema when a canopy or per-return difference overflows', async () => {
  const maximum = (2 - 2 ** -23) * 2 ** 127;
  const input = cloudRun([
    point([0, 0, -maximum], 0, {Classification: 2}),
    point([0, 0, maximum], 1, {Classification: 5})
  ]);
  const surfaces = await cloudSurfaces.run(input);
  expect(surfaces.features[0].properties).toEqual({
    terrain: -maximum,
    surface: maximum,
    canopy: null,
    coverage: 7
  });
  const heights = await cloudHeights.run(input);
  expect(
    heights.features.map(({properties}) => [properties['heightMeters'], properties['heightStatus']])
  ).toEqual([
    [0, 0],
    [null, 3]
  ]);
});

const cpuCases = [
  {
    id: 'network-reachability',
    implementation: networkReachability,
    input: () => networkRun([street(0, 0.01, 0.1)]),
    outputRows: 2,
    outputCells: 18
  },
  {
    id: 'cloud-surfaces',
    implementation: cloudSurfaces,
    input: classifiedCloud,
    outputRows: 4,
    outputCells: 36
  },
  {
    id: 'cloud-heights',
    implementation: cloudHeights,
    input: classifiedCloud,
    outputRows: 5,
    outputCells: 35
  }
];

test.each(cpuCases)('$id preserves Automatic fallback and identifies the CPU result', async ({
  id,
  input
}) => {
  vi.stubGlobal('navigator', {});
  try {
    const result = await runProcessingTool(id, input());
    expect(result.summary?.slice(0, 2)).toEqual([
      {label: 'Engine', value: 'CPU'},
      {label: 'Engine selection', value: 'WebGPU unavailable. Ran on CPU.'}
    ]);
  } finally {
    vi.unstubAllGlobals();
  }
});

test.each(cpuCases)('$id checks workflow output limits before mapping its result', async ({
  implementation,
  input,
  outputRows,
  outputCells
}) => {
  const run = input();
  const progress = vi.fn();
  await expect(async () =>
    implementation.run({...run, progress, outputLimits: {rows: outputRows - 1}})
  ).rejects.toThrow(/row output budget/);
  await expect(async () =>
    implementation.run({...run, progress, outputLimits: {cells: outputCells - 1}})
  ).rejects.toThrow(/cell output budget/);
  expect(progress.mock.calls.every(([fraction]) => fraction < 0.6)).toBe(true);

  const result = await implementation.run({
    ...run,
    outputLimits: {rows: outputRows, cells: outputCells}
  });
  expect(result.features).toHaveLength(outputRows);
});

test.each(cpuCases)('$id reports progress and honors aborts during calculation', async ({
  implementation,
  input
}) => {
  const run = input();
  const fractions: number[] = [];
  await implementation.run({...run, progress: fraction => fractions.push(fraction)});
  expect(fractions).toEqual([...fractions].sort((first, second) => first - second));
  expect(fractions[0]).toBeLessThan(0.6);
  expect(fractions.at(-1)).toBe(1);

  const controller = new AbortController();
  const reason = new Error('Cancelled by the user');
  await expect(async () =>
    implementation.run({
      ...run,
      signal: controller.signal,
      progress: fraction => {
        if (fraction >= 0.6) controller.abort(reason);
      }
    })
  ).rejects.toBe(reason);
  await expect(async () => implementation.run({...run, signal: controller.signal})).rejects.toBe(
    reason
  );
});
