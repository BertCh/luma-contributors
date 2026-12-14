// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import KDBush from 'kdbush';
import {expect, it, vi} from 'vitest';
import {getFeatureBounds, type MapFeature} from '../src/map/features';
import type {Bounds} from '../src/map/projection';
import {projectWorkerInput, restoreWorkerInput} from '../src/workspace/processing/cpu/worker-input';
import {getFloat32Summary} from '../src/workspace/processing/gpu/gv-7-precision';
import {packPolygonRings} from '../src/workspace/processing/gpu/pack';
import {getToolDefaults, getToolIssue} from '../src/workspace/processing/parameters';
import {rasterTools} from '../src/workspace/processing/raster';
import {getGrid, gridPolygon, rasterResult} from '../src/workspace/processing/raster-grid';
import {changeResult, getAlignedBand} from '../src/workspace/processing/raster-zones';
import {processingTools, runTool} from '../src/workspace/processing/registry';
import type {
  ProcessingTool,
  ToolInput,
  ToolRun,
  ToolValues
} from '../src/workspace/processing/types';
import {transferTools} from '../src/workspace/processing/vector-transfer';
import {
  emptyWorkflow,
  runWorkflow,
  workflowOutputs
} from '../src/workspace/processing/workflow-model';
import {
  createLayer,
  getInputKind,
  loadLayers,
  saveLayers,
  type MapLayer
} from '../src/workspace/session';

function createPoint(
  longitude: number,
  latitude: number,
  properties: MapFeature['properties']
): MapFeature {
  return {
    type: 'Feature',
    geometry: {type: 'Point', coordinates: [longitude, latitude]},
    properties
  };
}

function createRectangle(bounds: Bounds, properties: MapFeature['properties'] = {}): MapFeature {
  return {type: 'Feature', geometry: gridPolygon(bounds, 1, 1, 0), properties};
}

function createInput(
  layer: MapLayer,
  rows = layer.features.map((_, row) => row),
  targets: MapLayer[] = []
): ToolInput {
  return {layer, rows, kind: getInputKind(layer, rows), layers: [layer, ...targets]};
}

async function executeTool(tool: ProcessingTool, input: ToolRun) {
  const validation = getToolIssue(tool, input, input.values);
  if (validation) throw new Error(validation);
  return tool.run(input);
}

async function runRaster(id: string, input: ToolInput, overrides: ToolValues = {}) {
  const tool = rasterTools.find(tool => tool.id === id)!;
  const values = getToolDefaults(tool, input, overrides);
  return executeTool(tool, {...input, values, signal: new AbortController().signal});
}

const pointGrid = [1, 0].flatMap(latitude =>
  [0, 1, 2].map((longitude, column) => createPoint(longitude, latitude, {value: [1, 5, 9][column]}))
);

it('checks the CPU rasterize output budget against the entire dense grid', async () => {
  const layer = createLayer({name: 'Points', features: pointGrid}, 'points');
  const tool = processingTools.find(candidate => candidate.id === 'rasterize-points')!;
  const run = {
    ...createInput(layer),
    engine: 'CPU',
    signal: new AbortController().signal,
    values: {width: 4, height: 2, statistic: 'count'}
  } as const;
  const rows = 8;
  const cells = 56;
  const estimatedBytes = rows * 64 + cells * 16;
  for (const [outputLimits, message] of [
    [{rows: rows - 1}, /7-row output budget/],
    [{cells: cells - 1}, /55-cell output budget/],
    [{estimatedBytes: estimatedBytes - 1}, /estimated output memory budget/]
  ] as const) {
    await expect(runTool(tool, {...run, outputLimits})).rejects.toThrow(message);
  }
  const output = await runTool(tool, {...run, outputLimits: {rows, cells, estimatedBytes}});
  expect(output.features).toHaveLength(rows);
});

it('checks both CPU zonal outputs against the remaining budget before assigning centers', async () => {
  const layer = createLayer({name: 'Later raster', features: pointGrid}, 'later');
  const earlier = createLayer({name: 'Earlier raster', features: pointGrid}, 'earlier');
  const zone = createRectangle([-0.5, -0.5, 2.5, 1.5], {'Zone sum': 10, Owner: 'District'});
  const rows = 7;
  const zones = createLayer(
    {
      name: 'Districts',
      features: Array<MapFeature>(rows).fill(zone),
      table: [{Note: 'This input report does not appear in the output'}]
    },
    'districts'
  );
  const input = createInput(layer, undefined, [earlier, zones]);
  const run = {...input, engine: 'CPU', signal: new AbortController().signal} as const;
  const ranges = vi.spyOn(KDBush.prototype, 'range');
  try {
    for (const [id, overrides, cells] of [
      ['raster-zones', {population: 'value'}, 217],
      ['raster-change', {before: earlier.id, earlier: 'value'}, 147]
    ] as const) {
      const tool = processingTools.find(candidate => candidate.id === id)!;
      const values = getToolDefaults(tool, input, {field: 'value', zones: zones.id, ...overrides});
      const estimatedBytes = rows * 64 + cells * 16;
      ranges.mockClear();
      for (const [outputLimits, message] of [
        [{rows: rows - 1}, /6-row output budget/],
        [{cells: cells - 1}, /cell output budget/],
        [{estimatedBytes: estimatedBytes - 1}, /estimated output memory budget/]
      ] as const) {
        await expect(runTool(tool, {...run, values, outputLimits})).rejects.toThrow(message);
      }
      expect(ranges).not.toHaveBeenCalled();
      const output = await runTool(tool, {
        ...run,
        values,
        outputLimits: {rows, cells, estimatedBytes}
      });
      expect(output.features).toHaveLength(rows);
    }
  } finally {
    ranges.mockRestore();
  }
});

it('pins a decimal outer edge so adjacent zone rings share the same packed position', () => {
  const east = 0.1;
  const westZone = createRectangle([-120, 0, east, 1]);
  const eastZone = createRectangle([east, 0, 1, 1]);
  expect(getFeatureBounds([westZone])[2]).toBe(east);
  const layer = createLayer({name: 'Adjacent zones', features: [westZone, eastZone]}, 'zones');
  expect(() => packPolygonRings(createInput(layer), [0, 0])).not.toThrow();
});

it.each([
  false,
  true
])('merges Calculate field precision with inferred and saved layouts (saved layout = %s)', async savedLayout => {
  const double = Math.fround(0.7);
  const source = createLayer(
    {
      name: 'Source',
      features: pointGrid.map((feature, index) => ({
        ...feature,
        properties: {
          Ratio: index % 3 === 0 ? double : 0,
          Double: index % 3 === 0 ? double : 0
        }
      }))
    },
    'source'
  );
  const summary = [
    ...(getFloat32Summary(source, ['Ratio']) ?? []),
    ...(savedLayout
      ? [
          {
            label: 'grid',
            value: JSON.stringify({
              width: 3,
              height: 2,
              firstCenter: [0, 1],
              spacing: [1, 1],
              float32Cells: {Double: [0]}
            })
          }
        ]
      : [])
  ];
  const [loaded] = loadLayers(saveLayers([{...source, summary}]));
  const zone = createLayer(
    {name: 'Zone', features: [createRectangle([-0.5, -0.5, 2.5, 1.5])]},
    'zone'
  );
  // Omitted density is a count-mode default and the registry accepts the sparse settings.
  const input = createInput(loaded, [3, 0, 2], [zone]);
  const tool = processingTools.find(tool => tool.id === 'raster-zones')!;
  const run = {
    ...input,
    values: {field: 'Ratio', zones: zone.id, threshold: 0.7},
    signal: new AbortController().signal
  };
  const projected = structuredClone(projectWorkerInput(tool, run));
  for (const [field, expected] of [
    ['Ratio', 2],
    ['Double', 2]
  ] as const) {
    const result = await runTool(tool, {
      ...restoreWorkerInput(projected),
      values: {...run.values, field},
      engine: 'CPU',
      signal: run.signal
    });
    expect(result.features[0].properties['Above threshold']).toBe(expected);
  }
  const output = rasterResult(
    run,
    getGrid(input),
    'Overwrite',
    'Ratio',
    {Ratio: Float64Array.of(double, 0, 0, double, 0, 0)},
    'CPU arithmetic'
  );
  expect(getGrid(createInput(createLayer(output, 'overwrite'))).float32Bands).not.toContain(
    'Ratio'
  );
});

it('preserves a mixed layer’s whole point lattice when a filter drops its middle column', async () => {
  const layer = createLayer(
    {name: 'Mixed grid', features: [...pointGrid, createRectangle([3, 4, 5, 6])]},
    'mixed'
  );
  const input = createInput(layer, [0, 2, 3, 5]);
  expect(layer.kind).toBe('mixed');
  expect(input.kind).toBe('point');
  const output = await runRaster('raster-focal', input);
  expect(output.features.map(feature => feature.properties['Focal mean'])).toEqual([1, 9, 1, 9]);

  const scattered = createLayer(
    {name: 'Mixed samples', features: [...layer.features, createPoint(0.37, 0.18, {value: 20})]},
    'scattered'
  );
  expect(() => getGrid(createInput(scattered, [0, 2, 3, 5]))).toThrow(/regular/);

  const multipoint: MapFeature = {
    type: 'Feature',
    geometry: {type: 'MultiPoint', coordinates: [[0, 0]]},
    properties: {}
  };
  const collection = createLayer(
    {name: 'Mixed points', features: [...layer.features, multipoint]},
    'collection'
  );
  expect(() => getGrid(createInput(collection, [0, 2, 3, 5]))).not.toThrow();
  expect(() => getGrid(createInput(collection, [0, 2, 3, 5, 7]))).toThrow(/regular/);
});

it.each([
  {rows: [0, 2, 3, 5], expected: [1, 9, 1, 9]},
  {rows: [1, 4], expected: [5, 5]}
])('keeps a filtered point lattice through a workflow and project reload ($rows)', async ({
  rows,
  expected
}) => {
  const layer = createLayer({name: 'Source grid', features: pointGrid}, 'grid');
  const input = createInput(layer, rows);
  const fill = {
    id: 'step-1',
    name: 'Filled grid',
    keep: true,
    toolId: 'raster-fill',
    source: 'active',
    values: {field: 'value'}
  };
  const focal = {
    id: 'step-2',
    name: 'Focal mean',
    keep: false,
    toolId: 'raster-focal',
    source: fill.id,
    values: {field: 'Filled'}
  };
  const model = {...emptyWorkflow(), steps: [fill, focal]};
  const results = await runWorkflow(
    model,
    input,
    {processingTools: rasterTools, runTool: executeTool},
    {signal: new AbortController().signal}
  );
  expect(
    results.get(focal.id)?.layer.features.map(feature => feature.properties['Focal mean'])
  ).toEqual(expected);

  const [dataset] = workflowOutputs(model, results);
  const [published] = loadLayers(saveLayers([createLayer(dataset, 'published')]));
  expect(published.features).toHaveLength(rows.length);
  const reloaded = createInput(published);
  expect(getGrid(reloaded)).toMatchObject({
    width: 3,
    height: 2,
    spacing: [1, 1],
    origin: [-0.5, 1.5]
  });
  const output = await runRaster('raster-focal', reloaded, {field: 'Filled'});
  expect(output.features.map(feature => feature.properties['Focal mean'])).toEqual(expected);
});

it.each([
  '{',
  12,
  JSON.stringify({width: 3, height: 2, spacing: [1, 1]}),
  JSON.stringify({width: 3, height: 2, spacing: [1, 1], firstCenter: [180, 1]}),
  JSON.stringify({
    width: 3,
    height: 2,
    spacing: [1, 1],
    firstCenter: [0, 1],
    float32Bands: 'value'
  })
])('rejects an invalid saved raster layout without collapsing gaps (%s)', async value => {
  const features = [0, 2, 3, 5].map(row => pointGrid[row]);
  const dataset = {name: 'Filtered grid', features};
  const invalid = createLayer({...dataset, summary: [{label: 'grid', value}]}, 'invalid');
  const [reloaded] = loadLayers(saveLayers([invalid]));
  await expect(runRaster('raster-focal', createInput(reloaded))).rejects.toThrow(
    /invalid saved raster grid metadata/i
  );
});

it('infers a legacy grid and honors distinct saved spacings for the same features and rows', async () => {
  const features = [0, 2, 3, 5].map(row => pointGrid[row]);
  const rows = [0, 1, 2, 3];
  const layer = createLayer({name: 'Legacy grid', features}, 'same-source');
  const legacy = createInput(layer, rows);
  const saved = (width: number, spacing: [number, number]) =>
    createInput(
      createLayer(
        {
          name: layer.name,
          features,
          summary: [
            {label: 'grid', value: JSON.stringify({width, height: 2, spacing, firstCenter: [0, 1]})}
          ]
        },
        layer.id
      ),
      rows
    );
  const fine = saved(3, [1, 1]);
  const coarse = saved(2, [2, 1]);
  const getMeans = async (input: ToolInput) => {
    const focal = await runRaster('raster-focal', input);
    return focal.features.map(feature => feature.properties['Focal mean']);
  };
  expect(await getMeans(legacy)).toEqual([5, 5, 5, 5]);
  expect(await getMeans(fine)).toEqual([1, 9, 1, 9]);
  expect(await getMeans(coarse)).toEqual([5, 5, 5, 5]);
});

it('compares reloadable float32 bands at their native precision in CPU exposure and contours', async () => {
  const source = createInput(
    createLayer(
      {
        name: 'Source',
        features: pointGrid.map(feature => ({...feature, properties: {residents: 10}}))
      },
      'source'
    )
  );
  const signal = new AbortController().signal;
  const exposure = Float32Array.of(0.7, 0.2, 0.2, 0.7, 0.2, 0.2);
  const elevation = Float32Array.of(0, 0, 0.1, 0, 0, 0.1);
  const dataset = rasterResult(
    {...source, values: {}, signal},
    getGrid(source),
    'Simulated GPU readback',
    'Exposure',
    {
      Exposure: exposure,
      Elevation: elevation,
      'Float64 exposure': Float64Array.from(exposure),
      'Float64 elevation': Float64Array.from(elevation)
    },
    'Subtraction'
  );
  const filled = await runRaster('raster-fill', createInput(createLayer(dataset, 'gpu')), {
    field: 'Exposure'
  });
  const [reloaded] = loadLayers(saveLayers([createLayer(filled, 'published')]));
  const zones = createLayer(
    {name: 'Zones', features: [createRectangle([-0.5, -0.5, 2.5, 1.5])]},
    'zones'
  );
  const input = createInput(reloaded, reloaded.features.map((_, row) => row).reverse(), [zones]);
  const runInWorker = async (id: string, overrides: ToolValues) => {
    const tool = rasterTools.find(tool => tool.id === id)!;
    const values = getToolDefaults(tool, input, overrides);
    const projected = structuredClone(projectWorkerInput(tool, {...input, values, signal}));
    return tool.run({...restoreWorkerInput(projected), signal});
  };
  const settings = {population: 'residents', threshold: 0.7, zones: zones.id};
  const exposureReport = await runInWorker('raster-zones', {...settings, field: 'Exposure'});
  expect(exposureReport.features[0].properties).toMatchObject({
    'Above threshold': 2,
    'Exposed population': 20
  });
  const doubleReport = await runInWorker('raster-zones', {...settings, field: 'Float64 exposure'});
  expect(doubleReport.features[0].properties).toMatchObject({
    'Above threshold': 2,
    'Exposed population': 20
  });
  const fillReport = await runInWorker('raster-zones', {...settings, field: 'Filled'});
  expect(fillReport.features[0].properties).toMatchObject({
    'Above threshold': 2,
    'Exposed population': 20
  });
  const contourSettings = {mode: 'single', level: 0.1};
  await expect(
    runInWorker('raster-contours', {...contourSettings, field: 'Elevation'})
  ).rejects.toThrow(/No contour/);
  await expect(
    runInWorker('raster-contours', {...contourSettings, field: 'Float64 elevation'})
  ).rejects.toThrow(/No contour/);
});

it('retains each vertex’s comparison precision through publication, filtering and reload', async () => {
  const features = [1, 0].flatMap(latitude =>
    [0, 1].map(longitude => createPoint(longitude, latitude, {residents: 10}))
  );
  const source = createInput(createLayer({name: 'Source', features}, 'source'));
  const threshold = 0.7;
  const sample = Math.fround(threshold);
  const dataset = rasterResult(
    {...source, values: {}, signal: new AbortController().signal},
    getGrid(source),
    'Mixed readback',
    'Measurement',
    {Measurement: Float64Array.of(sample, sample, sample, 0.8)},
    'Mixed observations',
    'Viridis',
    {Measurement: [0]}
  );
  const published = createLayer(
    {...dataset, features: [...dataset.features].reverse()},
    'readback'
  );
  const filled = await runRaster('raster-fill', createInput(published), {field: 'Measurement'});
  const [reloaded] = loadLayers(saveLayers([createLayer(filled, 'filled')]));
  const zone = createLayer(
    {name: 'Zone', features: [createRectangle([-0.5, -0.5, 1.5, 1.5])]},
    'zone'
  );
  const input = createInput(reloaded, undefined, [zone]);
  expect(getGrid(input).float32Cells).toEqual({Measurement: [0], Filled: [0]});
  const exposure = await runRaster('raster-zones', input, {
    field: 'Filled',
    population: 'residents',
    zones: zone.id,
    threshold
  });
  expect(exposure.features[0].properties).toMatchObject({
    'Above threshold': 4,
    'Exposed population': 40
  });
  const contour = await runRaster('raster-contours', input, {
    field: 'Filled',
    mode: 'single',
    level: threshold
  });
  const geometry = contour.features[0].geometry;
  expect(geometry.type).toBe('MultiLineString');
  if (geometry.type !== 'MultiLineString') throw new Error('Expected contour segments.');
  expect(geometry.coordinates).toHaveLength(2);
  for (const segment of geometry.coordinates) expect(segment).toContainEqual([0, 1]);
  const bottomEdge = geometry.coordinates.flat().find(([, latitude]) => latitude === 0);
  expect(bottomEdge?.[0]).toBe(0);
});

it('publishes the requested level so a CPU contour survives filtering at that level', async () => {
  const layer = createLayer(
    {
      name: 'Calculated raster',
      features: [1, 0].flatMap(latitude =>
        [0, 1].map(longitude => createPoint(longitude, latitude, {Calculated: longitude * 2}))
      ),
      summary: [{label: 'float32Fields', value: '["Calculated"]'}]
    },
    'calculated'
  );
  const level = 0.7;
  const contours = await runRaster('raster-contours', createInput(layer), {
    field: 'Calculated',
    mode: 'single',
    level
  });
  const [feature] = contours.features;
  expect(feature.properties).toMatchObject({Level: level, Segments: 2});
  if (feature.geometry.type !== 'MultiLineString') throw new Error('Expected contour segments.');
  for (const [longitude] of feature.geometry.coordinates.flat()) expect(longitude).toBe(level / 2);
  const reopened = createLayer(contours, 'contours');
  const filter = processingTools.find(tool => tool.id === 'filter')!;
  const filtered = await runTool(filter, {
    ...createInput(reopened),
    engine: 'CPU',
    values: {field: 'Level', operator: 'atLeast', value: String(level)},
    signal: new AbortController().signal
  });
  expect(filtered.features).toEqual(contours.features);
});

it.each([
  {measurements: [1e16, 1, -1e16], expected: 1},
  {measurements: [1e16, -1e16, 1], expected: 1},
  {measurements: [-1e16, -3, 1e16], expected: -3}
])('compensates point-cell and zone sums for $measurements', async ({measurements, expected}) => {
  const samples = createLayer(
    {
      name: 'Cell measurements',
      features: [
        ...measurements.map(value => createPoint(0, 0, {value})),
        createPoint(2, 2, {value: 7})
      ]
    },
    'points'
  );
  for (const statistic of ['sum', 'mean', 'min', 'max', 'count']) {
    const raster = await runRaster('rasterize-points', createInput(samples), {
      field: 'value',
      width: 2,
      height: 2,
      statistic
    });
    expect(raster.summary?.some(entry => entry.label === 'grid')).toBe(true);
    const cell = raster.features.find(feature => feature.properties['Sample count'] === 3);
    const results: Record<string, number> = {
      sum: expected,
      mean: expected / 3,
      min: -1e16,
      max: 1e16,
      count: 3
    };
    expect(cell?.properties['Cell value']).toBe(results[statistic]);
  }
  const measuredGrid = createLayer(
    {
      name: 'Measured grid',
      features: pointGrid.map((feature, index) => ({
        ...feature,
        properties: {value: measurements[index] ?? null}
      }))
    },
    'measured'
  );
  const zone = createLayer(
    {
      name: 'Zone',
      features: [createRectangle([-0.5, -0.5, 2.5, 1.5])]
    },
    'zone'
  );
  const report = await runRaster('raster-zones', createInput(measuredGrid, undefined, [zone]), {
    zones: zone.id
  });
  expect(report.features[0].properties).toMatchObject({
    'Observed cells': 3,
    'Zone sum': expected,
    'Zone mean': expected / 3,
    'Zone minimum': -1e16,
    'Zone maximum': 1e16
  });
});

it('reports raster and zone accumulation overflow', async () => {
  const samples = createLayer(
    {
      name: 'Samples',
      features: [
        createPoint(0, 0, {value: 1e308}),
        createPoint(0, 0, {value: 1e308}),
        createPoint(2, 2, {value: 1})
      ]
    },
    'samples'
  );
  await expect(
    runRaster('rasterize-points', createInput(samples), {
      field: 'value',
      statistic: 'sum',
      width: 2,
      height: 2
    })
  ).rejects.toThrow(/sum exceeds numeric range/i);
  const measuredGrid = createLayer(
    {
      name: 'Measured grid',
      features: pointGrid.map(feature => ({...feature, properties: {value: 1e308}}))
    },
    'measurements'
  );
  const zone = createLayer(
    {
      name: 'Zone',
      features: [createRectangle([-0.5, -0.5, 2.5, 1.5])]
    },
    'zone'
  );
  await expect(
    runRaster('raster-zones', createInput(measuredGrid, undefined, [zone]), {
      zones: zone.id
    })
  ).rejects.toThrow('Zone sum exceeds numeric range.');
});

it('keeps empty trailing zones without querying them after all selected pixels are assigned', async () => {
  const source = createLayer({name: 'Measurements', features: pointGrid}, 'source');
  const covering = createRectangle([-0.5, -0.5, 2.5, 1.5]);
  const zones = createLayer({name: 'Zones', features: [covering, covering, covering]}, 'zones');
  const ranges = vi.spyOn(KDBush.prototype, 'range');
  try {
    const report = await runRaster('raster-zones', createInput(source, undefined, [zones]), {
      zones: zones.id
    });
    expect(ranges).toHaveBeenCalledTimes(1);
    expect(report.features.map(feature => feature.properties['Assigned cells'])).toEqual([6, 0, 0]);
    expect(report.features.map(feature => feature.properties['Zone sum'])).toEqual([
      30,
      null,
      null
    ]);
  } finally {
    ranges.mockRestore();
  }
});

it('stops repeated zone-candidate work while a selected center remains unassigned', async () => {
  const features = Array.from({length: 5000}, (_, index) =>
    createPoint(index % 100, Math.floor(index / 100), {value: 1})
  );
  const source = createLayer({name: 'Measurements', features}, 'source');
  const enclosing = createRectangle([-0.5, -0.5, 99.5, 49.5]);
  if (enclosing.geometry.type !== 'Polygon') throw new Error('Expected a rectangle.');
  enclosing.geometry.coordinates.push([
    [98.75, 48.75],
    [98.75, 49.25],
    [99.25, 49.25],
    [99.25, 48.75],
    [98.75, 48.75]
  ]);
  const zones = createLayer(
    {
      name: 'Zones with holes',
      features: Array.from({length: 1001}, () => enclosing)
    },
    'zones'
  );
  await expect(
    runRaster('raster-zones', createInput(source, undefined, [zones]), {
      zones: zones.id
    })
  ).rejects.toThrow(/five million potential cell-center matches/);
});

it('publishes CPU zone grids with inherited precision and clears overwritten metrics', async () => {
  const source = createLayer({name: 'Source', features: pointGrid}, 'source');
  const zones = createInput(
    createLayer(
      {
        name: 'Zone grid',
        features: Array.from(
          {length: 3},
          (_, index): MapFeature => ({
            type: 'Feature',
            geometry: gridPolygon([-0.5, -0.5, 2.5, 1.5], 3, 1, index),
            properties: {}
          })
        )
      },
      'zones'
    )
  );
  const previous = rasterResult(
    {...zones, values: {}, signal: new AbortController().signal},
    getGrid(zones),
    'Previous summaries',
    'Zone sum',
    {
      'Zone sum': Float32Array.of(3, 3, 3),
      'Zone mean': Float64Array.of(3, 3, 3),
      'Original sample': Float32Array.of(0.7, 0.7, 0.7),
      'Mixed sample': Float64Array.of(Math.fround(0.7), 0.7, 0.7)
    },
    'Mixed observations',
    'Viridis',
    {'Zone mean': [0], 'Mixed sample': [0]}
  );
  const prior = createLayer(previous, 'prior');
  const report = await runRaster('raster-zones', createInput(source, undefined, [prior]), {
    zones: prior.id
  });
  const [reloaded] = loadLayers(saveLayers([createLayer(report, 'reloaded')]));
  expect(getGrid(createInput(reloaded))).toMatchObject({
    width: 3,
    height: 1,
    float32Bands: ['Original sample'],
    float32Cells: {'Mixed sample': [0]}
  });
  expect(reloaded.features.map(feature => feature.properties['Zone sum'])).toEqual([2, 10, 18]);
});

it.each([
  false,
  true
])('preserves copied precision on irregular CPU zone results (automatic fallback = %s)', async automatic => {
  const sample = Math.fround(0.7);
  const source = createLayer({name: 'Raster', features: pointGrid}, 'source');
  const covering: MapFeature = {
    type: 'Feature',
    geometry: {
      type: 'Polygon',
      coordinates: [
        [
          [-2, -2],
          [5, -2],
          [1, 5],
          [-2, -2]
        ]
      ]
    },
    properties: {Retained: sample, 'Zone sum': sample}
  };
  const detailed: MapFeature = {
    type: 'Feature',
    geometry: {
      type: 'Polygon',
      coordinates: [
        [
          ...Array.from({length: 250_001}, (_, index) => [5 + index / 250_000, 5]),
          [6, 6],
          [5, 6],
          [5, 5]
        ]
      ]
    },
    properties: {}
  };
  const zones = createLayer(
    {
      name: 'Irregular zones',
      features: automatic ? [covering, detailed] : [covering],
      summary: [{label: 'float32Fields', value: '["Retained","Zone sum"]'}]
    },
    'zones'
  );
  const createBuffer = vi.fn(() => {
    throw new Error('CPU zone fallback allocated a GPU buffer.');
  });
  const device = {type: 'webgpu', isLost: false, createBuffer} as unknown as Device;
  const tool = processingTools.find(tool => tool.id === 'raster-zones')!;
  const input = createInput(source, undefined, [zones]);
  const signal = new AbortController().signal;
  const result = await runTool(tool, {
    ...input,
    signal,
    device,
    ...(automatic ? {} : {engine: 'CPU' as const}),
    values: getToolDefaults(tool, input, {zones: zones.id, field: 'value'})
  });
  if (automatic)
    expect(result.summary).toContainEqual({
      label: 'Engine selection',
      value: 'WebGPU does not support these inputs. Ran on CPU.'
    });
  expect(createBuffer).not.toHaveBeenCalled();
  const published = createLayer(result, 'published');
  expect(published.summary).toContainEqual({label: 'Engine', value: 'CPU'});
  expect(published.summary?.some(item => item.label === 'grid')).toBe(false);
  expect(published.summary).toContainEqual({label: 'float32Fields', value: '["Retained"]'});
  const filtered = await runTool(processingTools.find(tool => tool.id === 'filter')!, {
    ...createInput(published),
    engine: 'CPU',
    signal,
    values: {field: 'Retained', operator: 'atLeast', value: '0.7'}
  });
  expect(filtered.features).toEqual([published.features[0]]);
});

it('carries float32 provenance on GPU change bands and aligned earlier bands', async () => {
  const source = createInput(createLayer({name: 'Source', features: pointGrid}, 'source'));
  const sourceGrid = getGrid(source);
  const signal = new AbortController().signal;
  const stored = Float32Array.of(0.7, 0.2, 0.2, 0.7, 0.2, 0.2);
  const previous = rasterResult(
    {...source, values: {}, signal},
    sourceGrid,
    'Readback',
    'Earlier value',
    {'Earlier value': stored},
    'Band math'
  );
  const earlier = createLayer(previous, 'earlier');
  const comparison = {
    ...createInput(source.layer, undefined, [earlier]),
    values: {before: earlier.id, earlier: 'Earlier value', field: 'value', threshold: 0.7},
    signal
  };
  const aligned = getAlignedBand(comparison, sourceGrid);
  const difference = Float64Array.from(stored);
  const flags = Float32Array.of(1, 0, 0, 1, 0, 0);
  const dataset = await changeResult(comparison, sourceGrid, aligned, difference, flags);
  const published = createInput(createLayer(dataset, 'published-change'));
  expect(getGrid(published).float32Bands).toEqual(['Change', 'Changed', 'Earlier']);
  const cpu = await changeResult(comparison, sourceGrid, aligned, difference);
  expect(getGrid(createInput(createLayer(cpu, 'cpu-change'))).float32Bands).toEqual(['Earlier']);
});

it('remaps mixed earlier-band precision onto the later raster’s cell indices', async () => {
  const earlier = createInput(createLayer({name: 'Earlier', features: pointGrid}, 'before'));
  const signal = new AbortController().signal;
  const dataset = rasterResult(
    {...earlier, values: {}, signal},
    getGrid(earlier),
    'Mixed earlier band',
    'Measurement',
    {Measurement: Float64Array.of(1, 2, 3, 4, 5, 6)},
    'Mixed observations',
    'Viridis',
    {Measurement: [1, 5]}
  );
  const earlierLayer = createLayer(dataset, 'earlier');
  const laterLayer = createLayer(
    {name: 'Later window', features: [1, 2, 4, 5].map(row => pointGrid[row])},
    'later'
  );
  const output = await runRaster(
    'raster-change',
    createInput(laterLayer, undefined, [earlierLayer]),
    {
      before: earlierLayer.id,
      earlier: 'Measurement',
      field: 'value'
    }
  );
  const published = createInput(createLayer(output, 'published'));
  expect(getGrid(published).float32Cells).toEqual({Earlier: [0, 3]});
});

it('uses the original decimal center for first-zone ownership in summaries and redistribution', async () => {
  const features = [1, 0].flatMap(latitude =>
    [0, 0.1, 0.2].map(longitude =>
      createPoint(longitude, latitude, {
        value: Number(longitude === 0.1 && latitude === 1)
      })
    )
  );
  const density = createLayer({name: 'Density', features}, 'density');
  const westZone = createRectangle([0, -0.5, 0.1, 1.5], {name: 'West'});
  const eastZone = createRectangle([0.1, -0.5, 0.2, 1.5], {name: 'East'});
  const source = createLayer(
    {name: 'Totals', features: [createRectangle([0, 0.6, 0.2, 1.4], {total: 100})]},
    'totals'
  );
  const transfer = transferTools.find(tool => tool.id === 'dasymetric-redistribution')!;
  for (const ordered of [
    [westZone, eastZone],
    [eastZone, westZone]
  ]) {
    const zones = createLayer({name: 'Zones', features: ordered}, 'zones');
    const summary = await runRaster('raster-zones', createInput(density, undefined, [zones]), {
      field: 'value',
      zones: zones.id
    });
    expect(summary.features.map(feature => feature.properties['Zone sum'])).toEqual([1, 0]);
    expect(summary.features.map(feature => feature.properties['Assigned cells'])).toEqual([4, 2]);

    const redistribution = await executeTool(transfer, {
      ...createInput(source, undefined, [zones, density]),
      values: {
        field: 'total',
        target: zones.id,
        ancillary: density.id,
        density: 'value',
        ledger: false
      },
      signal: new AbortController().signal
    });
    expect(redistribution.features.map(feature => feature.properties['transferred'])).toEqual([
      100, 0
    ]);
  }
});

it('reports known zero exposed population and distinguishes cells without paired measurements', async () => {
  const layer = createLayer(
    {
      name: 'Measurements',
      features: [1, 0].flatMap(latitude => [
        createPoint(0, latitude, {value: 4, residents: 0}),
        createPoint(1, latitude, {value: null, residents: 10})
      ])
    },
    'measurements'
  );
  const zones = createLayer(
    {
      name: 'Zones',
      features: [createRectangle([-0.5, -0.5, 0.5, 1.5]), createRectangle([0.5, -0.5, 1.5, 1.5])]
    },
    'zones'
  );
  const report = await runRaster('raster-zones', createInput(layer, undefined, [zones]), {
    field: 'value',
    population: 'residents',
    zones: zones.id,
    threshold: 2
  });
  expect(report.features[0].properties).toMatchObject({
    'Total population': 0,
    'Observed population': 0,
    'Exposed population': 0,
    'Exposed share (%)': null
  });
  expect(report.features[1].properties).toMatchObject({
    'Total population': 20,
    'Exposed population': null,
    'Exposed share (%)': null
  });
});
