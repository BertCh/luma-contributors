// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, test} from 'vitest';
import type {MapFeature} from '../src/map/features';
import {gridPolygon} from '../src/workspace/processing/raster-grid';
import {getResultEngine, processingTools, runTool} from '../src/workspace/processing/registry';
import type {ToolRun, ToolValues} from '../src/workspace/processing/types';
import {runResidentTool} from '../src/workspace/resident-result';
import {
  createLayer,
  loadLayers,
  saveLayers,
  type MapDataset,
  type MapLayer
} from '../src/workspace/session';

const engines = ['CPU', 'WebGPU'] as const;
const cutoff = 0.7;
const boundary = Math.fround(cutoff);
const below = boundary + (cutoff - boundary) / 2;

async function requireDevice() {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Threshold pipeline tests require WebGPU.');
  return device;
}

function getTool(id: string) {
  const tool = processingTools.find(candidate => candidate.id === id);
  if (!tool) throw new Error('Missing tool ' + id);
  return tool;
}

function createRun(layer: MapLayer, values: ToolValues, device: Device, layers = [layer]): ToolRun {
  return {
    layer,
    rows: layer.features.map((_, row) => row),
    kind: layer.kind,
    layers,
    values,
    device,
    signal: new AbortController().signal
  };
}

async function publish(id: string, input: ToolRun, engine: (typeof engines)[number]) {
  const result = await runTool(getTool(id), {...input, engine});
  expect(getResultEngine(result)).toBe(engine);
  return result;
}

function reopen(dataset: MapDataset) {
  return loadLayers(saveLayers([createLayer(dataset, dataset.name)]))[0];
}

async function filterBoth(
  device: Device,
  dataset: MapDataset,
  field: string,
  expected: readonly number[],
  operator = 'atLeast',
  value = '0.7'
) {
  // The same published values may be reopened from formats without layer summaries.
  const layer = reopen({...dataset, summary: undefined});
  for (const engine of engines) {
    const result = await publish(
      'filter',
      createRun(layer, {field, operator, value}, device),
      engine
    );
    expect(result.features.map(feature => feature.properties[field])).toEqual(expected);
  }
}

function point(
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

function createSurface(name: string, values: readonly (number | null)[], polygons = false) {
  return createLayer(
    {
      name,
      features: values.map((reading, row) => ({
        ...point(0.005 + 0.01 * (row % 2), 0.015 - 0.01 * Math.floor(row / 2), {
          reading,
          key: 'cell-' + row
        }),
        ...(polygons && {geometry: gridPolygon([0, 0, 0.02, 0.02], 2, 2, row)})
      }))
    },
    name
  );
}

test('fill and Buffer carry an inclusive decimal threshold through either engine', async () => {
  const device = await requireDevice();
  const surface = createSurface('Surface', [0.7, null, boundary, null]);
  const filled = reopen(
    await publish(
      'raster-fill',
      createRun(surface, {field: 'reading', minimum: 1, passes: 2}, device),
      'WebGPU'
    )
  );
  for (const engine of engines) {
    const input = createRun(filled, {meters: 100}, device);
    const buffered = await publish('buffer', {...input, rows: [3, 0, 2, 1]}, engine);
    await filterBoth(device, buffered, 'Filled', [boundary, cutoff, boundary, boundary]);
  }
}, 120000);

test('a GPU ratio survives CPU and GPU DBSCAN publication', async () => {
  const device = await requireDevice();
  const layer = createLayer(
    {
      name: 'Clusters',
      features: [7, 6, 8].map((numerator, row) =>
        point(row * 0.001, 0, {numerator, denominator: 10})
      )
    },
    'clusters'
  );
  const calculated = reopen(
    await publish(
      'calculate',
      createRun(
        layer,
        {
          operator: 'divide',
          left: 'numerator',
          right: 'denominator',
          field: 'Ratio'
        },
        device
      ),
      'WebGPU'
    )
  );
  for (const engine of engines) {
    const clustered = await publish(
      'dbscan',
      createRun(calculated, {radius: 1, minimum: 2}, device),
      engine
    );
    await filterBoth(device, clustered, 'Ratio', [boundary, Math.fround(0.8)]);
  }
}, 120000);

function createMixedOrigins() {
  const computed = createLayer(
    {
      name: 'Computed',
      features: [point(0, 0, {key: 'a', reading: boundary})],
      summary: [{label: 'float32Fields', value: '["reading"]'}]
    },
    'computed'
  );
  const imported = createLayer(
    {
      name: 'Imported',
      features: [
        point(0.01, 0, {key: 'a', reading: below}),
        point(0.02, 0, {key: 'a', reading: 0.6})
      ]
    },
    'imported'
  );
  return {computed, imported};
}

test('attribute Join retains rounded lookup values through duplicate source keys', async () => {
  const device = await requireDevice();
  const {computed, imported} = createMixedOrigins();
  for (const engine of engines) {
    const joined = await publish(
      'join-attributes',
      createRun(
        imported,
        {
          field: 'key',
          foreign: 'key',
          target: computed.id,
          mode: 'left',
          duplicates: 'reject',
          ignoreCase: false
        },
        device,
        [imported, computed]
      ),
      engine
    );
    await filterBoth(device, joined, 'joined.reading', [boundary, boundary]);
  }
}, 120000);

test('both Merge input orders keep rounded values and exclude nearby imported doubles', async () => {
  const device = await requireDevice();
  const {computed, imported} = createMixedOrigins();
  for (const engine of engines) {
    for (const [first, second] of [
      [computed, imported],
      [imported, computed]
    ]) {
      const merged = await publish(
        'merge-layers',
        createRun(first, {target: second.id}, device, [first, second]),
        engine
      );
      await filterBoth(device, merged, 'reading', [boundary]);
      await filterBoth(device, merged, 'reading', [below, 0.6], 'below');
    }
  }
}, 120000);

test.each([
  'explode',
  'boundaries',
  'centers',
  'centroid'
])('%s retains copied values at the threshold after geometry changes', async id => {
  const device = await requireDevice();
  const surface = createSurface('Geometry', [boundary, below, 0.6, 0.8], true);
  const first = surface.features[0];
  const second = surface.features[3];
  if (first.geometry.type !== 'Polygon' || second.geometry.type !== 'Polygon')
    throw new Error('Missing polygon fixture.');
  const layer = createLayer(
    {
      ...surface,
      features:
        id === 'explode'
          ? [
              {
                ...first,
                geometry: {
                  type: 'MultiPolygon',
                  coordinates: [first.geometry.coordinates, second.geometry.coordinates]
                }
              },
              surface.features[2]
            ]
          : surface.features
    },
    'geometry'
  );
  for (const engine of engines) {
    const output = await publish(id, createRun(layer, {}, device), engine);
    await filterBoth(
      device,
      output,
      'reading',
      id === 'explode' ? [boundary, boundary] : [boundary, 0.8]
    );
  }
}, 120000);

test('polygon Clip and grouped Convex hull retain a calculated field at its decimal boundary', async () => {
  const device = await requireDevice();
  const source = createSurface('Overlay', [1, 2, 1, 2], true);
  const layer = createLayer(
    {
      ...source,
      features: source.features.map(feature => ({
        ...feature,
        properties: {...feature.properties, denominator: 10}
      }))
    },
    'overlay'
  );
  const calculated = reopen(
    await publish(
      'calculate',
      createRun(
        layer,
        {
          operator: 'divide',
          left: 'reading',
          right: 'denominator',
          field: 'ratio'
        },
        device
      ),
      'WebGPU'
    )
  );
  const target = createLayer(
    {
      name: 'Study area',
      features: [
        {
          type: 'Feature',
          geometry: gridPolygon([-0.005, -0.005, 0.025, 0.025], 1, 1, 0),
          properties: {}
        }
      ]
    },
    'study-area'
  );
  for (const engine of engines) {
    const clipped = await publish(
      'clip',
      createRun(calculated, {target: target.id}, device, [calculated, target]),
      engine
    );
    await filterBoth(
      device,
      clipped,
      'ratio',
      [Math.fround(0.2), Math.fround(0.2)],
      'above',
      '0.1'
    );
    const hull = await publish(
      'convex-hull',
      createRun(calculated, {field: 'ratio'}, device),
      engine
    );
    await filterBoth(device, hull, 'ratio', [Math.fround(0.1)], 'atMost', '0.1');
  }
}, 120000);

test('CPU, ordinary WebGPU and resident Rank use the same inclusive and strict decimal boundary', async () => {
  const device = await requireDevice();
  const source = createSurface('Ranking', [1, 2, 3, 4]);
  const input = createRun(source, {field: 'reading'}, device);
  const ordinary = [await publish('rank', input, 'CPU'), await publish('rank', input, 'WebGPU')];
  const resident = await runResidentTool(getTool('rank'), input);
  try {
    for (const ranked of [...ordinary, await resident.materialize()]) {
      const field = ranked.style?.field;
      if (!field) throw new Error('Missing published rank field.');
      await filterBoth(device, ranked, field, [1, 2, 3, 4], 'atLeast', '1.00000001');
      await filterBoth(device, ranked, field, [2, 3, 4], 'above', '1.00000001');
    }
  } finally {
    resident.destroy();
  }
}, 120000);

test('buffered zones retain their threshold measurement through dwell and zonal tools', async () => {
  const device = await requireDevice();
  const layer = createSurface('Zone centers', [boundary, below, 0.6, 0.8]);
  const buffered = await publish('buffer', createRun(layer, {meters: 200}, device), 'WebGPU');
  const zones = reopen(buffered);
  const tracks = createLayer(
    {
      name: 'Stops',
      features: [0, 60, 120].map(second =>
        point(0.005, 0.015, {track: 'van', timestamp: 1735689600 + second})
      )
    },
    'tracks'
  );
  for (const engine of engines) {
    const dwell = await publish(
      'fleet-dwell',
      createRun(
        tracks,
        {
          track: 'track',
          time: 'timestamp',
          unit: 'seconds',
          gap: 5,
          slow: 0.3,
          minutes: 1,
          zones: zones.id
        },
        device,
        [tracks, zones]
      ),
      engine
    );
    await filterBoth(device, dwell, 'reading', [boundary, 0.8]);
    const raster = createSurface('Analysis grid', [1, 2, 3, 4], true);
    const zonal = await publish(
      'raster-zones',
      createRun(
        raster,
        {
          field: 'reading',
          zones: zones.id,
          threshold: 0
        },
        device,
        [raster, zones]
      ),
      engine
    );
    await filterBoth(device, zonal, 'reading', [boundary, 0.8]);
  }
}, 120000);

test('an explicit 0.7 Contour level survives later filtering on both engines', async () => {
  const device = await requireDevice();
  const input = createRun(
    createSurface('Contour', [0, 2, 0, 2], true),
    {
      field: 'reading',
      level: cutoff,
      mode: 'single'
    },
    device
  );
  for (const engine of engines) {
    const contours = await publish('raster-contours', input, engine);
    await filterBoth(device, contours, 'Level', [engine === 'CPU' ? cutoff : boundary]);
  }
}, 120000);

test('a paired GPU brush handles singleton exceptions, intervening doubles and exact date bounds', async () => {
  const device = await requireDevice();
  const {createMapRangeSession} = await import('../src/workspace/gpu-filter');
  const time = 1735689600000;
  const roundedTime = Math.fround(time);
  const values = [boundary, below, cutoff, cutoff, 0.8, boundary];
  const session = await createMapRangeSession(device, {
    values,
    secondaryValues: [time, time, time, roundedTime, time, time]
  });
  try {
    const selected = session.run({
      minimum: cutoff,
      maximum: cutoff,
      secondary: {minimum: time, maximum: time, exact: true}
    });
    expect(Array.from(await selected.readRows())).toEqual([0, 2, 5]);
    const strict = session.run({
      maximum: cutoff,
      excludeMaximum: true,
      secondary: {minimum: time, maximum: time, exact: true}
    });
    expect(Array.from(await strict.readRows())).toEqual([1]);
    const cleared = session.run({minimum: cutoff, maximum: cutoff});
    expect(Array.from(await cleared.readRows())).toEqual([0, 2, 3, 5]);
  } finally {
    session.destroy();
  }
}, 120000);
