// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {createLayer} from '../src/workspace/session';
import {processingTools, runTool} from '../src/workspace/processing/registry';
import {gridPolygon} from '../src/workspace/processing/raster-grid';

test('the browser worker loads the topology engine and clips only matching features', async () => {
  const layer = createLayer(
    {
      name: 'Selected strip',
      features: [0, 1].map(index => ({
        type: 'Feature' as const,
        geometry: gridPolygon([0, 0, 2, 1], 2, 1, index),
        properties: {index}
      }))
    },
    'strip'
  );
  const mask = createLayer(
    {
      name: 'Study area',
      features: [
        {type: 'Feature', geometry: gridPolygon([0.5, 0, 1.5, 1], 1, 1, 0), properties: {}}
      ]
    },
    'area'
  );
  const tool = processingTools.find(item => item.id === 'clip')!;
  const input = {
    layer,
    layers: [layer, mask],
    kind: layer.kind,
    rows: [1],
    values: {target: mask.id},
    engine: 'CPU' as const
  };
  const result = await runTool(tool, {...input, signal: new AbortController().signal});
  expect(result.summary).toContainEqual({label: 'Engine', value: 'CPU'});
  expect(result.features).toHaveLength(1);
  expect(result.features[0].properties['index']).toBe(1);
  expect(createLayer(result, 'clipped').bounds).toEqual([1, 0, 1.5, 1]);
  const controller = new AbortController();
  const pending = runTool(tool, {...input, signal: controller.signal});
  controller.abort();
  await expect(pending).rejects.toMatchObject({name: 'AbortError'});
}, 30000);

test('the CPU worker preserves field and grid precision through Rank, Extract and Filter', async () => {
  const limit = 0.2;
  const rounded = Math.fround(limit);
  const grid = {
    label: 'grid',
    value: JSON.stringify({
      width: 2,
      height: 1,
      spacing: [1, 1],
      firstCenter: [0, 0],
      float32Bands: ['band'],
      float32Cells: {mixed: [0]}
    })
  };
  const layer = createLayer(
    {
      name: 'Grid values',
      features: [rounded, 0.3].map((value, index) => ({
        type: 'Feature',
        geometry: {type: 'Point', coordinates: [index, 0]},
        properties: {value, band: value, mixed: value}
      })),
      summary: [grid, {label: 'float32Fields', value: JSON.stringify(['value'])}]
    },
    'values'
  );
  const rank = processingTools.find(tool => tool.id === 'rank')!;
  const extract = processingTools.find(tool => tool.id === 'extract')!;
  const filter = processingTools.find(tool => tool.id === 'filter')!;
  const settings = {
    engine: 'CPU' as const,
    signal: new AbortController().signal,
    kind: 'point' as const
  };
  const ranked = await runTool(rank, {
    ...settings,
    layer,
    layers: [layer],
    rows: [0, 1],
    values: {field: 'value'}
  });
  expect(ranked.summary).toContainEqual(grid);
  const rankedLayer = createLayer(ranked, 'ranked');
  const extracted = await runTool(extract, {
    ...settings,
    layer: rankedLayer,
    layers: [rankedLayer],
    rows: [0, 1],
    values: {}
  });
  expect(extracted.summary).toContainEqual(grid);
  const selected = createLayer(extracted, 'extracted');
  const filtered = await runTool(filter, {
    ...settings,
    layer: selected,
    layers: [selected],
    rows: [0, 1],
    values: {field: 'value', operator: 'atMost', value: String(limit)}
  });
  expect(filtered.features.map(feature => feature.properties['value'])).toEqual([rounded]);
  expect(filtered.summary).toContainEqual(grid);
}, 30000);

test('the CPU worker refreshes point join fields in either direction and counts spherical neighbors', async () => {
  const reading = Math.fround(0.1);
  const zones = createLayer(
    {
      name: 'Zones',
      features: [
        {
          type: 'Feature',
          geometry: gridPolygon([-1, -1, 1, 1], 1, 1, 0),
          properties: {label: 'kept', reading}
        }
      ],
      summary: [{label: 'float32Fields', value: '["reading"]'}]
    },
    'zones'
  );
  const points = createLayer(
    {
      name: 'Points',
      features: [
        [0, 0],
        [0.00893199910583217, 0.0008797251267183468],
        [2, 0]
      ].map(coordinates => ({
        type: 'Feature',
        geometry: {type: 'Point', coordinates},
        properties: {value: 10}
      }))
    },
    'points'
  );
  const signal = new AbortController().signal;
  const join = processingTools.find(item => item.id === 'join')!;
  const joinAreas = processingTools.find(item => item.id === 'join-areas')!;
  const filter = processingTools.find(item => item.id === 'filter')!;
  const distribution = processingTools.find(item => item.id === 'distribution-by-zone')!;
  const countWithinDistance = processingTools.find(item => item.id === 'count-within-distance')!;
  const numeric = await runTool(join, {
    layer: zones,
    layers: [zones, points],
    kind: 'polygon',
    rows: [0],
    values: {target: points.id, field: 'value'},
    engine: 'CPU',
    signal
  });
  expect(numeric.features[0].properties).toMatchObject({count: 2, sum: 20});
  const summarized = createLayer(numeric, 'summarized');
  const outside = createLayer({name: 'Outside', features: [points.features[2]]}, 'outside');
  const areaRecount = await runTool(join, {
    layer: summarized,
    layers: [summarized, outside],
    kind: 'polygon',
    rows: [0],
    values: {target: outside.id},
    engine: 'CPU',
    signal
  });
  const pointRecount = await runTool(joinAreas, {
    layer: points,
    layers: [points, summarized],
    kind: 'point',
    rows: [2],
    values: {target: summarized.id},
    engine: 'CPU',
    signal
  });
  expect(areaRecount.features[0].properties).toEqual({label: 'kept', reading, count: 0});
  expect(pointRecount.features[0].properties).toEqual({label: 'kept', reading, count: 0});
  const distributionResult = await runTool(distribution, {
    layer: zones,
    layers: [zones, points],
    kind: 'polygon',
    rows: [0],
    values: {target: points.id, field: 'value', lower: 25, upper: 75},
    engine: 'CPU',
    signal
  });
  for (const result of [areaRecount, pointRecount, distributionResult]) {
    const layer = createLayer(result, 'published');
    const filtered = await runTool(filter, {
      layer,
      layers: [layer],
      kind: 'polygon',
      rows: [0],
      values: {field: 'reading', operator: 'atMost', value: '0.1'},
      engine: 'CPU',
      signal
    });
    expect(filtered.features[0].properties['reading']).toBe(reading);
  }
  const neighbors = await runTool(countWithinDistance, {
    layer: points,
    layers: [points],
    kind: 'point',
    rows: [1, 0],
    values: {meters: 1000},
    engine: 'CPU',
    signal
  });
  expect(neighbors.features.map(feature => feature.properties['count'])).toEqual([2, 2]);
}, 30000);
