// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {createLayer} from '../src/workspace/session';
import {packPointPositions, packPolygonRings} from '../src/workspace/processing/gpu/pack';
import {processingTools, runTool} from '../src/workspace/processing/registry';
import {gridPolygon} from '../src/workspace/processing/raster-grid';

const areas = createLayer(
  {
    name: 'Areas',
    features: [
      {
        type: 'Feature',
        geometry: gridPolygon([0, 0, 1, 1], 1, 1, 0),
        properties: {}
      }
    ]
  },
  'areas'
);

it('rejects cross-layer float32 collisions at a polygon vertex', () => {
  const points = createLayer(
    {
      name: 'Sample',
      features: [
        {
          type: 'Feature',
          geometry: {type: 'Point', coordinates: [1 + 1e-10, 0]},
          properties: {}
        }
      ]
    },
    'points'
  );
  const originals = new Map<string, readonly number[]>();
  const input = {rows: [0], layers: [areas, points]};
  const data = packPolygonRings({...input, layer: areas, kind: areas.kind}, undefined, originals);
  expect(() =>
    packPointPositions({...input, layer: points, kind: points.kind}, data.origin, originals)
  ).toThrow(/coincide at float32/);
});

it('advertises polygon selection and keeps the CPU route available without a device', async () => {
  const target = {...areas, id: 'second'};
  const tool = processingTools.find(item => item.id === 'select-intersecting')!;
  const input = {
    layer: areas,
    layers: [areas, target],
    rows: [0],
    kind: areas.kind,
    values: {target: target.id}
  };
  expect(tool.engines!.WebGPU!.contributors).toContain('GPUSpatialPredicateJoin');
  expect(tool.engines!.WebGPU!.supports?.(input) ?? true).toBe(true);
  const result = await runTool(tool, {
    ...input,
    signal: new AbortController().signal
  });
  expect(result.summary).toContainEqual({label: 'Engine', value: 'CPU'});
  expect(result.features).toEqual(areas.features);
});
