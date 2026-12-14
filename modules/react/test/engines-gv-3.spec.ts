// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import type {MapFeature} from '../src/map/features';
import checkValidity from '../src/workspace/processing/gpu/check-validity';
import repair from '../src/workspace/processing/gpu/repair';
import selectIntersecting from '../src/workspace/processing/gpu/select-intersecting';
import {gridPolygon} from '../src/workspace/processing/raster-grid';
import {processingTools, runTool} from '../src/workspace/processing/registry';
import type {ToolRun} from '../src/workspace/processing/types';
import {overlayTools} from '../src/workspace/processing/vector-overlay';
import {createLayer, type MapDataset, type MapLayer} from '../src/workspace/session';

function feature(geometry: MapFeature['geometry'], sample: number | null): MapFeature {
  return {type: 'Feature', geometry, properties: {sample}};
}

function rectangle(west: number, south: number, east: number, north: number) {
  return [
    [west, south],
    [east, south],
    [east, north],
    [west, north],
    [west, south]
  ];
}

async function createInput(layer: MapLayer, target?: MapLayer): Promise<ToolRun> {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('The engine parity specs require WebGPU.');
  return {
    device,
    layer,
    kind: layer.kind,
    rows: layer.features.map((_, row) => row),
    layers: target ? [layer, target] : [layer],
    values: target ? {target: target.id} : {},
    signal: new AbortController().signal
  };
}

function runCPU(id: string, input: ToolRun) {
  const tool = overlayTools.find(entry => entry.id === id);
  if (!tool) throw new Error('Unknown test tool ' + id);
  return tool.run({...input, engine: 'CPU', device: undefined});
}

function polygonArea(geometry: MapFeature['geometry']) {
  const area = (ring: number[][]) =>
    Math.abs(
      ring.slice(1).reduce((sum, [longitude, latitude], index) => {
        const previous = ring[index];
        return sum + previous[0] * latitude - longitude * previous[1];
      }, 0)
    ) / 2;
  const parts =
    geometry.type === 'Polygon'
      ? [geometry.coordinates]
      : geometry.type === 'MultiPolygon'
        ? geometry.coordinates
        : [];
  return parts.reduce(
    (sum, [shell, ...holes]) =>
      sum + area(shell) - holes.reduce((total, ring) => total + area(ring), 0),
    0
  );
}

const BOW_TIE: MapFeature['geometry'] = {
  type: 'Polygon',
  coordinates: [
    [
      [0, 0],
      [2, 2],
      [0, 2],
      [2, 0],
      [0, 0]
    ]
  ]
};

it('reports validity on mixed features with CPU-compatible fields and names GPU-specific issues', async () => {
  const input = await createInput(
    createLayer(
      {
        name: 'Validity',
        features: [
          feature(
            {
              type: 'MultiPoint',
              coordinates: [
                [1, 2],
                [1, 2]
              ]
            },
            null
          ),
          feature(BOW_TIE, 1),
          feature(
            {
              type: 'MultiLineString',
              coordinates: [
                [
                  [0, 0],
                  [1, 1]
                ],
                [
                  [3, 3],
                  [4, 4]
                ]
              ]
            },
            2
          ),
          feature(
            {
              type: 'Polygon',
              coordinates: [rectangle(0, 0, 6, 6), rectangle(1, 1, 5, 5), rectangle(2, 2, 4, 4)]
            },
            3
          ),
          feature(
            {
              type: 'Polygon',
              coordinates: [
                [
                  [0, 0],
                  [4, 4],
                  [3, 3 + 1e-8],
                  [0, 0]
                ]
              ]
            },
            4
          )
        ]
      },
      'validity'
    )
  );
  const cpu = await runCPU('check-validity', input);
  const gpu = await checkValidity.run({...input, engine: 'WebGPU'});
  expect(gpu.name).toBe(cpu.name);
  expect(gpu.style).toEqual(cpu.style);
  expect(gpu.summary).toEqual(cpu.summary);
  expect(gpu.source).toContain('WebGPU (GPUGeometryValidity)');
  expect(gpu.features.map(row => row.geometry)).toEqual(
    input.layer.features.map(row => row.geometry)
  );
  expect(gpu.features.map(row => row.properties['invalid'])).toEqual([0, 1, 0, 0, 1]);
  expect(cpu.features.map(row => row.properties['invalid'])).toEqual([0, 1, 0, 1, 0]);
  expect(gpu.features[0].properties).toEqual({sample: null, invalid: 0, validityIssue: null});
  expect(gpu.features[1].properties['validityIssue']).toBe('Ring self-intersection');
  expect(cpu.features[1].properties['validityIssue']).toMatch(/intersection.*point/i);
}, 120000);

it('marks collapsed shells and holes invalid while accepting a repeated vertex', async () => {
  const collapsedRing = [
    [1, 1],
    [1, 1],
    [1, 1],
    [1, 1]
  ];
  const repeatedRing = [
    [0, 0],
    [4, 0],
    [4, 0],
    [4, 4],
    [0, 4],
    [0, 0]
  ];
  const layer = createLayer(
    {
      name: 'Ring validity',
      features: [
        feature({type: 'Polygon', coordinates: [collapsedRing]}, 0),
        feature(
          {
            type: 'MultiPolygon',
            coordinates: [[rectangle(-4, -4, -2, -2)], [rectangle(0, 0, 4, 4), collapsedRing]]
          },
          1
        ),
        feature({type: 'Polygon', coordinates: [repeatedRing]}, null)
      ]
    },
    'ring-validity'
  );
  const input = await createInput(layer);
  const cpu = await runCPU('check-validity', input);
  const gpu = await checkValidity.run(input);
  expect(cpu.features.map(row => row.properties['invalid'])).toEqual([1, 1, 0]);
  expect(gpu.features.map(row => row.properties['invalid'])).toEqual([1, 1, 0]);
  expect(gpu.features.map(row => row.properties['validityIssue'])).toEqual([
    'Too few points in geometry component',
    'Too few points in geometry component',
    null
  ]);

  const query = createLayer(
    {
      name: 'Inside shell',
      features: [feature({type: 'Point', coordinates: [3, 3]}, null)]
    },
    'inside-shell'
  );
  const target = createLayer(
    {name: 'Collapsed hole', features: [layer.features[1]]},
    'collapsed-hole'
  );
  const selection = await createInput(query, target);
  await expect(runCPU('select-intersecting', selection)).rejects.toThrow('Invalid geometry');
  await expect(selectIntersecting.run(selection)).rejects.toThrow('Invalid or uncertain geometry');
}, 120000);

it('repairs polygon faces, preserves attributes and distinguishes even–odd repair from buffer zero', async () => {
  const east = 1.123456789;
  const input = await createInput(
    createLayer(
      {
        name: 'Repair',
        features: [
          feature({type: 'Polygon', coordinates: [rectangle(0, 0, east, 1)]}, null),
          feature(BOW_TIE, 1),
          feature(
            {
              type: 'MultiPolygon',
              coordinates: [
                [rectangle(4, 4, 8, 8), rectangle(5, 5, 7, 7)],
                [rectangle(9, 4, 10, 5)]
              ]
            },
            2
          )
        ]
      },
      'repair'
    )
  );
  const cpu = await runCPU('repair', input);
  const gpu = await repair.run({...input, engine: 'WebGPU'});
  expect(gpu.name).toBe(cpu.name);
  expect(gpu.style).toEqual(cpu.style);
  expect(gpu.summary).toEqual(cpu.summary);
  expect(gpu.source).toContain('WebGPU (GPUMakeValid, GPUGeometryValidity)');
  expect(gpu.features.map(row => row.properties)).toEqual(cpu.features.map(row => row.properties));
  // Rebuilding the rectangle rounds its east edge while preserving area within 1e-7 square degrees.
  expect(
    Math.abs(polygonArea(gpu.features[0].geometry) - polygonArea(cpu.features[0].geometry))
  ).toBeLessThan(1e-7);
  expect(polygonArea(gpu.features[0].geometry)).toBe(Math.fround(east));
  expect(gpu.features[1].geometry.type).toBe('MultiPolygon');
  expect(polygonArea(gpu.features[1].geometry)).toBe(2);
  expect(polygonArea(cpu.features[1].geometry)).toBe(1);
  expect(polygonArea(gpu.features[2].geometry)).toBe(13);
  expect(polygonArea(cpu.features[2].geometry)).toBe(13);
  const repaired = createLayer(gpu, 'repaired');
  const checked = await runCPU('check-validity', {...input, layer: repaired});
  expect(checked.features.map(row => row.properties['invalid'])).toEqual([0, 0, 0]);
}, 120000);

it('refuses a face that collapses within the WebGPU repair tolerance', async () => {
  const input = await createInput(
    createLayer(
      {
        name: 'Tiny polygon',
        features: [feature({type: 'Polygon', coordinates: [rectangle(0, 0, 1e-10, 1e-10)]}, null)]
      },
      'tiny'
    )
  );
  const cpu = await runCPU('repair', input);
  expect(cpu.features.map(row => row.geometry)).toEqual(
    input.layer.features.map(row => row.geometry)
  );
  await expect(repair.run(input)).rejects.toThrow(/row 1.*choose CPU/i);
}, 120000);

it('repairs a 3 × 3 polygon coverage within the intersection and memory budgets', async () => {
  const features = Array.from({length: 9}, (_, index) => {
    const west = index % 3;
    const south = Math.floor(index / 3);
    return feature(
      {type: 'Polygon', coordinates: [rectangle(west, south, west + 1, south + 1)]},
      index
    );
  });
  const input = await createInput(createLayer({name: 'Coverage', features}, 'coverage'));
  const cpu = await runCPU('repair', input);
  const gpu = await repair.run(input);
  expect(gpu.features.map(row => row.properties)).toEqual(cpu.features.map(row => row.properties));
  const areas = gpu.features.map(row => polygonArea(row.geometry));
  expect(areas).toEqual(cpu.features.map(row => polygonArea(row.geometry)));
  expect(areas).toEqual(Array(9).fill(1));
}, 120000);

it('reports an error rather than publishing repaired faces that still share an edge', async () => {
  const input = await createInput(
    createLayer(
      {
        name: 'Adjacent parts',
        features: [
          feature(
            {
              type: 'MultiPolygon',
              coordinates: [[rectangle(0, 0, 2, 2)], [rectangle(2, 0, 4, 2)]]
            },
            null
          )
        ]
      },
      'adjacent'
    )
  );
  const cpu = await runCPU('repair', input);
  expect(polygonArea(cpu.features[0].geometry)).toBe(8);
  // A contributor that merges the faces can publish the repaired union directly.
  const gpu = await repair.run(input).catch((error: unknown) => {
    expect((error as Error).message).toMatch(/row 1.*choose CPU/i);
    return undefined;
  });
  if (gpu) {
    expect(polygonArea(gpu.features[0].geometry)).toBe(8);
    const repaired = createLayer(gpu, 'adjacent-repaired');
    const checked = await runCPU('check-validity', {...input, layer: repaired});
    expect(checked.features[0].properties['invalid']).toBe(0);
  }
}, 120000);

it('selects whole mixed features, including boundary contacts and multipart hits', async () => {
  const layer = createLayer(
    {
      name: 'Mixed',
      features: [
        feature(
          {
            type: 'LineString',
            coordinates: [
              [0, 3],
              [1, 2]
            ]
          },
          null
        ),
        feature({type: 'Point', coordinates: [8, 8]}, 1),
        feature(
          {
            type: 'MultiPoint',
            coordinates: [
              [8, 8],
              [2, 2]
            ]
          },
          2
        ),
        feature({type: 'Polygon', coordinates: [rectangle(3, 1, 5, 2)]}, 3)
      ]
    },
    'mixed'
  );
  const target = createLayer(
    {
      name: 'Boundary',
      features: [feature({type: 'Polygon', coordinates: [rectangle(1, 1, 3, 3)]}, null)]
    },
    'target'
  );
  const input = {...(await createInput(layer, target)), rows: [2, 1, 3, 0]};
  const cpu = await runCPU('select-intersecting', input);
  const gpu = await selectIntersecting.run({...input, engine: 'WebGPU'});
  expect(gpu.name).toBe(cpu.name);
  expect(gpu.style).toEqual(cpu.style);
  expect(gpu.summary).toEqual(cpu.summary);
  expect(gpu.source).toContain('GPUSpatialPredicateJoin');
  expect(gpu.features).toEqual(cpu.features);
  expect(gpu.features.map(row => row.properties['sample'])).toEqual([2, 3, null]);
  const empty = {...input, rows: [1]};
  await expect(runCPU('select-intersecting', empty)).rejects.toThrow('No features remain');
  await expect(selectIntersecting.run(empty)).rejects.toThrow('No features remain');
}, 120000);

it('shows how float32 can move a near-miss onto a sloped boundary', async () => {
  const layer = createLayer(
    {
      name: 'Near boundary',
      features: [
        feature({type: 'Point', coordinates: [1, 1]}, 0),
        feature({type: 'Point', coordinates: [2, 2 + 1e-8]}, 1)
      ]
    },
    'points'
  );
  const target = createLayer(
    {
      name: 'Sloped line',
      features: [
        feature(
          {
            type: 'LineString',
            coordinates: [
              [0, 0],
              [4, 4]
            ]
          },
          2
        )
      ]
    },
    'line'
  );
  const input = await createInput(layer, target);
  const cpu = await runCPU('select-intersecting', input);
  const gpu = await selectIntersecting.run(input);
  expect(cpu.features).toEqual([layer.features[0]]);
  expect(gpu.features).toEqual(layer.features);
}, 120000);

it('automatically selects on WebGPU at the pole and reports the engine that ran', async () => {
  const layer = createLayer(
    {
      name: 'Polar points',
      features: [
        feature({type: 'Point', coordinates: [11, 90]}, null),
        feature({type: 'Point', coordinates: [13, 89.5]}, 1)
      ]
    },
    'polar-points'
  );
  const target = createLayer(
    {
      name: 'Polar polygon',
      features: [feature({type: 'Polygon', coordinates: [rectangle(10, 89, 12, 90)]}, null)]
    },
    'polar-polygon'
  );
  const input = await createInput(layer, target);
  const cpu = await runCPU('select-intersecting', input);
  const tool = processingTools.find(entry => entry.id === 'select-intersecting')!;
  const gpu = await runTool(tool, input);
  expect(gpu.features).toEqual(cpu.features);
  expect(gpu.features).toEqual([layer.features[0]]);
  expect(gpu.summary).toContainEqual({label: 'Engine', value: 'WebGPU'});
  expect(gpu.source).toContain('WebGPU (GPUGeometryValidity, GPUSpatialPredicateJoin)');
}, 120000);

it('keeps source field precision through topology publishers and a downstream Filter', async () => {
  const grid = {
    label: 'grid',
    value: JSON.stringify({
      width: 2,
      height: 1,
      spacing: [1, 1],
      firstCenter: [0.5, 0.5],
      float32Cells: {Filled: [0]}
    })
  };
  const layer = createLayer(
    {
      name: 'Precision raster',
      summary: [grid],
      features: [0, 1].map(pixel => ({
        ...feature(gridPolygon([0, 0, 2, 1], 2, 1, pixel), null),
        id: 'cell-' + pixel,
        properties: {
          numerator: pixel + 1,
          denominator: 10,
          Filled: pixel === 1 ? (0.7 + Math.fround(0.7)) / 2 : Math.fround(0.7)
        }
      }))
    },
    'raster'
  );
  const calculate = processingTools.find(tool => tool.id === 'calculate')!;
  const filter = processingTools.find(tool => tool.id === 'filter')!;
  const input = await createInput(layer);
  const calculation = await runTool(calculate, {
    ...input,
    engine: 'WebGPU',
    values: {left: 'numerator', right: 'denominator', operator: 'divide', field: 'Ratio'}
  });
  expect(calculation.features[0].properties['Ratio']).toBe(Math.fround(0.1));
  const precision = {label: 'float32Fields', value: '["Ratio"]'};
  const calculated = createLayer(calculation, 'calculated');
  const target = createLayer(
    {
      name: 'Both cells',
      features: [feature({type: 'Polygon', coordinates: [rectangle(0, 0, 2, 1)]}, null)]
    },
    'target'
  );
  const selectedInput = {
    ...input,
    layer: calculated,
    layers: [calculated, target],
    rows: [1, 0],
    values: {target: target.id}
  };
  async function filterFeatures(dataset: MapDataset, values: ToolRun['values']) {
    const published = createLayer(dataset, 'topology-result');
    const filtered = await filter.engines!.CPU!.run({
      ...input,
      layer: published,
      layers: [published],
      rows: [0, 1],
      values
    });
    return filtered.features.map(row => row.id);
  }
  const selection = await selectIntersecting.run(selectedInput);
  const validity = await checkValidity.run(selectedInput);
  for (const published of [selection, validity]) {
    expect(published.summary).toEqual([grid, precision]);
    expect(
      await filterFeatures(published, {field: 'Ratio', operator: 'above', value: '0.1'})
    ).toEqual(['cell-1']);
    expect(
      await filterFeatures(published, {field: 'Filled', operator: 'atLeast', value: '0.7'})
    ).toEqual(['cell-0']);
  }
  const repaired = await repair.run(selectedInput);
  expect(repaired.summary).toEqual([precision]);
  expect(await filterFeatures(repaired, {field: 'Ratio', operator: 'above', value: '0.1'})).toEqual(
    ['cell-1']
  );
}, 120000);

it.each([
  {
    name: 'nested holes',
    coordinates: [rectangle(0, 0, 6, 6), rectangle(1, 1, 5, 5), rectangle(2, 2, 4, 4)]
  },
  {
    name: 'a hole crossing the shell through its vertices',
    coordinates: [
      rectangle(0, 0, 4, 4),
      [
        [2, 1],
        [4, 2],
        [5, 3],
        [4, 3],
        [2, 1]
      ]
    ]
  }
])('documents the CPU validity check required for $name before WebGPU selection', async ({
  name,
  coordinates
}) => {
  const layer = createLayer(
    {
      name: 'Point',
      features: [feature({type: 'Point', coordinates: [0, 0]}, null)]
    },
    'point'
  );
  const target = createLayer(
    {
      name,
      features: [feature({type: 'Polygon', coordinates}, null)]
    },
    'suspect-polygon'
  );
  const input = await createInput(layer, target);
  await expect(runCPU('select-intersecting', input)).rejects.toThrow('Invalid geometry');
  await expect(selectIntersecting.run(input)).resolves.toMatchObject({features: layer.features});
}, 120000);
