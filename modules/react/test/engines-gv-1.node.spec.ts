// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {NullDevice} from '@luma.gl/core/test-utils';
import {expect, it, vi} from 'vitest';
import type {MapFeature} from '../src/map/features';
import {compileAttributeQuery} from '../src/workspace/attributes';
import {createLayer, loadLayers, saveLayers} from '../src/workspace/session';
import centers from '../src/workspace/processing/gpu/centers';
import centroid from '../src/workspace/processing/gpu/centroid';
import interiorPoint from '../src/workspace/processing/gpu/interior-point';
import measure, {publishMeasurements} from '../src/workspace/processing/gpu/measure';
import {selectGeometryBatches} from '../src/workspace/processing/gpu/gv-1-admission';
import {
  groupPolygonParts,
  packGeometryBatch,
  publishGeometryPoints,
  readGeometryPoint,
  type GeometryPointReadback
} from '../src/workspace/processing/gpu/gv-1-geometry';
import {gridResult} from '../src/workspace/processing/points-grid';
import {getGrid, gridPolygon} from '../src/workspace/processing/raster-grid';
import type {ToolRun} from '../src/workspace/processing/types';
import {processingTools} from '../src/workspace/processing/tools';

const limits = {maxBufferSize: 128 * 1024 * 1024, maxStorageBufferBindingSize: 128 * 1024 * 1024};
const ring = [
  [100, 40],
  [104, 40],
  [104, 44],
  [100, 44],
  [100, 40]
];
const hole = [
  [101, 41],
  [102, 41],
  [102, 42],
  [101, 42],
  [101, 41]
];
const layer = createLayer(
  {
    name: 'Mixed',
    features: (
      [
        {
          type: 'MultiPoint',
          coordinates: [
            [179, 90],
            [-179, 89]
          ]
        },
        {
          type: 'MultiPolygon',
          coordinates: [
            [ring, hole],
            [ring.map(([longitude, latitude]) => [longitude + 8, latitude])]
          ]
        },
        {
          type: 'MultiLineString',
          coordinates: [
            [
              [100, 40],
              [102, 40]
            ],
            [
              [104, 40],
              [105, 41]
            ]
          ]
        }
      ] satisfies MapFeature['geometry'][]
    ).map(
      (geometry, index): MapFeature => ({
        type: 'Feature',
        id: index,
        geometry,
        properties: {value: index === 1 ? null : index}
      })
    )
  },
  'mixed'
);
const run: ToolRun = {
  layer,
  layers: [layer],
  kind: layer.kind,
  rows: [2, 0, 1],
  values: {},
  signal: new AbortController().signal
};

it('packs mixed rows in selection order and preserves multipart terminal offsets', () => {
  const {batches} = selectGeometryBatches(run, 'centers', limits);
  expect(batches).toEqual({
    point: {rows: [0], outputRows: [1]},
    polygon: {rows: [1], outputRows: [2]},
    line: {rows: [2], outputRows: [0]}
  });
  expect(packGeometryBatch({...run, rows: [0]}, 'point')).toMatchObject({
    origin: [179, 90],
    vertices: new Float32Array([0, 0, -358, -1]),
    featureOffsets: new Uint32Array([0, 2])
  });
  expect(packGeometryBatch({...run, rows: [1]}, 'polygon')).toMatchObject({
    origin: [100, 40],
    featureOffsets: new Uint32Array([0, 2]),
    polygonOffsets: new Uint32Array([0, 2, 3]),
    ringOffsets: new Uint32Array([0, 5, 10, 15])
  });
  expect(packGeometryBatch({...run, rows: [2]}, 'line', 'geographic')).toMatchObject({
    origin: [0, 0],
    vertices: new Float32Array([100, 40, 102, 40, 104, 40, 105, 41]),
    featureOffsets: new Uint32Array([0, 2]),
    lineOffsets: new Uint32Array([0, 2, 4])
  });
  expect(groupPolygonParts(new Uint32Array([0, 2, 3, 6]))).toEqual({
    partOffsets: new Uint32Array([0, 1, 2, 3, 4, 5, 6]),
    groups: new Uint32Array([0, 0, 1, 2, 2, 2]),
    groupCount: 3
  });
  expect(groupPolygonParts(new Uint32Array([0, 1, 2]))).toBeUndefined();
});

it('checks selection, vertex, device, memory, and label work limits before geometry packing', () => {
  expect(() => selectGeometryBatches({...run, rows: []}, 'centers', limits)).toThrow(
    /select at least/i
  );
  expect(() =>
    selectGeometryBatches({...run, rows: new Array(200_001).fill(0)}, 'centers', limits)
  ).toThrow(/200,000/);
  expect(centers.supports?.({...run, rows: new Array(200_001).fill(0)})).toBe(false);
  expect(() =>
    selectGeometryBatches({...run, rows: new Array(66_667).fill(1)}, 'measure', limits)
  ).toThrow(/vertex limit/);
  expect(measure.supports?.({...run, rows: new Array(66_667).fill(1)})).toBe(false);
  expect(() =>
    selectGeometryBatches(run, 'centroid', {...limits, maxStorageBufferBindingSize: 16})
  ).toThrow(/16-byte device buffer binding/);
  expect(() =>
    selectGeometryBatches({...run, rows: new Array(199_999).fill(2)}, 'centers', limits)
  ).toThrow(/32 MiB/);
  expect(centers.supports?.({...run, rows: new Array(199_999).fill(2)})).toBe(false);
  expect(() =>
    selectGeometryBatches({...run, rows: new Array(4_000).fill(1)}, 'interior-point', limits)
  ).toThrow(/cell–vertex check limit/);
  const dense = createLayer(
    {
      name: 'Dense ring',
      features: [
        {
          type: 'Feature',
          geometry: {type: 'Polygon', coordinates: [new Array<number[]>(15_000).fill([0, 0])]},
          properties: {}
        }
      ]
    },
    'dense'
  );
  expect(() =>
    selectGeometryBatches({...run, layer: dense, rows: [0]}, 'centroid', limits)
  ).toThrow(/same-feature segment pairs limit/);
  expect(centroid.supports?.({...run, layer: dense, rows: [0]})).toBe(false);
});

it('dispatches an ordinary over-budget label grid to CPU and keeps the exact WebGPU refusal', async () => {
  const width = 120;
  const height = 100;
  const region = createLayer(
    {
      name: 'Areas',
      features: Array.from({length: width * height}, (_, index) => ({
        type: 'Feature',
        id: index,
        geometry: gridPolygon([0, 0, 1.2, 1], width, height, index),
        properties: {}
      }))
    },
    'areas'
  );
  const input: ToolRun = {
    ...run,
    layer: region,
    layers: [region],
    kind: region.kind,
    rows: region.features.map((_, index) => index)
  };
  expect(interiorPoint.supports?.({...input, rows: input.rows.slice(0, 11_160)})).toBe(true);
  expect(interiorPoint.supports?.({...input, rows: input.rows.slice(0, 11_161)})).toBe(false);
  const tool = processingTools.find(({id}) => id === 'interior-point');
  if (!tool) throw new Error('Interior points must be registered.');
  await expect(tool.run({...input, engine: 'WebGPU'})).rejects.toThrow(
    /100 million cell–vertex check limit.*choose CPU/i
  );
  const result = await tool.run(input);
  expect(result.features).toHaveLength(width * height);
  expect(result.summary?.[0]).toEqual({label: 'Engine', value: 'CPU'});
  expect(result.summary?.[1]?.value).toContain('Ran on CPU.');
}, 20_000);

it('collects label precision and checks date-line edges during shared packing', () => {
  const packed = packGeometryBatch({...run, rows: [1]}, 'polygon', 'label');
  if (packed.geometryType !== 'polygons') throw new Error('Expected packed polygons.');
  expect(packed.clearanceLimits).toEqual([
    Math.fround(12 * 2 ** -22 + Math.hypot(100, 40) * Number.EPSILON)
  ]);
  const crossing = createLayer(
    {
      name: 'Date line',
      features: [
        {
          type: 'Feature',
          geometry: {
            type: 'MultiLineString',
            coordinates: [
              [
                [178, 0],
                [179, 0]
              ],
              [
                [-179, 0],
                [-178, 0]
              ]
            ]
          },
          properties: {}
        }
      ]
    },
    'crossing'
  );
  const lineInput = {...run, rows: [0], layer: crossing};
  expect(packGeometryBatch(lineInput, 'line', 'topology').featureOffsets).toEqual(
    new Uint32Array([0, 2])
  );
  const crossingPath = createLayer(
    {
      name: 'Crossing path',
      features: [
        {
          type: 'Feature',
          geometry: {
            type: 'LineString',
            coordinates: [
              [179, 0],
              [-179, 0]
            ]
          },
          properties: {}
        }
      ]
    },
    'crossing-path'
  );
  expect(() => packGeometryBatch({...lineInput, layer: crossingPath}, 'line', 'topology')).toThrow(
    /split edges that cross the date line/i
  );
  const crossingRing = createLayer(
    {
      name: 'Crossing ring',
      features: [
        {
          type: 'Feature',
          geometry: {
            type: 'Polygon',
            coordinates: [
              [
                [179, 0],
                [-179, 0],
                [-179, 1],
                [179, 0]
              ]
            ]
          },
          properties: {}
        }
      ]
    },
    'crossing-ring'
  );
  expect(() => packGeometryBatch({...lineInput, layer: crossingRing}, 'polygon', 'label')).toThrow(
    /split edges that cross the date line/i
  );
});

it('reports lost coordinate precision and rejects incomplete readback rows', () => {
  const source = layer.features[1];
  const collision = createLayer(
    {
      name: 'Narrow polygon',
      features: [
        {
          ...source,
          geometry: {
            type: 'Polygon',
            coordinates: [
              [
                [150, 70],
                [150.000001, 70],
                [150.000001, 71],
                [150, 71],
                [150, 70]
              ]
            ]
          }
        }
      ]
    },
    'narrow'
  );
  const input = {...run, layer: collision, rows: [0]};
  expect(() => packGeometryBatch(input, 'polygon', 'geographic')).toThrow(/coincide.*Choose CPU/);
  expect(packGeometryBatch(input, 'polygon').vertices[2]).toBeCloseTo(0.000001, 10);
  expect(() => readGeometryPoint(new Float32Array([NaN, 0]), 0, [100, 40], 2)).toThrow(/row 3/);
  expect(() => publishMeasurements(run, [NaN, null, 10], [null, null, 5])).toThrow(/row 3/);
  expect(() => publishMeasurements(run, [12, null, 10], [null, null, 0])).toThrow(
    /row 2.*choose CPU/i
  );
});

it('applies decimal thresholds using the published and inherited float32 precision after reload', () => {
  const boundary = Math.fround(0.7);
  const grid = {
    label: 'grid',
    value: JSON.stringify({
      width: 1,
      height: 1,
      spacing: [4, 4],
      firstCenter: [102, 42],
      float32Cells: {mixed: [0]}
    })
  };
  const source = createLayer(
    {
      name: 'Precision fixture',
      summary: [grid, {label: 'float32Fields', value: '["inherited"]'}],
      features: [
        {
          type: 'Feature',
          geometry: {type: 'Polygon', coordinates: [ring]},
          properties: {inherited: boundary, ordinary: boundary, mixed: boundary}
        }
      ]
    },
    'precision-fixture'
  );
  const result = publishMeasurements({...run, layer: source, rows: [0]}, [boundary], [boundary]);
  expect(result.summary).toEqual([
    grid,
    {label: 'float32Fields', value: '["inherited","lengthMeters","areaSquareMeters"]'}
  ]);
  const published = loadLayers(saveLayers([createLayer(result, 'measured')]))[0];
  function isAtLeastThreshold(field: string) {
    return compileAttributeQuery(published, {
      match: 'all',
      rules: [{field, operator: 'atLeast', value: 0.7}]
    })(0);
  }
  expect(boundary).toBeLessThan(0.7);
  for (const field of ['inherited', 'lengthMeters', 'areaSquareMeters'])
    expect(isAtLeastThreshold(field)).toBe(true);
  expect(isAtLeastThreshold('ordinary')).toBe(true);
});

it('keeps the registered engine choice automatic and explains an explicit WebGPU rejection', async () => {
  const tool = processingTools.find(({id}) => id === 'measure');
  if (!tool) throw new Error('Measure must be registered.');
  const holedLayer = createLayer(
    {
      name: 'Slanted and holed',
      features: [
        {
          type: 'Feature',
          geometry: {
            type: 'Polygon',
            coordinates: [
              [
                [0, 0],
                [4, 0],
                [4, 4],
                [0, 0]
              ],
              [
                [2, 1],
                [3, 1],
                [3, 1.5],
                [2, 1.5],
                [2, 1]
              ]
            ]
          },
          properties: {}
        }
      ]
    },
    'slanted-with-hole'
  );
  const input = {...run, layer: holedLayer, layers: [holedLayer], kind: holedLayer.kind, rows: [0]};
  const automatic = await tool.run(input);
  expect(automatic.summary).toEqual([
    {label: 'Engine', value: 'CPU'},
    {label: 'Engine selection', value: expect.stringContaining('Ran on CPU.')}
  ]);
  await expect(tool.run({...input, engine: 'WebGPU'})).rejects.toThrow(
    /holes and slanted edges.*Choose the CPU engine/i
  );
  const explicit = await tool.run({...input, engine: 'CPU'});
  expect(explicit.summary).toEqual([{label: 'Engine', value: 'CPU'}]);
});

it('packs points in each feature frame and keeps nearby members distinct in either row order', () => {
  const points = createLayer(
    {
      name: 'Distant points',
      features: (
        [
          {type: 'Point', coordinates: [-122.1, 37.2]},
          {
            type: 'MultiPoint',
            coordinates: [
              [-74.000001, 40.7],
              [-74.000002, 40.7]
            ]
          }
        ] satisfies MapFeature['geometry'][]
      ).map(geometry => ({type: 'Feature', geometry, properties: {}}))
    },
    'close-points'
  );
  for (const rows of [
    [0, 1],
    [1, 0]
  ]) {
    const packed = packGeometryBatch({...run, layer: points, rows}, 'point');
    if (packed.geometryType !== 'points') throw new Error('Expected packed points.');
    const pointRow = rows.indexOf(1);
    const vertex = 2 * packed.featureOffsets[pointRow];
    expect(packed.origins[pointRow]).toEqual([-74.000001, 40.7]);
    expect(packed.vertices[vertex]).toBe(0);
    expect(packed.vertices[vertex + 2]).toBeCloseTo(-0.000001, 11);
  }
});

it('rounds float32-sized overshoots back into geographic bounds and rejects larger excursions', () => {
  const origin = [-122.1, 37.2] as const;
  const points = (
    [
      [180, 90],
      [-180, -90]
    ] as const
  ).map(([longitude, latitude], index) =>
    readGeometryPoint(
      new Float32Array([longitude - origin[0], latitude - origin[1]]),
      0,
      [...origin],
      index
    )
  );
  for (const [axis, limit] of [
    [0, 180],
    [1, 90]
  ] as const) {
    expect(points[0][axis]).toBeLessThanOrEqual(limit);
    expect(points[0][axis]).toBeCloseTo(limit, 4);
    expect(points[1][axis]).toBeGreaterThanOrEqual(-limit);
    expect(points[1][axis]).toBeCloseTo(-limit, 4);
  }
  expect(() => readGeometryPoint(new Float32Array([303, 52.8]), 0, [...origin], 0)).toThrow(
    /geographic bounds/
  );
  expect(() =>
    readGeometryPoint(new Float32Array([180 - origin[0], 0]), 0, [...origin], 0, false)
  ).toThrow(/geographic bounds/);
  const published = publishGeometryPoints(
    {...run, rows: [0, 1]},
    'Centers',
    'GPUGeometryMeasures',
    points.map(position => ({position, origin: [...origin]})),
    {},
    'centers'
  );
  expect(loadLayers(saveLayers([createLayer(published, 'centers')]))[0].features).toEqual(
    published.features
  );
});

it('restores coordinates, attributes and missing measurements without reordering the selection', () => {
  const measured = publishMeasurements(run, [12, null, 17], [null, null, 6]);
  expect(measured.features.map(feature => [feature.id, feature.properties])).toEqual([
    [2, {value: 2, lengthMeters: 12, areaSquareMeters: null}],
    [0, {value: 0, lengthMeters: null, areaSquareMeters: null}],
    [1, {value: null, lengthMeters: 17, areaSquareMeters: 6}]
  ]);
  expect(measured.style.field).toBe('lengthMeters');
  expect(measured.features[0].geometry).toBe(layer.features[2].geometry);
  const point = readGeometryPoint(new Float32Array([3, 2]), 0, [100, 40], 1);
  const result = publishGeometryPoints(
    {...run, rows: [1]},
    'Centroids',
    'GPUGeometryMeasures',
    [{position: point, origin: [100, 40]}],
    {field: 'value'},
    'centroid'
  );
  expect(result.features[0]).toMatchObject({
    id: 1,
    geometry: {type: 'Point', coordinates: [103, 42]},
    properties: {value: null},
    bbox: undefined
  });
});

it('preserves inherited precision and exact cell identity for sparse, reordered Centers', async () => {
  const rounded = Math.fround(0.7);
  const surface = gridResult(
    {bounds: [100, 40, 100.0625, 40.0625], width: 2, height: 2, size: 4},
    run,
    'IDW',
    'Estimate',
    'Interpolation fixture',
    () => ({Estimate: rounded, Filled: rounded}),
    false,
    ['Estimate']
  );
  const originalGrid = JSON.parse(
    String(surface.summary?.find(item => item.label === 'grid')?.value)
  );
  const inputLayer = createLayer(
    {
      ...surface,
      summary: [
        {label: 'grid', value: JSON.stringify({...originalGrid, float32Cells: {Filled: [2]}})}
      ]
    },
    'idw'
  );
  const input = {
    ...run,
    layer: inputLayer,
    layers: [inputLayer],
    kind: inputLayer.kind,
    rows: [2, 0]
  };
  const origin = [100, 40] as const;
  // One representable float32 step above each exact center in the packed frame.
  const offsets = new Float32Array([
    0.015625 + 2 ** -29,
    0.015625 + 2 ** -29,
    0.015625 + 2 ** -29,
    0.046875 + 2 ** -28
  ]);
  const output = publishGeometryPoints(
    input,
    'Centers',
    'GPUGeometryMeasures',
    input.rows.map((row, index) => ({
      position: readGeometryPoint(offsets, index, [...origin], row),
      origin: [...origin]
    })),
    {field: 'Estimate'},
    'centers'
  );
  const published = loadLayers(saveLayers([createLayer(output, 'centers')]))[0];
  const geometry = published.features.map(feature => feature.geometry);
  expect(geometry).toEqual([
    {type: 'Point', coordinates: [100.015625, 40.015625]},
    {type: 'Point', coordinates: [100.015625, 40.046875]}
  ]);
  const next = {
    ...input,
    layer: published,
    layers: [published],
    kind: published.kind,
    rows: [0, 1]
  };
  const grid = getGrid(next);
  expect([grid.width, grid.height, ...grid.spacing]).toEqual([2, 2, 0.03125, 0.03125]);
  expect([...grid.rows]).toEqual([1, -1, 0, -1]);
  expect(grid.float32Cells).toEqual({Filled: [2]});
  const filter = processingTools.find(({id}) => id === 'filter');
  if (!filter) throw new Error('Filter must be registered.');
  for (const [field, expected] of [
    ['Estimate', [2, 0]],
    ['Filled', [2, 0]]
  ] as const) {
    const result = await filter.run({
      ...next,
      engine: 'CPU',
      values: {field, operator: 'atLeast', value: '0.7'}
    });
    expect(result.features.map(feature => feature.id)).toEqual(expected);
  }
});

it('rejects swapped lattice outputs for all three point engines', () => {
  const surface = gridResult(
    {bounds: [0, 0, 4, 1], width: 2, height: 1, size: 2},
    run,
    'Raster',
    'Estimate',
    'Lattice fixture',
    () => ({Estimate: 1}),
    false,
    []
  );
  const inputLayer = createLayer(surface, 'raster');
  const input = {...run, layer: inputLayer, kind: inputLayer.kind, rows: [0, 1]};
  const swapped: GeometryPointReadback[] = [
    {position: [3, 0.5], origin: [0, 0]},
    {position: [1, 0.5], origin: [0, 0]}
  ];
  for (const tool of ['centers', 'centroid', 'interior-point'] as const)
    expect(() =>
      publishGeometryPoints(input, tool, 'Geometry contributor', swapped, {}, tool)
    ).toThrow(/outside the expected grid cell at row 1/i);
});

it('rejects an inconsistent midpoint on an inferred grid and keeps a valid off-center label', () => {
  const surface = gridResult(
    {bounds: [0, 0, 2, 1], width: 1, height: 1, size: 1},
    run,
    'Raster',
    'Estimate',
    'Lattice fixture',
    () => ({Estimate: 1})
  );
  const inputLayer = createLayer(surface, 'rectangles');
  const input = {...run, layer: inputLayer, kind: inputLayer.kind, rows: [0]};
  const offCenter: GeometryPointReadback[] = [{position: [1.6, 0.4], origin: [0, 0]}];
  expect(() =>
    publishGeometryPoints(input, 'Centers', 'GPUGeometryMeasures', offCenter, {}, 'centers')
  ).toThrow(/outside the float32 bound for the expected grid center at row 1/i);

  const raster = createLayer(
    {
      ...surface,
      summary: [
        {
          label: 'grid',
          value: JSON.stringify({
            width: 1,
            height: 1,
            spacing: [2, 1],
            firstCenter: [1, 0.5]
          })
        }
      ]
    },
    'raster'
  );
  const label: GeometryPointReadback[] = [{position: [1.25, 0.5], origin: [0, 0]}];
  const output = publishGeometryPoints(
    {...input, layer: raster},
    'Interior points',
    'GPULabelPoint',
    label,
    {},
    'interior-point'
  );
  expect(output.features[0].geometry).toEqual({type: 'Point', coordinates: [1.25, 0.5]});
  expect(output.summary?.find(item => item.label === 'grid')).toBeUndefined();
});

it('requires the supplied WebGPU device and honors prior cancellation for all four engines', async () => {
  const controller = new AbortController();
  controller.abort(new Error('cancelled geometry'));
  for (const implementation of [measure, centers, centroid, interiorPoint]) {
    await expect(implementation.run(run)).rejects.toThrow(/shared WebGPU device/);
    await expect(implementation.run({...run, signal: controller.signal})).rejects.toThrow(
      'cancelled geometry'
    );
  }
});

it('constructs each contributor graph and releases its buffers when cancelled before submission', async () => {
  const device = new NullDevice({});
  // Pass the device-kind gate while keeping all allocations in memory. This test aborts
  // after contributor construction, before graph compilation or command submission.
  Object.defineProperty(device, 'type', {value: 'webgpu'});
  Object.assign(device.limits, limits, {
    maxComputeWorkgroupsPerDimension: 65_535,
    maxComputeInvocationsPerWorkgroup: 256,
    maxComputeWorkgroupSizeX: 256,
    maxComputeWorkgroupStorageSize: 16_384,
    maxStorageBuffersPerShaderStage: 8,
    minStorageBufferOffsetAlignment: 256
  });
  const submit = vi.spyOn(device, 'submit');
  const createBuffer = vi.spyOn(device, 'createBuffer');
  try {
    for (const implementation of [measure, centers, centroid, interiorPoint]) {
      createBuffer.mockClear();
      const controller = new AbortController();
      await expect(
        implementation.run({
          ...run,
          device,
          rows: [1],
          signal: controller.signal,
          progress(fraction) {
            if (fraction > 0) controller.abort(new Error('cancel before compilation'));
          }
        })
      ).rejects.toThrow('cancel before compilation');
      expect(createBuffer.mock.results.length).toBeGreaterThan(0);
      for (const allocation of createBuffer.mock.results)
        expect(allocation.value.handle).toBeNull();
      expect(device.isLost).toBe(false);
    }
    expect(submit).not.toHaveBeenCalled();
  } finally {
    device.destroy();
  }
});
