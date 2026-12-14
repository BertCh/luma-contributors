// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {NullDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/api';
import {expect, test, vi} from 'vitest';
import type {MapFeature} from '../src/map/features';
import type {Coordinate} from '../src/map/projection';
import clusterFootprints from '../src/workspace/processing/gpu/cluster-footprints';
import dbscan from '../src/workspace/processing/gpu/dbscan';
import {
  packClusterPositions,
  validateClusterCapacity
} from '../src/workspace/processing/gpu/dbscan-graph';
import densitySurface, {
  packDensityInput,
  publishDensity
} from '../src/workspace/processing/gpu/density-surface';
import {
  assembleClusterRows,
  packClusterRings,
  publishClusterRows
} from '../src/workspace/processing/gpu/gp-1-footprints';
import {prepareClusters} from '../src/workspace/processing/points-clusters';
import {getGrid, gridPolygon} from '../src/workspace/processing/raster-grid';
import {zonesTool} from '../src/workspace/processing/raster-zones';
import {processingTools, runTool} from '../src/workspace/processing/registry';
import type {ToolRun} from '../src/workspace/processing/types';
import {measureWorkflowOutput} from '../src/workspace/processing/workflow-model';
import {
  createLayer,
  filterRows,
  loadLayers,
  saveLayers,
  type MapDataset
} from '../src/workspace/session';

function deviceLimits(bytes = 128 * 1024 ** 2) {
  return {limits: {maxBufferSize: bytes, maxStorageBufferBindingSize: bytes}} as Device;
}

function createRun(features: MapFeature[], values: ToolRun['values']): ToolRun {
  const layer = createLayer({name: 'locations', features}, 'locations');
  return {
    layer,
    layers: [layer],
    kind: 'point',
    rows: features.map((_, index) => index),
    values,
    signal: new AbortController().signal
  };
}

function point(coordinates: Coordinate, weight: number | null = null): MapFeature {
  return {type: 'Feature', geometry: {type: 'Point', coordinates}, properties: {weight}};
}

function reopenResult(dataset: MapDataset) {
  return loadLayers(saveLayers([createLayer(dataset, 'result')]))[0];
}

test('separate hulls may reuse float32 coordinates after independent longitude rotations', () => {
  const {vertices, ringOffsets, partOffsets} = packClusterRings([
    [
      [0, 50],
      [0.01, 50],
      [0, 50.01]
    ],
    [
      [1, 50],
      [1.01, 50],
      [1, 50.01]
    ]
  ]);
  expect(vertices.slice(0, 6)).toEqual(vertices.slice(6));
  expect(ringOffsets).toEqual(new Uint32Array([0, 3, 6]));
  expect(partOffsets).toEqual(new Uint32Array([0, 1, 2]));
  expect(() =>
    packClusterRings([
      [
        [0, 80],
        [0.01, 80],
        [0, 80 + 1e-8]
      ]
    ])
  ).toThrow(/Choose CPU/);
});

test('density packs weighted multipoints, discards missing weights, and publishes north-up cells', () => {
  const run = createRun(
    [
      {
        type: 'Feature',
        geometry: {
          type: 'MultiPoint',
          coordinates: [
            [120, 40],
            [120.01, 40.01]
          ]
        },
        properties: {weight: 0.1}
      },
      point([120.02, 40.015], 2),
      point([130, 50])
    ],
    {bandwidth: 2, resolution: 4, weight: 'weight'}
  );
  const input = packDensityInput(run, deviceLimits());
  expect(input.weights).toEqual(new Float32Array([0.1, 0.1, 2]));
  expect(input.positions.slice(0, 2)).toEqual(new Float32Array([0, 0]));
  expect(input.positions.slice(-2)).toEqual(new Float32Array(input.indexBounds.slice(2)));
  expect(input.grid.bounds).toEqual([120, 40, 120.02, 40.015]);
  expect(input.raster.affine[4]).toBeLessThan(0);
  expect(input.raster.affine[5]).toBeCloseTo(input.indexBounds[3], 6);
  const values = Float32Array.from({length: input.grid.size}, (_, index) => index + 0.1);
  const dataset = publishDensity(run, input, values);
  expect(dataset.features[0].properties).toEqual({
    name: 'Cell 1, 1',
    'Weight per km²': Math.fround(0.1)
  });
  expect(dataset.features.at(-1)?.properties['Weight per km²']).toBe(values.at(-1));
  expect(dataset.source).toContain('1 skipped');
  expect(dataset.source).toContain('WebGPU GPUKernelDensity');
  expect(() => publishDensity(run, input, new Float32Array([NaN]))).toThrow(/invalid intensity/);
});

test('point engines reject capacity and invalid weight before GPU allocation', async () => {
  const run = createRun([point([0, 0], 1), point([1, 1], 2)], {
    bandwidth: 20,
    resolution: 96,
    weight: 'weight'
  });
  expect(() =>
    packDensityInput({...run, rows: [...Array<number>(3300).fill(0), 1]}, deviceLimits())
  ).toThrow(/30 million point–cell pairs?/);
  expect(() => validateClusterCapacity(deviceLimits(), 4001)).toThrow(
    /16 million potential pair limit/
  );
  expect(() => validateClusterCapacity(deviceLimits(12), 3)).toThrow(/cell limit/);
  expect(() => validateClusterCapacity(deviceLimits(128), 3)).toThrow(/byte storage binding limit/);
  expect(validateClusterCapacity(deviceLimits(), 4000)).toEqual([64, 64]);
  const negative = createRun([point([0, 0], -1), point([1, 1], 2)], run.values);
  expect(() => packDensityInput(negative, deviceLimits())).toThrow(/nonnegative/);
  const overflow = createRun([point([0, 0], 1e39), point([1, 1], 2)], run.values);
  expect(() => packDensityInput(overflow, deviceLimits())).toThrow(/float32 range/);
  await expect(densitySurface.run(run)).rejects.toThrow(/live shared WebGPU device/);
});

test('density validates each published cell and tracks positive intensity during assembly', () => {
  const run = createRun([point([0, 0]), point([1, 1])], {bandwidth: 20, resolution: 4});
  const input = packDensityInput(run, deviceLimits());
  const values = new Float32Array(input.grid.size);
  const scan = vi.spyOn(values, 'some');
  expect(() => publishDensity(run, input, values)).toThrow(/No measurable WebGPU intensity/);
  values[values.length - 1] = 1;
  expect(publishDensity(run, input, values).features.at(-1)?.properties['Events per km²']).toBe(1);
  expect(scan).not.toHaveBeenCalled();
  values[values.length - 1] = -1;
  expect(() => publishDensity(run, input, values)).toThrow(/invalid intensity/);
});

test('density checks the remaining workflow budget before packing an expanded grid', () => {
  const run = createRun([point([0, 0]), point([1, 1])], {bandwidth: 20, resolution: 4});
  const device = deviceLimits();
  const input = packDensityInput(run, device);
  const dataset = publishDensity(run, input, new Float32Array(input.grid.size).fill(1));
  const outputLimits = measureWorkflowOutput(createLayer(dataset, 'density'));
  expect(() => packDensityInput({...run, outputLimits}, device)).not.toThrow();
  expect(() =>
    packDensityInput({...run, outputLimits: {...outputLimits, rows: outputLimits.rows - 1}}, device)
  ).toThrow(/row output budget/);
  expect(() =>
    packDensityInput(
      {...run, outputLimits: {...outputLimits, cells: outputLimits.cells - 1}},
      device
    )
  ).toThrow(/cell output budget/);
});

test.each([
  ['', 'Events per km²'],
  ['weight', 'Weight per km²']
])('density preserves the %s grid and its exact band name through decimal Filter and CPU exposure', async (weight, metric) => {
  const run = createRun([point([0, 0], 1), point([1, 1], 2)], {
    bandwidth: 20,
    resolution: 4,
    weight
  });
  const packed = packDensityInput(run, deviceLimits());
  const values = new Float32Array(packed.grid.size);
  values[0] = 0.7;
  const layer = reopenResult(publishDensity(run, packed, values));
  const input = {
    layer,
    layers: [layer],
    kind: layer.kind,
    rows: layer.features.map((_, index) => index),
    signal: run.signal
  };
  expect(getGrid(input)).toMatchObject({
    width: 4,
    height: 4,
    spacing: [0.25, 0.25],
    firstCenter: [0.125, 0.875],
    float32Bands: [metric]
  });
  const filter = processingTools.find(tool => tool.id === 'filter')!;
  const filtered = await runTool(filter, {
    ...input,
    engine: 'CPU',
    values: {field: metric, operator: 'atLeast', value: '0.7'}
  });
  expect(filtered.features.map(feature => feature.id)).toEqual([0]);
  const zones = createLayer(
    {
      name: 'Zone',
      features: [{type: 'Feature', geometry: gridPolygon([-1, -1, 2, 2], 1, 1, 0), properties: {}}]
    },
    'zone'
  );
  const exposure = await zonesTool.run({
    ...input,
    layers: [layer, zones],
    values: {zones: zones.id, field: metric, threshold: 0.7}
  });
  expect(exposure.features[0].properties['Above threshold']).toBe(1);
});

test('density admission uses the expanded usable population and actual cell count', async () => {
  const coordinates: Coordinate[] = Array.from({length: 3254}, () => [0, 0]);
  const run = createRun(
    [
      {type: 'Feature', geometry: {type: 'MultiPoint', coordinates}, properties: {weight: 1}},
      point([1, 1], 1),
      point([0.5, 0.5], 1),
      point([0.5, 0.5])
    ],
    {bandwidth: 20, resolution: 96, weight: 'weight'}
  );
  const within = {...run, rows: [0, 1, 3]};
  expect(densitySurface.supports?.(within)).toBe(true);
  const packed = packDensityInput(within, deviceLimits());
  expect(packed.count).toBe(3255);
  expect(packed.grid.size).toBe(9216);
  expect(densitySurface.supports?.(run)).toBe(false);
  expect(() => packDensityInput(run, deviceLimits())).toThrow(/30 million point–cell pair/);

  const tool = processingTools.find(entry => entry.id === 'density-surface')!;
  const wideWeights = createRun([point([0, 0], 1e39), point([1, 1], 2)], {
    ...run.values,
    resolution: 4
  });
  const result = await runTool(tool, wideWeights);
  expect(result.summary).toEqual([
    {label: 'Engine', value: 'CPU'},
    {label: 'Engine selection', value: 'WebGPU does not support these inputs. Ran on CPU.'}
  ]);
});

test('cluster engines count expanded locations and use CPU automatically over the GPU cap', async () => {
  const coordinates: Coordinate[] = Array.from({length: 4000}, (_, index) => [
    (index % 80) / 100,
    Math.floor(index / 80) / 100
  ]);
  const run = createRun(
    [{type: 'Feature', geometry: {type: 'MultiPoint', coordinates}, properties: {}}, point([2, 2])],
    {radius: 0.1, minimum: 1}
  );
  const atLimit = {...run, rows: [0]};
  for (const engine of [dbscan, clusterFootprints]) {
    expect(engine.supports?.(atLimit)).toBe(true);
    expect(engine.supports?.(run)).toBe(false);
    const device = {...deviceLimits(), type: 'webgpu'} as Device;
    await expect(engine.run({...run, device})).rejects.toThrow(/4,000 locations.*Choose CPU/);
    await expect(
      engine.run({...atLimit, device, values: {...run.values, radius: 0.001}})
    ).rejects.toThrow(/17 m to 20,015 km.*CPU/);
  }
  const tool = processingTools.find(tool => tool.id === 'dbscan')!;
  const result = await runTool(tool, run);
  expect(result.features).toHaveLength(4001);
  expect(result.features.at(-1)?.properties['Cluster']).toBe(4001);
  expect(result.summary?.[0]).toEqual({label: 'Engine', value: 'CPU'});
  await expect(runTool(tool, {...run, engine: 'WebGPU'})).rejects.toThrow(
    /4,000 locations.*17 m to 20,015 km.*Choose the CPU engine/
  );
});

test('cluster graphs declare group bounds and release buffers when compilation stops', async () => {
  const device = new NullDevice({});
  // Exercise public contributor construction with in-memory allocations only.
  Object.defineProperty(device, 'type', {value: 'webgpu'});
  Object.assign(device.limits, deviceLimits().limits, {
    maxComputeWorkgroupsPerDimension: 65_535,
    maxComputeInvocationsPerWorkgroup: 256,
    maxComputeWorkgroupSizeX: 256,
    maxComputeWorkgroupStorageSize: 16_384,
    maxStorageBuffersPerShaderStage: 8,
    minStorageBufferOffsetAlignment: 256
  });
  const createBuffer = vi.spyOn(device, 'createBuffer');
  const submit = vi.spyOn(device, 'submit');
  const compiled = vi
    .spyOn(GPUCommandGraph.prototype, 'compileAsync')
    .mockRejectedValue(new Error('stop after graph declaration'));
  try {
    const run = createRun([point([0, 0]), point([0.001, 0.003]), point([0.003, 0.009])], {
      radius: 1,
      minimum: 2
    });
    for (const engine of [dbscan, clusterFootprints]) {
      createBuffer.mockClear();
      await expect(engine.run({...run, device})).rejects.toThrow('stop after graph declaration');
      expect(createBuffer.mock.calls).toEqual(
        expect.arrayContaining([
          [expect.objectContaining({id: 'moran-cluster-bounds', byteLength: 48})]
        ])
      );
      for (const allocation of createBuffer.mock.results)
        expect(allocation.value.handle).toBeNull();
    }
    expect(submit).not.toHaveBeenCalled();
    expect(device.isLost).toBe(false);
  } finally {
    compiled.mockRestore();
    device.destroy();
  }
});

test('cluster packing keeps geographic seam neighbors and a separate planar hull branch', () => {
  const run = createRun([point([179.999, 20]), point([-179.999, 20.01])], {radius: 5, minimum: 1});
  const {geographic, planar, bounds} = packClusterPositions(prepareClusters(run).observations);
  expect(geographic[2]).toBeCloseTo(0.002, 6);
  expect(geographic[3]).toBe(Math.fround(20.01));
  expect(planar[2]).toBeCloseTo(-359.998, 4);
  expect(planar[3]).toBeCloseTo(0.01, 6);
  expect(bounds).toEqual([0, 20, geographic[2], geographic[3]]);
});

test('cluster assembly closes GPU hulls, preserves properties, and keeps wrapped and degenerate rows in the table', () => {
  const run = createRun(
    [
      point([0, 0], 7),
      point([1, 0]),
      point([0, 1]),
      point([0.4, 0.4]),
      point([179, 0]),
      point([-179, 0]),
      point([10, 10]),
      point([30, 30])
    ],
    {radius: 5, minimum: 1}
  );
  const input = prepareClusters(run);
  const columns = {
    labels: new Uint32Array([0, 0, 0, 0, 1, 1, 2, 0xffffffff]),
    core: new Uint32Array([1, 1, 1, 0, 1, 1, 1, 0]),
    sizes: new Uint32Array([4, 2, 1]),
    bounds: new Float32Array([0, 0, 1, 1, -179, 0, 179, 0, 10, 10, 10, 10]),
    offsets: new Uint32Array([0, 3, 5, 6]),
    counts: new Uint32Array([3, 2, 1]),
    indices: new Uint32Array([0, 1, 2, 4, 5, 6])
  };
  const {clusters, noiseCount} = assembleClusterRows(input.observations, columns);
  const measures = {areas: new Float32Array([2_000_000]), perimeters: new Float32Array([3500])};
  const published = publishClusterRows(run, true, input, columns, clusters, noiseCount, measures);
  expect(published.features.map(feature => feature.geometry)).toEqual([
    {
      type: 'Polygon',
      coordinates: [
        [
          [0, 0],
          [1, 0],
          [0, 1],
          [0, 0]
        ]
      ]
    }
  ]);
  expect(published.table?.map(row => row['Footprint'])).toEqual([
    'Convex hull',
    'Crosses the date line or spans over 180°',
    'Degenerate'
  ]);
  expect(published.table?.map(row => row['Area (km²)'])).toEqual([2, null, null]);
  expect(published.table?.[0]['Perimeter (km)']).toBe(3.5);
  expect(published.summary?.map(({value}) => value)).toEqual([3, 1, 1]);
  const points = publishClusterRows(run, false, input, columns, clusters, noiseCount, measures);
  expect(points.features[0].properties).toEqual({
    weight: 7,
    Cluster: 1,
    Membership: 'Core',
    Members: 4
  });
  expect(points.features[3].properties['Membership']).toBe('Border');
  expect(points.features.at(-1)?.properties).toEqual({
    weight: null,
    Cluster: 0,
    Membership: 'Noise',
    Members: 0
  });
  for (const [footprints, dataset] of [
    [true, published],
    [false, points]
  ] as const) {
    const outputLimits = measureWorkflowOutput(createLayer(dataset, 'cluster-budget'));
    const limited = {
      ...run,
      layer: {...run.layer, keys: [...run.layer.keys, 'Unselected field']},
      outputLimits
    };
    expect(
      publishClusterRows(limited, footprints, input, columns, clusters, noiseCount, measures)
    ).toEqual(dataset);
    expect(() =>
      publishClusterRows(
        {...limited, outputLimits: {...outputLimits, rows: outputLimits.rows - 1}},
        footprints,
        input,
        columns,
        clusters,
        noiseCount,
        measures
      )
    ).toThrow(/row output budget/);
    expect(() =>
      publishClusterRows(
        {...limited, outputLimits: {...outputLimits, cells: outputLimits.cells - 1}},
        footprints,
        input,
        columns,
        clusters,
        noiseCount,
        measures
      )
    ).toThrow(/cell output budget/);
  }
  expect(() =>
    assembleClusterRows(input.observations, {
      ...columns,
      indices: new Uint32Array([0, 4, 2, 4, 5, 6])
    })
  ).toThrow(/invalid vertex row/);
});

test('restored collinear vertices cannot create a valid GPU footprint', () => {
  const run = createRun([point([0, 0]), point([0.001, 0.003]), point([0.003, 0.009])], {
    radius: 1,
    minimum: 2
  });
  const {observations} = prepareClusters(run);
  const {clusters, noiseCount} = assembleClusterRows(observations, {
    labels: new Uint32Array([0, 0, 0]),
    sizes: new Uint32Array([3]),
    bounds: new Float32Array([0, 0, 0.003, 0.009]),
    offsets: new Uint32Array([0, 3]),
    counts: new Uint32Array([3]),
    indices: new Uint32Array([0, 2, 1])
  });
  expect(clusters).toEqual([{members: 3, footprint: 'Degenerate'}]);
  expect(noiseCount).toBe(0);
});

test('DBSCAN retains copied field precision, with cell masks only for unchanged point rows', () => {
  const reading = Math.fround(0.7);
  const features = [
    [0, 1],
    [1, 1],
    [0, 0],
    [1, 0]
  ].map(
    (coordinates, index): MapFeature => ({
      type: 'Feature',
      geometry: {type: 'Point', coordinates},
      properties: {Ratio: reading, Mixed: index === 2 ? 0.7 : reading}
    })
  );
  const precision = [
    {label: 'float32Fields', value: JSON.stringify(['Ratio', 'Cluster'])},
    {
      label: 'grid',
      value: JSON.stringify({
        width: 2,
        height: 2,
        spacing: [1, 1],
        firstCenter: [0, 1],
        float32Cells: {Mixed: [1, 3], Members: [1]}
      })
    }
  ];
  function publishLabels(layer: ToolRun['layer'], rows: number[]) {
    const run = {...createRun(features, {radius: 1, minimum: 2}), layer, rows, layers: [layer]};
    const input = prepareClusters(run);
    const columns = {
      labels: new Uint32Array(input.points.length).fill(0xffffffff),
      sizes: new Uint32Array(),
      bounds: new Float32Array(),
      offsets: new Uint32Array(1),
      counts: new Uint32Array(),
      indices: new Uint32Array()
    };
    return reopenResult(
      publishClusterRows(run, false, input, columns, [], input.points.length, {
        areas: new Float32Array(),
        perimeters: new Float32Array()
      })
    );
  }
  function passingRows(layer: ToolRun['layer'], field: string) {
    return filterRows(layer, {
      attributes: {match: 'all', rules: [{field, operator: 'between', value: [0.7, 0.7]}]}
    });
  }

  const grid = createLayer({name: 'Point grid', features, summary: precision}, 'point-grid');
  const selected = publishLabels(grid, [3, 0, 1]);
  expect(selected.features.map(feature => feature.geometry)).toEqual(
    [3, 0, 1].map(row => features[row].geometry)
  );
  expect(passingRows(selected, 'Ratio')).toEqual([0, 1, 2]);
  expect(passingRows(selected, 'Mixed')).toEqual([0, 1, 2]);
  expect(selected.summary?.find(item => item.label === 'float32Fields')?.value).toBe('["Ratio"]');
  const layout = selected.summary?.find(item => item.label === 'grid')?.value;
  expect(JSON.parse(String(layout)).float32Cells).toEqual({Mixed: [1, 3]});

  const multipart = createLayer(
    {
      name: 'Multipart points',
      summary: precision,
      features: [
        {
          type: 'Feature',
          geometry: {
            type: 'MultiPoint',
            coordinates: [
              [0, 1],
              [1, 1]
            ]
          },
          properties: {Ratio: reading, Mixed: reading}
        }
      ]
    },
    'multipart'
  );
  const expanded = publishLabels(multipart, [0]);
  expect(expanded.features).toHaveLength(2);
  expect(passingRows(expanded, 'Ratio')).toEqual([0, 1]);
  expect(expanded.summary?.some(item => item.label === 'grid')).toBe(false);
});

test('footprint publication resolves near-half-world bounds against all original members', () => {
  const columns = {
    labels: new Uint32Array([0, 0, 0, 0]),
    sizes: new Uint32Array([4]),
    bounds: new Float32Array([0, 0, 180, 1]),
    offsets: new Uint32Array([0, 3]),
    counts: new Uint32Array([3]),
    indices: new Uint32Array([0, 1, 2])
  };
  for (const shift of [-1e-6, 0, 1e-6]) {
    // The actual easternmost observation was discarded by the float32 hull.
    const run = createRun(
      [point([-90, 0]), point([90 - 2e-6, 0]), point([0, 1]), point([90 + shift, 0])],
      {radius: 10000, minimum: 1}
    );
    const {clusters} = assembleClusterRows(prepareClusters(run).observations, columns);
    expect(clusters[0].footprint).toBe(
      shift > 0 ? 'Crosses the date line or spans over 180°' : 'Convex hull'
    );
  }
});

test('noncollinear hulls with distinct points can collapse to zero area at measurement precision', () => {
  const ring: Coordinate[] = [
    [0, 40],
    [0.001, 40.000001],
    [0.002, 40]
  ];
  const run = createRun(
    ring.map(coordinates => point(coordinates)),
    {radius: 1, minimum: 2}
  );
  const input = prepareClusters(run);
  const columns = {
    labels: new Uint32Array([0, 0, 0]),
    sizes: new Uint32Array([3]),
    bounds: new Float32Array([0, 0, 0.002, 0.000001]),
    offsets: new Uint32Array([0, 3]),
    counts: new Uint32Array([3]),
    indices: new Uint32Array([0, 2, 1])
  };
  const {clusters, noiseCount} = assembleClusterRows(input.observations, columns);
  expect(clusters[0].footprint).toBe('Convex hull');
  const {vertices} = packClusterRings([ring]);
  expect(Array.from(vertices).filter((_, index) => index % 2)).toEqual([40, 40, 40]);
  for (const footprints of [false, true]) {
    expect(() =>
      publishClusterRows(run, footprints, input, columns, clusters, noiseCount, {
        areas: new Float32Array([0]),
        perimeters: new Float32Array([400])
      })
    ).toThrow(/nonpositive.*Choose CPU/);
  }
});
