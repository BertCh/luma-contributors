// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readFileSync} from 'node:fs';
import {Buffer, type Device} from '@luma.gl/core/api';
import {NullDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import buffer, {assemblePointBuffers} from '../src/workspace/processing/gpu/buffer';
import convexHull, {
  assembleHullGroups,
  packHullGroups
} from '../src/workspace/processing/gpu/convex-hull';
import {
  checkBufferGeometry,
  planBufferSurface
} from '../src/workspace/processing/gpu/gv-2-buffer-surface';
import {
  getSurfaceBufferSizing,
  supportsBufferSelection
} from '../src/workspace/processing/gpu/gv-2-buffer-plan';
import {runVectorGraph} from '../src/workspace/processing/gpu/gv-2-graph';
import {checkGeometryCapacity} from '../src/workspace/processing/gpu/gv-2-limits';
import {
  assembleSimplifiedPolygon,
  planPolygonSimplification
} from '../src/workspace/processing/gpu/gv-2-simplify-polygons';
import simplify, {assembleSimplifiedLines} from '../src/workspace/processing/gpu/simplify';
import {getResultEngine, processingTools, runTool} from '../src/workspace/processing/registry';
import type {ToolRun, ToolValues} from '../src/workspace/processing/types';
import {createLayer} from '../src/workspace/session';
import type {MapFeature} from '../src/map/features';

const LIMITS = {maxBufferSize: 128 * 1024 ** 2, maxStorageBufferBindingSize: 128 * 1024 ** 2};

function makeRun(features: MapFeature[], values: ToolValues = {}): ToolRun {
  const layer = createLayer({name: 'Geometry', features}, 'geometry');
  return {
    layer,
    layers: [layer],
    kind: layer.kind,
    rows: features.map((_, index) => index),
    values,
    signal: new AbortController().signal
  };
}

it('packs selected hull vertices in input order with typed groups and counts features once', () => {
  const first = {
    type: 'Feature' as const,
    geometry: {
      type: 'MultiPoint' as const,
      coordinates: [
        [120, 1],
        [121, 1]
      ]
    },
    properties: {featureCount: '1'}
  };
  const second = {
    type: 'Feature' as const,
    geometry: {type: 'Point' as const, coordinates: [120, 2]},
    properties: {featureCount: 1}
  };
  const third = {
    type: 'Feature' as const,
    geometry: {
      type: 'LineString' as const,
      coordinates: [
        [120, 1],
        [120.25, 2]
      ]
    },
    properties: {}
  };
  const input = makeRun([first, second, third], {field: 'featureCount'});
  const packed = packHullGroups({...input, rows: [2, 0, 1]}, LIMITS);
  expect(Array.from(packed.labels)).toEqual([0, 0, 1, 1, 2]);
  expect(Array.from(packed.positions)).toEqual([0, 0, 0.25, 1, 0, 0, 1, 0, 0, 1]);
  const output = assembleHullGroups(
    packed,
    Uint32Array.of(0, 2, 4, 5),
    Uint32Array.of(0, 1, 2, 3, 4)
  );
  expect(output.map(feature => feature.properties)).toEqual([
    {featureCount: 1, group: null},
    {featureCount: 1, group: '1'},
    {featureCount: 1, group: 1}
  ]);
  expect(output.map(feature => feature.geometry.type)).toEqual([
    'LineString',
    'LineString',
    'Point'
  ]);
  expect(() =>
    assembleHullGroups(packed, Uint32Array.of(0, 2, 4, 5), Uint32Array.of(0, 2, 1, 3, 4))
  ).toThrow(/invalid hull vertex/);
  expect(() => packHullGroups(input, {...LIMITS, maxStorageBufferBindingSize: 16})).toThrow(
    /storage binding limit/
  );
  expect(() => checkGeometryCapacity('GPUBufferSurface', LIMITS, 4, 64 * 1024 ** 2 + 1)).toThrow(
    /64 MiB/
  );
});

it('closes point buffer rings at the original center precision and refuses a generated seam crossing', () => {
  const feature = {
    type: 'Feature' as const,
    id: 'edge',
    geometry: {type: 'Point' as const, coordinates: [179.999, 60]},
    properties: {label: null}
  };
  const offsets = new Float32Array(64);
  for (let vertex = 0; vertex < 32; vertex++) {
    offsets[2 * vertex] = 0.01 * Math.sin((vertex * Math.PI) / 16);
    offsets[2 * vertex + 1] = 0.005 * Math.cos((vertex * Math.PI) / 16);
  }
  const [result] = assemblePointBuffers([feature], offsets);
  expect(result.id).toBe(feature.id);
  expect(result.properties).toEqual(feature.properties);
  if (result.geometry.type !== 'Polygon') throw new Error('Expected a buffer polygon.');
  const [ring] = result.geometry.coordinates;
  expect(ring[0]).toEqual([179.999, 60 + Math.fround(0.005)]);
  expect(ring[32]).toEqual(ring[0]);
  expect(() => checkBufferGeometry(result.geometry, 0)).toThrow(/antimeridian/);
  expect(() => assemblePointBuffers([feature], offsets.subarray(0, 62))).toThrow(/incomplete ring/);
});

it('restores selected original vertices, keeps null attributes and rejects incomplete simplifications', () => {
  const line = {
    type: 'Feature' as const,
    id: 1,
    bbox: [120, 2, 121, 2.2] as GeoJSON.BBox,
    geometry: {
      type: 'LineString' as const,
      coordinates: [
        [120, 2, 5],
        [120.1, 2.2, 6],
        [121, 2, 8]
      ]
    },
    properties: {label: null}
  };
  const offsets = Uint32Array.of(0, 3);
  expect(assembleSimplifiedLines([line], offsets, Uint32Array.of(0, 2))).toEqual([
    {
      ...line,
      bbox: undefined,
      geometry: {
        type: 'LineString',
        coordinates: [
          [120, 2, 5],
          [121, 2, 8]
        ]
      }
    }
  ]);
  expect(() => assembleSimplifiedLines([line], offsets, Uint32Array.of(1, 2))).toThrow(
    /missing endpoints/
  );
  const polygon = {
    type: 'Polygon' as const,
    coordinates: [
      [
        [0, 0],
        [1, 0],
        [2, 0],
        [2, 2],
        [0, 0]
      ]
    ]
  };
  expect(assembleSimplifiedLines([line], offsets, Uint32Array.of(0, 2))[0].bbox).toBeUndefined();
  const {opened} = planPolygonSimplification({limits: LIMITS} as Device, polygon);
  expect(assembleSimplifiedPolygon(opened, Uint32Array.of(1, 0, 1, 1))).toEqual({
    type: 'Polygon',
    coordinates: [
      [
        [0, 0],
        [2, 0],
        [2, 2],
        [0, 0]
      ]
    ]
  });
  expect(() => assembleSimplifiedPolygon(opened, Uint32Array.of(1, 0, 0, 1))).toThrow(
    /collapsed ring/
  );
});

it('declines unsupported multipart settings and requires a borrowed device on direct runs', async () => {
  const multipoint = makeRun(
    [
      {
        type: 'Feature',
        geometry: {
          type: 'MultiPoint',
          coordinates: [
            [0, 0],
            [1, 1]
          ]
        },
        properties: {}
      }
    ],
    {meters: 1000}
  );
  const multiline = makeRun(
    [
      {
        type: 'Feature',
        geometry: {
          type: 'MultiLineString',
          coordinates: [
            [
              [0, 0],
              [1, 1]
            ],
            [
              [2, 2],
              [3, 3]
            ]
          ]
        },
        properties: {}
      }
    ],
    {tolerance: 0.1}
  );
  expect(buffer.supports?.(multipoint)).toBe(false);
  expect(simplify.supports?.(multiline)).toBe(false);
  const explicitBuffer: ToolRun = {...multipoint, engine: 'WebGPU'};
  const explicitSimplify: ToolRun = {...multiline, engine: 'WebGPU'};
  expect(() => buffer.supports?.(explicitBuffer)).toThrow(/Choose CPU/);
  expect(() => simplify.supports?.(explicitSimplify)).toThrow(/Choose CPU/);
  for (const engine of [buffer, convexHull, simplify])
    await expect(engine.run(multipoint)).rejects.toThrow(/live shared WebGPU device/);
});

it('preflights polygon and line surface capacities with device limits and no GPU allocation', () => {
  const device = {limits: LIMITS} as Device;
  const line = {
    type: 'LineString' as const,
    coordinates: [
      [0, 0],
      [1, 0]
    ]
  };
  const polygon = {
    type: 'Polygon' as const,
    coordinates: [
      [
        [0, 0],
        [1, 0],
        [1, 1],
        [0, 0]
      ]
    ]
  };
  expect(planBufferSurface(device, line)).toMatchObject({kind: 'lines'});
  expect(planPolygonSimplification(device, polygon)).toMatchObject({
    vertexCount: 3,
    pairCapacity: 256
  });
  const tiny = {limits: {maxBufferSize: 64, maxStorageBufferBindingSize: 64}} as Device;
  expect(() => planBufferSurface(tiny, line)).toThrow(/boundary row and intersection limit/);
  expect(() => planPolygonSimplification(tiny, polygon)).toThrow(/vertex limit/);
});

it('rejects a lattice hull that collapses at its original coordinates', () => {
  const features = [
    [0, 0],
    [1, 1],
    [2, 2],
    [-0.1, 0]
  ].map(
    (coordinates, index): MapFeature => ({
      type: 'Feature',
      geometry: {type: 'Point', coordinates},
      properties: {group: index < 3 ? 'A' : 'B'}
    })
  );
  const packed = packHullGroups(makeRun(features, {field: 'group'}), LIMITS);
  expect(() =>
    assembleHullGroups(packed, Uint32Array.of(0, 3, 4), Uint32Array.of(0, 2, 1, 3))
  ).toThrow(/certify the hull.*Choose CPU/);
});

it('rejects a polar point buffer with distinct but collinear vertices', () => {
  const feature = {
    type: 'Feature' as const,
    geometry: {type: 'Point' as const, coordinates: [0, 89]},
    properties: {}
  };
  const offsets = new Float32Array(64);
  for (let vertex = 0; vertex < 32; vertex++) offsets[2 * vertex] = vertex * 1e-7;
  expect(() => assemblePointBuffers([feature], offsets)).toThrow(
    /resolve the buffer radius.*Choose CPU/
  );
});

it('compacts repeated starts and rejects a collapsed polygon readback', () => {
  const polygon: GeoJSON.Polygon = {
    type: 'Polygon',
    coordinates: [
      [
        [0, 0],
        [0, 0],
        [0, 0],
        [0.0005, 0],
        [0.0005, 0.0005],
        [0, 0.0005],
        [0, 0]
      ]
    ]
  };
  const plan = planPolygonSimplification({limits: LIMITS} as Device, polygon);
  expect(plan.vertexCount).toBe(4);
  expect(plan.opened.coordinates[0]).toEqual([
    [0, 0],
    [0.0005, 0],
    [0.0005, 0.0005],
    [0, 0.0005]
  ]);
  // Even three distinct retained vertices cannot form a ring when they are collinear.
  const collapsed: GeoJSON.Polygon = {
    type: 'Polygon',
    coordinates: [
      [
        [0, 0],
        [1, 0],
        [2, 0],
        [2, 2]
      ]
    ]
  };
  expect(() => assembleSimplifiedPolygon(collapsed, Uint32Array.of(1, 1, 1, 0))).toThrow(
    /collapsed ring/
  );
  expect(() =>
    assembleSimplifiedPolygon(
      {
        type: 'Polygon',
        coordinates: [polygon.coordinates[0].slice(0, -1)]
      },
      Uint32Array.of(1, 1, 1, 0, 0, 0)
    )
  ).toThrow(/collapsed ring/);
});

it('reserves surface buffer scratch before allocating a 400-vertex line', () => {
  const device = {limits: LIMITS} as Device;
  const geometry: GeoJSON.LineString = {
    type: 'LineString',
    coordinates: Array.from({length: 400}, (_, index) => [index / 1000, (index % 3) / 1000])
  };
  expect(() => planBufferSurface(device, geometry)).toThrow(/64 MiB WebGPU byte budget/);
});

it('destroys owned graph resources exactly once if cancellation arrives during compilation', async () => {
  const device = new NullDevice({});
  Object.defineProperty(device, 'type', {value: 'webgpu'});
  Object.assign(device.limits, LIMITS, {minStorageBufferOffsetAlignment: 256});
  const controller = new AbortController();
  const destroyCompiled = vi.fn();
  const encode = vi.fn();
  const destroyGraph = vi.spyOn(GPUCommandGraph.prototype, 'destroy');
  const destroyDevice = vi.spyOn(device, 'destroy');
  const compile = vi
    .spyOn(GPUCommandGraph.prototype, 'compileAsync')
    .mockImplementation(async () => {
      controller.abort();
      return {encode, destroy: destroyCompiled} as unknown as CompiledGPUCommandGraph;
    });
  const bufferDestructors: ReturnType<typeof vi.fn>[] = [];
  try {
    await expect(
      runVectorGraph(
        device,
        controller.signal,
        'cancel-during-compilation',
        async ({storage, submit}) => {
          for (const name of ['positions', 'result']) {
            const {buffer} = storage(name, 'float32', 2);
            const destroy = vi.fn();
            vi.spyOn(buffer, 'destroy').mockImplementation(destroy);
            bufferDestructors.push(destroy);
          }
          await submit();
        }
      )
    ).rejects.toMatchObject({name: 'AbortError'});
    expect(compile).toHaveBeenCalledOnce();
    expect(encode).not.toHaveBeenCalled();
    expect(destroyCompiled).toHaveBeenCalledOnce();
    expect(destroyGraph).toHaveBeenCalledOnce();
    expect(bufferDestructors).toHaveLength(2);
    for (const destroy of bufferDestructors) expect(destroy).toHaveBeenCalledOnce();
    expect(destroyDevice).not.toHaveBeenCalled();
  } finally {
    compile.mockRestore();
    destroyGraph.mockRestore();
    destroyDevice.mockRestore();
  }
});

it('checks the graph’s declared scratch budget before allocating any transient buffers', async () => {
  const device = new NullDevice({});
  Object.defineProperty(device, 'type', {value: 'webgpu'});
  Object.assign(device.limits, LIMITS, {minStorageBufferOffsetAlignment: 256});
  const allocate = vi.spyOn(device, 'createBuffer');
  try {
    await expect(
      runVectorGraph(
        device,
        new AbortController().signal,
        'large-surface',
        async ({graph, submit}) => {
          for (const id of ['noding-scratch', 'assembly-scratch']) {
            graph.createTransientBuffer({id, byteLength: 34 * 1024 ** 2, usage: Buffer.STORAGE});
          }
          await submit();
        },
        'GPUBufferSurface'
      )
    ).rejects.toThrow(/64 MiB WebGPU byte budget/);
    expect(allocate).not.toHaveBeenCalled();
  } finally {
    allocate.mockRestore();
  }
});

it('preflights the buffer workflow budget before allocation and counts only selected fields', async () => {
  const device = new NullDevice({});
  Object.defineProperty(device, 'type', {value: 'webgpu'});
  Object.assign(device.limits, LIMITS, {minStorageBufferOffsetAlignment: 256});
  const allocate = vi.spyOn(device, 'createBuffer');
  const input = makeRun(
    [
      {
        type: 'Feature',
        geometry: {type: 'Point', coordinates: [0, 0]},
        properties: {selected: null}
      },
      {type: 'Feature', geometry: {type: 'Point', coordinates: [1, 1]}, properties: {excluded: 1}}
    ],
    {meters: 100}
  );
  try {
    const overRows = {...input, device, outputLimits: {rows: 1}};
    await expect(buffer.run(overRows)).rejects.toThrow(/1-row output budget/);
    const overCells = {...input, device, rows: [0], outputLimits: {cells: 2}};
    await expect(buffer.run(overCells)).rejects.toThrow(/2-cell output budget/);

    // Three cells fit one row and the selected field. The unselected field must not consume slots.
    const controller = new AbortController();
    const exactlyFits = {
      ...input,
      device,
      rows: [0],
      outputLimits: {cells: 3},
      signal: controller.signal,
      progress: () => controller.abort()
    };
    await expect(buffer.run(exactlyFits)).rejects.toMatchObject({name: 'AbortError'});
    expect(allocate).not.toHaveBeenCalled();
  } finally {
    allocate.mockRestore();
  }
});

const polygonLimitCases: {
  toolId: string;
  values: ToolValues;
  progressMessage: string;
  limit: RegExp;
}[] = [
  {
    toolId: 'buffer',
    values: {meters: 20},
    progressMessage: 'Computing buffer surfaces on WebGPU',
    limit: /256 line or polygon features.*choose CPU/
  },
  {
    toolId: 'simplify',
    values: {tolerance: 0},
    progressMessage: 'Simplifying polygons on WebGPU',
    limit: /256 polygon features.*choose CPU/
  }
];

it.each(polygonLimitCases)('uses GPU at the $toolId polygon limit and falls back above it', async ({
  toolId,
  values,
  progressMessage,
  limit
}) => {
  const tool = processingTools.find(entry => entry.id === toolId);
  if (!tool) throw new Error('Missing registered tool ' + toolId);
  const device = new NullDevice({});
  Object.defineProperty(device, 'type', {value: 'webgpu'});
  Object.assign(device.limits, LIMITS, {minStorageBufferOffsetAlignment: 256});
  const input = makeRun(
    Array.from({length: 257}, (_, row): MapFeature => {
      const west = row / 1000;
      const east = west + 0.0005;
      return {
        type: 'Feature',
        geometry: {
          type: 'Polygon',
          coordinates: [
            [
              [west, 0],
              [east, 0],
              [east, 0.0005],
              [west, 0.0005],
              [west, 0]
            ]
          ]
        },
        properties: {row}
      };
    }),
    values
  );
  const controller = new AbortController();
  const gpuReached = new Error('Reached the WebGPU pass');
  const progress = vi.fn((_fraction: number, message: string) => {
    if (message === progressMessage) controller.abort(gpuReached);
  });
  const atLimit = {
    ...input,
    device,
    rows: input.rows.slice(0, 256),
    progress,
    signal: controller.signal
  };
  await expect(runTool(tool, atLimit)).rejects.toBe(gpuReached);
  expect(progress).toHaveBeenCalledWith(0, progressMessage);

  const aboveLimit = {...input, device};
  const fallback = await runTool(tool, aboveLimit);
  expect(getResultEngine(fallback)).toBe('CPU');
  expect(fallback.features.map(feature => feature.properties['row'])).toEqual(input.rows);
  await expect(runTool(tool, {...aboveLimit, engine: 'WebGPU'})).rejects.toThrow(limit);
}, 15000);

it('declines more than 100,000 selected rows before scanning Buffer geometry', () => {
  const input = makeRun(
    [
      {
        type: 'Feature',
        geometry: {type: 'Point', coordinates: [0, 0]},
        properties: {}
      }
    ],
    {meters: 20}
  );
  const candidate = {...input, rows: new Array<number>(100_001).fill(0)};
  const supports = processingTools.find(tool => tool.id === 'buffer')?.engines?.WebGPU?.supports;
  expect(supports?.(candidate)).toBe(false);
  const explicit: ToolRun = {...candidate, engine: 'WebGPU'};
  expect(() => supports?.(explicit)).toThrow(/100,000.*choose CPU/);
});

it.each([
  {fips: '08001', name: 'Adams', workingBytes: 188_206_104},
  {fips: '08005', name: 'Arapahoe', workingBytes: 189_793_952}
])('buffers $name County on CPU and explains the WebGPU refusal', async ({
  fips,
  name,
  workingBytes
}) => {
  const path = new URL(
    '../../../examples/deck/spatial-analysis-showcase/public/data/us-counties/counties.geojson',
    import.meta.url
  );
  const {features} = JSON.parse(readFileSync(path, 'utf8')) as {features: MapFeature[]};
  const county = features.find(feature => feature.properties['fips'] === fips);
  if (county?.geometry.type !== 'MultiPolygon' && county?.geometry.type !== 'Polygon')
    throw new Error('Missing county geometry for ' + name + '.');
  const plan = getSurfaceBufferSizing(county.geometry);
  expect(plan.workingBytes).toBe(workingBytes);

  const tool = processingTools.find(entry => entry.id === 'buffer');
  if (!tool) throw new Error('Missing registered Buffer tool.');
  const device = new NullDevice({});
  Object.defineProperty(device, 'type', {value: 'webgpu'});
  Object.assign(device.limits, LIMITS, {minStorageBufferOffsetAlignment: 256});
  const input = {...makeRun([county], {meters: 1000}), device};
  const allocate = vi.spyOn(device, 'createBuffer');
  try {
    const result = await runTool(tool, input);
    expect(getResultEngine(result)).toBe('CPU');
    expect(result.features[0].properties['name']).toBe(name);
    const reason = /GPUBufferSurface exceeds the 64 MiB WebGPU byte budget.*choose CPU/;
    await expect(runTool(tool, {...input, engine: 'WebGPU'})).rejects.toThrow(reason);
    await expect(buffer.run(input)).rejects.toThrow(reason);
    expect(allocate).not.toHaveBeenCalled();
  } finally {
    allocate.mockRestore();
  }
});

it.each([1000, 10_000])('buffers a New York–Denver route on CPU at %i meters', async meters => {
  const tool = processingTools.find(entry => entry.id === 'buffer');
  if (!tool) throw new Error('Missing registered Buffer tool.');
  const device = new NullDevice({});
  Object.defineProperty(device, 'type', {value: 'webgpu'});
  Object.assign(device.limits, LIMITS, {minStorageBufferOffsetAlignment: 256});
  const feature: MapFeature = {
    type: 'Feature',
    geometry: {
      type: 'LineString',
      coordinates: [
        [-74.006, 40.7128],
        [-104.9903, 39.7392]
      ]
    },
    properties: {name: 'New York to Denver'}
  };
  const input = {...makeRun([feature], {meters}), device};
  const allocate = vi.spyOn(device, 'createBuffer');
  try {
    const result = await runTool(tool, input);
    expect(getResultEngine(result)).toBe('CPU');
    expect(result.features).toHaveLength(1);
    expect(result.features[0].geometry.type).toBe('Polygon');
    expect(result.features[0].properties).toEqual(feature.properties);
    const reason = /exceeds its 1,000 km local frame.*Choose CPU/;
    await expect(runTool(tool, {...input, engine: 'WebGPU'})).rejects.toThrow(reason);
    await expect(buffer.run(input)).rejects.toThrow(reason);
    expect(allocate).not.toHaveBeenCalled();
  } finally {
    allocate.mockRestore();
  }
});

it('includes the chosen radius when admitting a line near the WebGPU frame limit', () => {
  const input = makeRun(
    [
      {
        type: 'Feature',
        geometry: {
          type: 'LineString',
          coordinates: [
            [-8.95, 0],
            [8.95, 0]
          ]
        },
        properties: {}
      }
    ],
    {meters: 1000}
  );
  expect(supportsBufferSelection(input)).toBe(true);
  expect(supportsBufferSelection({...input, values: {meters: 10_000}})).toBe(false);
});

it('publishes reordered raster precision in buffered rows without retaining obsolete lattice geometry', async () => {
  const device = new NullDevice({});
  Object.defineProperty(device, 'type', {value: 'webgpu'});
  Object.assign(device.limits, LIMITS, {
    maxStorageBuffersPerShaderStage: 8,
    minStorageBufferOffsetAlignment: 256,
    maxComputeWorkgroupsPerDimension: 65_535,
    maxComputeInvocationsPerWorkgroup: 256,
    maxComputeWorkgroupSizeX: 256,
    maxComputeWorkgroupStorageSize: 16_384
  });
  const value = Math.fround(0.1);
  const layer = createLayer(
    {
      name: 'Source raster',
      features: [0, 0.01, 0.02].map(
        (longitude, row): MapFeature => ({
          type: 'Feature',
          geometry: {type: 'Point', coordinates: [longitude, 0]},
          properties: {row, whole: value, mixed: value}
        })
      ),
      summary: [
        {
          label: 'grid',
          value: JSON.stringify({
            width: 3,
            height: 1,
            firstCenter: [0, 0],
            spacing: [0.01, 0.01],
            float32Bands: ['whole'],
            float32Cells: {mixed: [2]}
          })
        }
      ]
    },
    'source-raster'
  );
  const offsets = new Float32Array(128);
  for (let vertex = 0; vertex < 64; vertex++) {
    const angle = (vertex * Math.PI) / 16;
    offsets[2 * vertex] = Math.sin(angle) / 1000;
    offsets[2 * vertex + 1] = Math.cos(angle) / 1000;
  }
  const compile = vi.spyOn(GPUCommandGraph.prototype, 'compileAsync').mockResolvedValue({
    encode() {},
    destroy() {}
  } as unknown as CompiledGPUCommandGraph);
  const createBuffer = device.createBuffer.bind(device);
  const allocate = vi.spyOn(device, 'createBuffer').mockImplementation(props => {
    const resource = createBuffer(props);
    if (resource.id === 'moran-workspace-point-buffer-offsets')
      vi.spyOn(resource, 'readAsync').mockResolvedValue(new Uint8Array(offsets.buffer));
    return resource;
  });
  try {
    const result = await buffer.run({
      layer,
      layers: [layer],
      kind: layer.kind,
      rows: [2, 0],
      values: {meters: 100},
      signal: new AbortController().signal,
      device
    });
    expect(result.features.map(feature => feature.properties['row'])).toEqual([2, 0]);
    expect(result.summary).toEqual([
      {label: 'float32Fields', value: '["whole"]'},
      {label: 'float32Rows', value: '{"mixed":[0]}'}
    ]);
  } finally {
    allocate.mockRestore();
    compile.mockRestore();
  }
});
