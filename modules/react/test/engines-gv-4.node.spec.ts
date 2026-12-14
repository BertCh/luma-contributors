// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {GPUCommandGraph} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import {createNullWebGPUDevice} from '../../analysis/test/utils/gpu-contributor-test-utils';
import {validateMapFeatures, type MapFeature} from '../src/map/features';
import {executeTool} from '../src/workspace/processing/execution';
import clip from '../src/workspace/processing/gpu/clip';
import difference from '../src/workspace/processing/gpu/difference';
import dissolve from '../src/workspace/processing/gpu/dissolve';
import * as overlayGraph from '../src/workspace/processing/gpu/gv-4-overlay-graph';
import intersection from '../src/workspace/processing/gpu/intersection';
import type {ToolRun} from '../src/workspace/processing/types';
import {overlayTools} from '../src/workspace/processing/vector-overlay';
import {createLayer} from '../src/workspace/session';

const {
  assembleOverlayGeometry,
  createOverlayFrame,
  createOverlayPlan,
  MAXIMUM_OVERLAY_VERTICES,
  packOverlayPolygons
} = overlayGraph;

const shell = [
  [120, 20],
  [124, 20],
  [124, 24],
  [120, 24],
  [120, 20]
];
const hole = [
  [121, 21],
  [121, 22],
  [122, 22],
  [122, 21],
  [121, 21]
];
const island = [
  [126, 20],
  [127, 20],
  [127, 21],
  [126, 21],
  [126, 20]
];
const multipart: MapFeature = {
  type: 'Feature',
  geometry: {type: 'MultiPolygon', coordinates: [[shell, hole], [island]]},
  properties: {}
};
const layer = createLayer({name: 'Polygons', features: [multipart]}, 'polygons');
const input = {
  layer,
  kind: layer.kind,
  rows: [0],
  layers: [layer],
  signal: new AbortController().signal
};
const device = {type: 'webgpu', isLost: false} as Device;
const engines = {dissolve, clip, difference, intersection};
type Overlay = keyof typeof engines;

function dispatchTool(tool: Overlay) {
  const native = overlayTools.find(entry => entry.id === tool)!;
  return {
    ...native,
    engine: 'WebGPU' as const,
    engines: {CPU: {run: native.run}, WebGPU: engines[tool]}
  };
}

function rectangle(
  west: number,
  south: number,
  width = 0.5,
  group = 0,
  elevation?: number
): MapFeature {
  const east = west + width;
  const north = south + width;
  const ring = [
    [west, south],
    [east, south],
    [east, north],
    [west, north],
    [west, south]
  ];
  return {
    type: 'Feature',
    geometry: {
      type: 'Polygon',
      coordinates: [elevation === undefined ? ring : ring.map(position => [...position, elevation])]
    },
    properties: {group}
  };
}

function prepareDispatch(sources: MapFeature[], masks: MapFeature[], tool: Overlay): ToolRun {
  const source = createLayer({name: 'Source', features: sources}, 'source');
  const target = createLayer({name: 'Mask', features: masks}, 'mask');
  return {
    ...input,
    device,
    layer: source,
    kind: source.kind,
    rows: sources.map((_, row) => row),
    layers: [source, target],
    values: tool === 'dissolve' ? {field: 'group'} : {target: target.id}
  };
}

it('packs open contributor rings with multipart offsets in a shared local frame', () => {
  const originals = new Map<string, readonly number[]>();
  const packed = packOverlayPolygons(input, undefined, originals);
  expect(packed.origin).toEqual([120, 20]);
  expect(Array.from(packed.featureOffsets)).toEqual([0, 2]);
  expect(Array.from(packed.polygonOffsets)).toEqual([0, 2, 3]);
  expect(Array.from(packed.ringOffsets)).toEqual([0, 4, 8, 12]);
  expect(Array.from(packed.vertices.slice(0, 10))).toEqual([0, 0, 4, 0, 4, 4, 0, 4, 1, 1]);
  const target = createLayer(
    {
      name: 'Target',
      features: [{...multipart, geometry: {type: 'Polygon', coordinates: [island]}}]
    },
    'target'
  );
  const right = packOverlayPolygons({...input, layer: target}, packed.origin, originals);
  expect(Array.from(right.vertices)).toEqual([6, 0, 7, 0, 7, 1, 6, 1]);
});

it('closes packed shells and holes in one multipart GeoJSON result', () => {
  const frame = createOverlayFrame([120, 20, 120, 20]);
  const positions = Float32Array.from(
    [shell, hole, island].flatMap(ring =>
      ring.slice(0, -1).flatMap(([longitude, latitude]) => [longitude - 120, latitude - 20])
    )
  );
  expect(
    assembleOverlayGeometry(positions, Uint32Array.of(0, 4, 8, 12), Uint32Array.of(0, 2, 3), frame)
  ).toEqual(multipart.geometry);
  expect(
    assembleOverlayGeometry(positions, Uint32Array.of(0, 4), Uint32Array.of(0, 1), frame)
  ).toEqual({type: 'Polygon', coordinates: [shell]});
  expect(
    assembleOverlayGeometry(Float32Array.of(), Uint32Array.of(0), Uint32Array.of(0), frame)
  ).toBeUndefined();
  expect(() =>
    assembleOverlayGeometry(positions, Uint32Array.of(0, 13), Uint32Array.of(0, 1), frame)
  ).toThrow('invalid ring offsets');
});

it('closes an implicit three-vertex triangle and preserves an already closed ring', () => {
  const frame = createOverlayFrame([0, 0, 0, 0]);
  const expected = {
    type: 'Polygon',
    coordinates: [
      [
        [0, 0],
        [2, 0],
        [0, 2],
        [0, 0]
      ]
    ]
  };
  const polygons = Uint32Array.of(0, 1);
  const triangle = Float32Array.of(0, 0, 2, 0, 0, 2);
  expect(assembleOverlayGeometry(triangle, Uint32Array.of(0, 3), polygons, frame)).toEqual(
    expected
  );
  const closed = Float32Array.of(...triangle, 0, 0);
  expect(assembleOverlayGeometry(closed, Uint32Array.of(0, 4), polygons, frame)).toEqual(expected);
  const degenerate = Float32Array.of(0, 0, 2, 0, 0, 0);
  expect(() => assembleOverlayGeometry(degenerate, Uint32Array.of(0, 3), polygons, frame)).toThrow(
    'too few vertices'
  );
});

it.each([-1, 1])('restores geographic extrema in direction %s within half a cell', sign => {
  const excursion = 0.7000000476837158;
  const frame = {origin: [sign * 179.3, sign * 89.3] as [number, number], step: 2 ** -22};
  const positions = Float32Array.of(
    0,
    0,
    sign * excursion,
    0,
    sign * excursion,
    sign * excursion,
    0,
    sign * excursion
  );
  const rings = Uint32Array.of(0, 4);
  const polygons = Uint32Array.of(0, 1);
  const geometry = assembleOverlayGeometry(positions, rings, polygons, frame)!;
  expect(geometry.coordinates[0]).toContainEqual([sign * 180, sign * 90]);
  const [feature] = validateMapFeatures(
    JSON.parse(JSON.stringify([{type: 'Feature', geometry, properties: {}}]))
  );
  expect(feature.geometry).toEqual(geometry);
  positions[2] = sign;
  expect(() => assembleOverlayGeometry(positions, rings, polygons, frame)).toThrow(
    'outside geographic bounds'
  );
});

it('rejects vertex, scratch, row and pair limits before creating a graph', async () => {
  expect(() =>
    createOverlayPlan(
      'intersection',
      {vertexCount: MAXIMUM_OVERLAY_VERTICES, ringCount: 1},
      {vertexCount: 4, ringCount: 1}
    )
  ).toThrow('input vertex limit');
  expect(() => createOverlayPlan('dissolve', {vertexCount: 20_000, ringCount: 1})).toThrow(
    '256 MiB scratch budget'
  );
  await expect(
    dissolve.run({...input, device, values: {}, rows: Array<number>(4097).fill(0)})
  ).rejects.toThrow('combined feature row limit');
  const wideTarget = {...layer, id: 'wide', features: Array<MapFeature>(257).fill(multipart)};
  await expect(
    intersection.run({
      ...input,
      device,
      layers: [layer, wideTarget],
      values: {target: wideTarget.id}
    })
  ).rejects.toThrow('overlay pass limit');
});

it('asks for CPU on non-polygon input and requires a live borrowed device', async () => {
  const points = createLayer(
    {
      name: 'Points',
      features: [
        {type: 'Feature', geometry: {type: 'Point', coordinates: shell[0]}, properties: {}}
      ]
    },
    'points'
  );
  const pointInput = {...input, layer: points, kind: points.kind, values: {target: layer.id}};
  for (const engine of [clip, difference, intersection]) {
    expect(engine.supports?.(pointInput)).toBe(false);
    await expect(engine.run({...pointInput, device})).rejects.toThrow('Choose CPU');
  }
  for (const engine of [dissolve, clip, difference, intersection])
    await expect(engine.run({...input, values: {target: layer.id}})).rejects.toThrow(
      'live WebGPU device'
    );
});

it('dispatches automatic point overlay to CPU, reports an explicit WebGPU choice, and checks the target', async () => {
  const points = createLayer(
    {
      name: 'Points',
      features: [
        {
          type: 'Feature',
          geometry: {type: 'Point', coordinates: [123, 23]},
          properties: {value: null}
        }
      ]
    },
    'points'
  );
  const tool = dispatchTool('clip');
  const target = {...layer, id: 'target'};
  const pointInput = {
    ...input,
    layer: points,
    kind: points.kind,
    layers: [points, target],
    values: {target: target.id}
  };
  const result = await executeTool(tool, pointInput);
  expect(result.summary).toContainEqual({label: 'Engine', value: 'CPU'});
  expect(result.features[0].properties).toEqual({value: null});
  await expect(executeTool(tool, {...pointInput, engine: 'WebGPU'})).rejects.toThrow('Choose CPU');
  for (const engine of [clip, difference, intersection])
    await expect(engine.run({...input, device, values: {}})).rejects.toThrow(
      'Choose an available target layer'
    );
});

it.each(
  Object.keys(engines) as Overlay[]
)('falls back on CPU for an over-budget %s plan', async tool => {
  const isIntersection = tool === 'intersection';
  const sources = Array.from({length: isIntersection ? 17 : 257}, (_, row) =>
    rectangle(row % 16, Math.floor(row / 16), 0.5, row)
  );
  const masks = isIntersection
    ? sources.slice(0, 16)
    : [tool === 'difference' ? rectangle(25, 25) : rectangle(-1, -1, 20)];
  const run = prepareDispatch(sources, masks, tool);
  const result = await executeTool(dispatchTool(tool), run);
  expect(result.summary).toContainEqual({label: 'Engine', value: 'CPU'});
  expect(result.features).toHaveLength(isIntersection ? 16 : 257);
  await expect(executeTool(dispatchTool(tool), {...run, engine: 'WebGPU'})).rejects.toThrow(
    '256 overlay pass limit'
  );
});

it('selects CPU for a mask exceeding the combined feature row limit', async () => {
  const run = prepareDispatch(
    [rectangle(0, 0)],
    [rectangle(-1, -1, 3), ...Array<MapFeature>(4095).fill(rectangle(20, 20))],
    'clip'
  );
  const tool = dispatchTool('clip');
  const result = await executeTool(tool, run);
  expect(result.summary).toContainEqual({label: 'Engine', value: 'CPU'});
  expect(result.features).toHaveLength(1);
  await expect(executeTool(tool, {...run, engine: 'WebGPU'})).rejects.toThrow(
    '4,096 combined feature row limit'
  );
});

it.each(
  Object.keys(engines) as Overlay[]
)('uses CPU when %s would drop source ordinates', async tool => {
  const run = prepareDispatch(
    [rectangle(0, 0, 1, 1, 123)],
    [tool === 'difference' ? rectangle(10, 10) : rectangle(-1, -1, 3)],
    tool
  );
  const result = await executeTool(dispatchTool(tool), run);
  expect(result.summary).toContainEqual({label: 'Engine', value: 'CPU'});
  expect(result.features[0].geometry.coordinates).toEqual([
    expect.arrayContaining([expect.arrayContaining([123])])
  ]);
  await expect(executeTool(dispatchTool(tool), {...run, engine: 'WebGPU'})).rejects.toThrow(
    'Choose CPU to retain extra ordinates'
  );
});

it.each([
  'clip',
  'difference',
  'intersection'
] as const)('uses CPU when the %s mask contains extra ordinates', async tool => {
  const run = prepareDispatch(
    [rectangle(0, 0, 1)],
    [rectangle(tool === 'difference' ? 10 : -1, -1, 3, 1, 123)],
    tool
  );
  const result = await executeTool(dispatchTool(tool), run);
  expect(result.summary).toContainEqual({label: 'Engine', value: 'CPU'});
  expect(result.features).toHaveLength(1);
  await expect(executeTool(dispatchTool(tool), {...run, engine: 'WebGPU'})).rejects.toThrow(
    'Choose CPU to retain extra ordinates'
  );
});

function mockOverlayReadback(
  declarationDevice: Device,
  readback: () => Record<string, Float32Array | Uint32Array>
) {
  const compile = vi.spyOn(GPUCommandGraph.prototype, 'compileAsync');
  const createBuffer = vi.spyOn(declarationDevice, 'createBuffer');
  const destroy = vi.fn();
  // Keep real graph declaration and preflight, then write synthetic GPU output on encode.
  compile.mockResolvedValue({
    destroy,
    encode() {
      for (const [id, data] of Object.entries(readback())) {
        const buffer = createBuffer.mock.results.find(
          result => result.type === 'return' && result.value.id === id && !result.value.destroyed
        )?.value;
        if (!buffer) throw new Error('Missing overlay readback buffer ' + id);
        buffer.write(data);
      }
    }
  } as unknown as Awaited<ReturnType<GPUCommandGraph['compileAsync']>>);
  return {
    compile,
    createBuffer,
    destroy,
    restore() {
      compile.mockRestore();
      createBuffer.mockRestore();
    }
  };
}

it('prepares the contributor graph and rejects an incomplete result while releasing buffers', async () => {
  const declarationDevice = createNullWebGPUDevice();
  const inspect = vi.spyOn(overlayGraph, 'inspectPolygon');
  const submit = vi.spyOn(declarationDevice, 'submit');
  const graph = mockOverlayReadback(declarationDevice, () => ({
    'boundary-candidate-overflow': Uint32Array.of(1)
  }));
  try {
    const target = {...layer, id: 'target'};
    await expect(
      executeTool(dispatchTool('intersection'), {
        ...input,
        device: declarationDevice,
        layers: [layer, target],
        values: {target: target.id}
      })
    ).rejects.toThrow('boundary candidate capacity or precision');
    expect(inspect).toHaveBeenCalledOnce();
    expect(graph.compile).toHaveBeenCalledOnce();
    expect(submit).toHaveBeenCalledOnce();
    expect(graph.destroy).toHaveBeenCalledOnce();
    expect(
      graph.createBuffer.mock.results.every(
        result => result.type === 'return' && result.value.destroyed
      )
    ).toBe(true);
    expect(declarationDevice.isLost).toBe(false);
  } finally {
    inspect.mockRestore();
    submit.mockRestore();
    graph.restore();
    declarationDevice.destroy();
  }
});

it('checks the remaining workflow budget against emitted intersection rows and their union of fields', async () => {
  const declarationDevice = createNullWebGPUDevice();
  let pass = 0;
  const graph = mockOverlayReadback(
    declarationDevice,
    (): Record<string, Float32Array | Uint32Array> => {
      pass++;
      if (pass === 1 || pass === 4) return {};
      return {
        'feature-count': Uint32Array.of(1),
        'feature-offsets': Uint32Array.of(0, 1),
        'polygon-offsets': Uint32Array.of(0, 1),
        'ring-offsets': Uint32Array.of(0, 4),
        positions: Float32Array.of(0, 0, 0.5, 0, 0.5, 0.5, 0, 0.5)
      };
    }
  );
  const run = prepareDispatch(
    [
      {...rectangle(2, 0), properties: {omitted: 0}},
      {...rectangle(0, 0), properties: {first: 1}},
      {...rectangle(0, 0), properties: {second: 2}},
      {...rectangle(3, 0), properties: {omitted: 0}}
    ],
    [{...rectangle(0, 0), properties: {}}],
    'intersection'
  );
  const tool = dispatchTool('intersection');
  const limits = {rows: 2, cells: 10, estimatedBytes: 288};
  try {
    const result = await executeTool(tool, {
      ...run,
      device: declarationDevice,
      outputLimits: limits
    });
    expect(result.summary).toContainEqual({label: 'Engine', value: 'WebGPU'});
    expect(result.source).toContain('WebGPU (GPUPolygonOverlay)');
    expect(result.features.map(feature => feature.properties)).toEqual([{first: 1}, {second: 2}]);
    expect(pass).toBe(4);

    for (const [reducedLimits, error] of [
      [{...limits, rows: 1}, '1-row output budget'],
      [{...limits, cells: 9}, '9-cell output budget'],
      [{...limits, estimatedBytes: 287}, 'estimated output memory budget']
    ] as const) {
      pass = 0;
      await expect(
        executeTool(tool, {...run, device: declarationDevice, outputLimits: reducedLimits})
      ).rejects.toThrow(error);
      expect(pass).toBe(3);
    }
  } finally {
    graph.restore();
    declarationDevice.destroy();
  }
});
