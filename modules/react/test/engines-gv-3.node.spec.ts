// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {GPUCommandGraph} from '@luma.gl/graph/api';
import {GPU_GEOMETRY_VALIDITY_BIT} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {expect, it, vi} from 'vitest';
import {createNullWebGPUDevice} from '../../analysis/test/utils/gpu-contributor-test-utils';
import type {MapFeature} from '../src/map/features';
import {executeTool} from '../src/workspace/processing/execution';
import checkValidity, {describeValidityIssue} from '../src/workspace/processing/gpu/check-validity';
import * as topology from '../src/workspace/processing/gpu/gv-3-geometry';
import {
  packTopologyGeometry,
  planRepair,
  planSelection,
  splitGeometryRows
} from '../src/workspace/processing/gpu/gv-3-geometry';
import repair, {assembleRepairedFeatures} from '../src/workspace/processing/gpu/repair';
import selectIntersecting, {
  recordIntersectingRows
} from '../src/workspace/processing/gpu/select-intersecting';
import type {ToolRun} from '../src/workspace/processing/types';
import {overlayTools} from '../src/workspace/processing/vector-overlay';
import {createLayer} from '../src/workspace/session';

function createInput(geometries: MapFeature['geometry'][]): ToolRun {
  const features = geometries.map(geometry => ({
    type: 'Feature' as const,
    geometry,
    properties: {sample: null}
  }));
  const layer = createLayer({name: 'Input', features}, 'input');
  return {
    layer,
    kind: layer.kind,
    rows: features.map((_, row) => row),
    layers: [layer],
    values: {},
    signal: new AbortController().signal
  };
}

it('packs multipart geometry and preserves selected-row ordinals across kind batches', () => {
  const input = createInput([
    {type: 'Point', coordinates: [10, 20]},
    {
      type: 'LineString',
      coordinates: [
        [10, 20],
        [12, 22]
      ]
    },
    {
      type: 'MultiPoint',
      coordinates: [
        [11, 20],
        [12, 20]
      ]
    },
    {
      type: 'MultiLineString',
      coordinates: [
        [
          [10, 20],
          [11, 21]
        ],
        [
          [13, 21],
          [14, 20]
        ]
      ]
    }
  ]);
  const {batches} = splitGeometryRows({...input, rows: [2, 3, 0, 1]});
  const [points, lines] = batches;
  expect(points.outputRows).toEqual([0, 2]);
  expect(lines.outputRows).toEqual([1, 3]);
  const packedPoints = packTopologyGeometry(points, [10, 20]);
  expect(packedPoints.kind).toBe('points');
  expect(packedPoints.data.featureOffsets).toEqual(Uint32Array.of(0, 2, 3));
  expect(packedPoints.data.vertices).toEqual(Float32Array.of(1, 0, 2, 0, 0, 0));
  const packedLines = packTopologyGeometry(lines, [10, 20]);
  expect(packedLines.kind).toBe('lines');
  expect(packedLines.data.featureOffsets).toEqual(Uint32Array.of(0, 2, 3));
  if (packedLines.kind === 'lines')
    expect(packedLines.data.lineOffsets).toEqual(Uint32Array.of(0, 2, 4, 6));
});

it('packs planar points at both poles and preserves multipart offsets', () => {
  const input = createInput([
    {type: 'Point', coordinates: [1, 90]},
    {
      type: 'MultiPoint',
      coordinates: [
        [2, -90],
        [3, 89.5]
      ]
    }
  ]);
  const {
    batches: [points],
    origin
  } = splitGeometryRows(input);
  const packed = packTopologyGeometry(points, origin);
  expect(packed.kind).toBe('points');
  expect(packed.data.vertices).toEqual(Float32Array.of(0, 0, 1, -180, 2, -0.5));
  expect(packed.data.featureOffsets).toEqual(Uint32Array.of(0, 1, 3));
});

it('rejects collapsed distinct vertices across points and lines in either packing order', () => {
  const input = createInput([
    {
      type: 'LineString',
      coordinates: [
        [0, 0],
        [1, 1]
      ]
    },
    {type: 'Point', coordinates: [1, 1 + 1e-8]}
  ]);
  const {
    batches: [lines, points],
    origin
  } = splitGeometryRows(input);
  const originals = new Map<string, readonly number[]>();
  packTopologyGeometry(lines, origin, originals);
  expect(() => packTopologyGeometry(points, origin, originals)).toThrow(/float32.*Choose CPU/);
  const pointOriginals = new Map<string, readonly number[]>();
  packTopologyGeometry(points, origin, pointOriginals);
  expect(() => packTopologyGeometry(lines, origin, pointOriginals)).toThrow(/float32.*Choose CPU/);
});

it('rejects row and binding limits before allocation and bounds join candidates', () => {
  const input = createInput([{type: 'Point', coordinates: [0, 0]}]);
  expect(() => splitGeometryRows({...input, rows: Array(100_001).fill(0)})).toThrow(/100,000/);
  const smallDevice = {
    limits: {maxBufferSize: 4096, maxStorageBufferBindingSize: 4096}
  } as Device;
  expect(() => planRepair(smallDevice, 80, 1)).toThrow(/noding piece bound.*limit/);
  const device = {
    limits: {maxBufferSize: 128 * 1024 ** 2, maxStorageBufferBindingSize: 128 * 1024 ** 2}
  } as Device;
  expect(() => planRepair(device, 50_000, 1)).toThrow(/repair byte budget.*limit/);
  const repairPlan = planRepair(device, 45, 9);
  expect(repairPlan.intersectionCapacity).toBe(90);
  expect(planRepair(device, 45, 9, 180).segments).toBe(774);
  const largest = repairPlan.maximumIntersectionCapacity;
  expect(planRepair(device, 45, 9, largest).intersectionCapacity).toBe(largest);
  expect(() => planRepair(device, 45, 9, largest + 1)).toThrow(/repair byte budget.*limit/);
  const {
    batches: [batch]
  } = splitGeometryRows({...input, rows: Array(1000).fill(0)});
  expect(planSelection(device, batch, batch)).toEqual({
    candidateCapacity: 500_000,
    candidateTileCapacity: 500_000
  });
});

it('uses expanded point counts and repair memory for automatic engine admission', async () => {
  const coordinates = Array<number[]>(100_000).fill([0, 0]);
  const admitted = createInput([{type: 'MultiPoint', coordinates}]);
  const overLimit = createInput([{type: 'MultiPoint', coordinates: [...coordinates, [1, 1]]}]);
  const source = createInput([{type: 'Point', coordinates: [0, 0]}]);
  const selectAgainst = (target: ToolRun['layer']) => ({
    ...source,
    layers: [...source.layers, target],
    values: {target: target.id}
  });
  const validSelection = selectAgainst({...admitted.layer, id: 'target'});
  const largeSelection = selectAgainst({...overLimit.layer, id: 'target'});
  expect(checkValidity.supports(admitted)).toBe(true);
  expect(checkValidity.supports(overLimit)).toBe(false);
  expect(selectIntersecting.supports(validSelection)).toBe(true);
  expect(selectIntersecting.supports(largeSelection)).toBe(false);
  expect(() => checkValidity.supports({...overLimit, engine: 'WebGPU'})).toThrow(/100,000/);
  const device = createNullWebGPUDevice();
  try {
    await expect(checkValidity.run({...overLimit, device})).rejects.toThrow(/100,000/);
    await expect(selectIntersecting.run({...largeSelection, device})).rejects.toThrow(/100,000/);
  } finally {
    device.destroy();
  }

  const largeRing = createInput([
    {type: 'Polygon', coordinates: [Array<number[]>(25_000).fill([0, 0])]}
  ]);
  expect(repair.supports(largeRing)).toBe(false);
  expect(() => repair.supports({...largeRing, engine: 'WebGPU'})).toThrow(/repair byte budget/);
});

it('publishes whole-field and per-cell precision on the validity result', async () => {
  const device = createNullWebGPUDevice();
  const input = createInput([{type: 'Point', coordinates: [0, 0]}]);
  const grid = {
    label: 'grid',
    value: JSON.stringify({
      width: 1,
      height: 1,
      spacing: [1, 1],
      firstCenter: [0, 0],
      float32Cells: {Filled: [0]}
    })
  };
  const precision = {label: 'float32Fields', value: '["Ratio"]'};
  const layer = createLayer(
    {
      name: 'Mixed precision',
      features: [
        {
          ...input.layer.features[0],
          properties: {Filled: Math.fround(0.7), Ratio: Math.fround(0.1)}
        }
      ],
      summary: [grid, precision]
    },
    'precision'
  );
  const readIssues = vi.spyOn(topology, 'readGeometryIssues').mockResolvedValue(Uint32Array.of(0));
  try {
    const result = await checkValidity.run({...input, layer, device});
    expect(result.summary).toEqual([grid, precision]);
    expect(result.features[0].properties).toMatchObject({invalid: 0, validityIssue: null});
  } finally {
    readIssues.mockRestore();
    device.destroy();
  }
});

it('ignores validity advisories and refuses uncertain classifications', () => {
  const bits = GPU_GEOMETRY_VALIDITY_BIT;
  expect(describeValidityIssue(bits.repeatedVertex | bits.badOrientation)).toBeNull();
  expect(describeValidityIssue(bits.selfIntersection | bits.repeatedVertex)).toBe(
    'Ring self-intersection'
  );
  expect(() => describeValidityIssue(bits.uncertain)).toThrow(/Choose CPU/);
});

it('assembles one multipart repair per source row and closes readback rings', () => {
  const input = createInput([
    {
      type: 'Polygon',
      coordinates: [
        [
          [10, 20],
          [12, 20],
          [10, 22],
          [10, 20]
        ]
      ]
    },
    {
      type: 'Polygon',
      coordinates: [
        [
          [13, 20],
          [15, 20],
          [13, 22],
          [13, 20]
        ]
      ]
    }
  ]);
  const readback = {
    sourceIds: Uint32Array.of(1, 0, 0),
    polygonOffsets: Uint32Array.of(0, 1, 2, 3),
    ringOffsets: Uint32Array.of(0, 3, 6, 9),
    vertices: Float32Array.of(3, 0, 5, 0, 3, 2, 0, 0, 2, 0, 0, 2, 0, 0, -2, 0, 0, -2)
  };
  const [first, second] = assembleRepairedFeatures(input, [10, 20], readback);
  expect(first.properties).toBe(input.layer.features[0].properties);
  expect(first.geometry).toEqual({
    type: 'MultiPolygon',
    coordinates: [
      [
        [
          [10, 20],
          [12, 20],
          [10, 22],
          [10, 20]
        ]
      ],
      [
        [
          [10, 20],
          [8, 20],
          [10, 18],
          [10, 20]
        ]
      ]
    ]
  });
  expect(second.geometry).toEqual(input.layer.features[1].geometry);
  expect(() =>
    assembleRepairedFeatures(input, [10, 20], {...readback, sourceIds: Uint32Array.of(1)})
  ).toThrow(/row 1/);
});

it('unions membership from successive target kinds while retaining original row order', () => {
  const hits = new Uint8Array(4);
  recordIntersectingRows(hits, [3, 0, 2], Uint32Array.of(0, 2));
  recordIntersectingRows(hits, [3, 0, 2], Uint32Array.of(1, 2));
  recordIntersectingRows(hits, [1], Uint32Array.of(0));
  expect(hits).toEqual(Uint8Array.of(1, 0, 0, 1));
  expect(() => recordIntersectingRows(hits, [1], Uint32Array.of(1))).toThrow(/invalid unmatched/);
});

it('requires a borrowed WebGPU device and honors an already-aborted signal', async () => {
  const input = createInput([{type: 'Point', coordinates: [0, 0]}]);
  for (const engine of [checkValidity, repair, selectIntersecting]) {
    await expect(engine.run(input)).rejects.toThrow(/live shared WebGPU device/);
    await expect(
      engine.run({...input, signal: AbortSignal.abort(new Error('Stopped'))})
    ).rejects.toThrow('Stopped');
  }
});

it('routes XYZ repairs to CPU and preserves every elevation', async () => {
  const geometry = {
    type: 'Polygon' as const,
    coordinates: [
      [
        [0, 0, 7],
        [2, 0, 8],
        [2, 2, 9],
        [0, 2, 10],
        [0, 0, 7]
      ]
    ]
  };
  const planarGeometry = {
    ...geometry,
    coordinates: geometry.coordinates.map(ring => ring.map(position => position.slice(0, 2)))
  };
  const input = createInput([geometry, planarGeometry]);
  expect(repair.supports(input)).toBe(false);
  const cpu = overlayTools.find(tool => tool.id === 'repair')!;
  const tool = {...cpu, engine: 'WebGPU' as const, engines: {CPU: cpu, WebGPU: repair}};
  const result = await executeTool(tool, input);
  expect(result.summary).toContainEqual({
    label: 'Engine selection',
    value: 'WebGPU does not support these inputs. Ran on CPU.'
  });
  expect(result.features[0].geometry).toEqual(geometry);
  await expect(executeTool(tool, {...input, engine: 'WebGPU'})).rejects.toThrow(/Choose CPU/);
  const device = createNullWebGPUDevice();
  try {
    await expect(repair.run({...input, device})).rejects.toThrow(/Choose CPU/);
    expect(repair.supports({...input, rows: [1]})).toBe(true);
  } finally {
    device.destroy();
  }
});

it('constructs contributor graphs and rolls back setup without destroying the loaned device', async () => {
  const device = createNullWebGPUDevice();
  const stopBeforeSubmission = new Error('Stop before shader compilation');
  const compile = vi
    .spyOn(GPUCommandGraph.prototype, 'compileAsync')
    .mockRejectedValue(stopBeforeSubmission);
  const input = {
    ...createInput([
      {
        type: 'Polygon',
        coordinates: [
          [
            [0, 0],
            [2, 0],
            [0, 2],
            [0, 0]
          ]
        ]
      }
    ]),
    device
  };
  try {
    await expect(checkValidity.run(input)).rejects.toBe(stopBeforeSubmission);
    await expect(repair.run(input)).rejects.toBe(stopBeforeSubmission);
    // Stop at the selection graph's compilation after supplying a clean validity status.
    vi.spyOn(topology, 'readGeometryIssues').mockResolvedValue(Uint32Array.of(0));
    await expect(selectIntersecting.run({...input, values: {target: input.layer.id}})).rejects.toBe(
      stopBeforeSubmission
    );
    expect(compile).toHaveBeenCalledTimes(3);
    expect(device.isLost).toBe(false);
  } finally {
    vi.restoreAllMocks();
    device.destroy();
  }
});
