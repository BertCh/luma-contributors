// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Layer} from '@deck.gl/core';
import {Buffer, type Device} from '@luma.gl/core/api';
import earcut, {deviation} from 'earcut';
import {expect, test, vi} from 'vitest';
import {
  getDisplayStorageBinding,
  packDisplayDomain,
  packDisplaySignificance
} from '../src/cartography/extension';
import {getLinkSegments, getLinkTargets, getPolygonParts} from '../src/cartography/geometry';
import {
  getAnalysisLayerId,
  RetainedAnalysisExtension,
  type RetainedAnalysisProps
} from '../src/cartography/retained';
import {createScatterRenderer} from '../src/charts/scatter-renderer';
import type {PolygonDataset} from '../src/statistics/types';

const outline = [0, 0, 4, 0, 4, 4, 0, 4];
const hole = [1, 1, 2, 1, 2, 2, 1, 2];
const island = [5, 1, 5, 2, 6, 2, 6, 1, 5, 1];
const triangle = [10, 0, 13, 0, 13, 3];
const data: PolygonDataset = {
  count: 3,
  vertices: new Float32Array([...outline, ...hole, ...island, ...triangle]),
  ringOffsets: new Uint32Array([0, 4, 8, 13, 13, 16]),
  polygonOffsets: new Uint32Array([0, 2, 3, 4, 5]),
  featureOffsets: new Uint32Array([0, 2, 3, 4]),
  columns: {}
};

test.each(['replace', 'remove'])('a throwing layer disposer leaves the %s committed', action => {
  const releasePrevious = vi.fn(() => {
    throw new Error('previous lease failed to release');
  });
  const releaseReplacement = vi.fn();
  const retainReplacement = vi.fn(() => releaseReplacement);
  const props: RetainedAnalysisProps = {retainAnalysis: () => releasePrevious};
  const layer = {state: {}, props} as unknown as Layer<RetainedAnalysisProps>;
  const {updateState, finalizeState} = RetainedAnalysisExtension.prototype;
  updateState.call(layer);

  props.retainAnalysis = action === 'replace' ? retainReplacement : undefined;
  expect(() => updateState.call(layer)).toThrow('previous lease failed to release');
  updateState.call(layer);
  finalizeState.call(layer);
  expect(releasePrevious).toHaveBeenCalledOnce();
  expect(retainReplacement).toHaveBeenCalledTimes(action === 'replace' ? 1 : 0);
  expect(releaseReplacement).toHaveBeenCalledTimes(action === 'replace' ? 1 : 0);
});

test('layer finalization detaches a throwing disposer before cleanup', () => {
  const release = vi.fn(() => {
    throw new Error('final lease failed to release');
  });
  const props: RetainedAnalysisProps = {retainAnalysis: () => release};
  const layer = {state: {}, props} as unknown as Layer<RetainedAnalysisProps>;
  const {updateState, finalizeState} = RetainedAnalysisExtension.prototype;
  updateState.call(layer);

  expect(() => finalizeState.call(layer)).toThrow('final lease failed to release');
  finalizeState.call(layer);
  expect(release).toHaveBeenCalledOnce();
});

test('distinct retained layer families reserve different Deck IDs', () => {
  const families = ['polygon', 'links', 'reachability', 'raster'] as const;
  expect(new Set(families.map(family => getAnalysisLayerId('result', family))).size).toBe(4);
  expect(getAnalysisLayerId('result', 'polygon')).toBe('result-analysis');
});

test.each([
  'destroy',
  'setup'
])('scatter %s attempts all destructors and preserves errors', phase => {
  const cleanupFailure = new Error('shader cleanup failed');
  const setupFailure = new Error('pipeline setup failed');
  const resource = () => ({destroy: vi.fn()});
  const context = resource();
  const controls = resource();
  const picking = resource();
  const vertex = resource();
  const fragment = resource();
  const pipeline = resource();
  fragment.destroy.mockImplementation(() => {
    throw cleanupFailure;
  });
  const device = {
    createCanvasContext: () => context,
    createBuffer: vi.fn().mockReturnValueOnce(controls).mockReturnValueOnce(picking),
    createShader: vi.fn().mockReturnValueOnce(vertex).mockReturnValueOnce(fragment),
    createRenderPipeline: () => {
      if (phase === 'setup') throw setupFailure;
      return pipeline;
    }
  } as unknown as Device;
  const canvas = {} as HTMLCanvasElement;
  if (phase === 'destroy') {
    const renderer = createScatterRenderer(device, canvas);
    expect(renderer.destroy).toThrow(expect.objectContaining({errors: [cleanupFailure]}));
    renderer.destroy();
    expect(pipeline.destroy).toHaveBeenCalledOnce();
  } else {
    expect(() => createScatterRenderer(device, canvas)).toThrow(
      expect.objectContaining({
        cause: setupFailure,
        errors: [setupFailure, expect.objectContaining({errors: [cleanupFailure]})]
      })
    );
    expect(pipeline.destroy).not.toHaveBeenCalled();
  }
  for (const tracked of [context, controls, picking, vertex, fragment]) {
    expect(tracked.destroy).toHaveBeenCalledOnce();
  }
});

test('cartography preserves feature identity through holes, multipart features and empty rings', () => {
  const {parts, offsets} = getPolygonParts(data);
  expect(parts.map(part => part.row)).toEqual([0, 0, 2]);
  expect([...offsets]).toEqual([0, 2, 2, 3]);
  expect(parts[0].polygon.holeIndices).toEqual([outline.length]);
  expect(parts[0].polygon.positions.buffer).toBe(data.vertices.buffer);
  expect([...parts[1].polygon.positions]).toEqual(island);
  expect([...parts[2].polygon.positions]).toEqual(triangle);
});

test('empty exteriors are skipped and empty holes never reach polygon triangulation', () => {
  const secondHole = hole.map(coordinate => coordinate + 1.5);
  const {parts, offsets} = getPolygonParts({
    count: 2,
    vertices: Float32Array.from([...hole, ...outline, ...hole, ...secondHole]),
    ringOffsets: Uint32Array.of(0, 0, 4, 8, 12, 12, 16, 16),
    polygonOffsets: Uint32Array.of(0, 2, 7),
    featureOffsets: Uint32Array.of(0, 1, 2),
    columns: {}
  });
  expect([...offsets]).toEqual([0, 0, 1]);
  expect(parts.map(part => part.row)).toEqual([1]);
  const {positions, holeIndices} = parts[0].polygon;
  expect(holeIndices).toEqual([8, 16]);
  const holes = holeIndices.map(index => index / 2);
  const triangles = earcut(positions, holes);
  expect(triangles.length).toBeGreaterThan(0);
  expect(deviation(positions, holes, 2, triangles)).toBeCloseTo(0);
});

test('link targets subtract hole areas and account for mixed winding and open or closed rings', () => {
  const targets = getLinkTargets(data);
  expect(targets[0]).toEqual({row: 0, center: [2.25, 2]});
  expect(targets[2]).toEqual({row: 2, center: [12, 1]});
});

test('reuses Deck geometry across views and rebuilds it for a replaced dataset', () => {
  expect(getPolygonParts(data)).toBe(getPolygonParts(data));
  expect(getLinkTargets(data)).toBe(getLinkTargets(data));
  expect(getPolygonParts({...data})).not.toBe(getPolygonParts(data));
  expect(getLinkTargets({...data})).not.toBe(getLinkTargets(data));
});

test('rejects out-of-range and decreasing offsets before expanding polygons or links', () => {
  const twoRows = {...data, count: 2, featureOffsets: Uint32Array.of(0, 2, 4)};
  const malformedFeatures = {
    ...twoRows,
    polygonOffsets: Uint32Array.of(0, 2, 5),
    featureOffsets: Uint32Array.of(0, 3, 2)
  };
  expect(() => getPolygonParts(malformedFeatures)).toThrow('featureOffsets');
  expect(() => getLinkTargets(malformedFeatures)).toThrow('featureOffsets');
  for (const [key, offsets] of [
    ['polygonOffsets', Uint32Array.of(0, 3, 2, 4, 5)],
    ['ringOffsets', Uint32Array.of(0, 4, 8, 12, 11, 16)]
  ] as const) {
    const malformed = {...twoRows, [key]: offsets};
    expect(() => getPolygonParts(malformed)).toThrow(key);
    expect(() => getLinkTargets(malformed)).toThrow(key);
  }
});

test('centers crossing polygons and split parts at the date line, preserving projected centers', () => {
  const crossing: PolygonDataset = {
    count: 1,
    vertices: Float32Array.of(179, 0, -179, 0, -179, 2, 179, 2),
    ringOffsets: Uint32Array.of(0, 4),
    polygonOffsets: Uint32Array.of(0, 1),
    featureOffsets: Uint32Array.of(0, 1),
    columns: {}
  };
  const split: PolygonDataset = {
    ...crossing,
    vertices: Float32Array.of(179, 0, 180, 0, 180, 2, 179, 2, -180, 0, -179, 0, -179, 2, -180, 2),
    ringOffsets: Uint32Array.of(0, 4, 8),
    polygonOffsets: Uint32Array.of(0, 1, 2),
    featureOffsets: Uint32Array.of(0, 2)
  };
  for (const dataset of [crossing, split]) {
    expect(getLinkTargets(dataset)[0].center).toEqual([180, 1]);
    expect(getLinkTargets(dataset, false)[0].center).toEqual([0, 1]);
  }
});

test('uses the dominant exterior frame for multipart display centroids in any part order', () => {
  const greenwich = [-0.05, 0, 0.05, 0, 0.05, 0.2, -0.05, 0.2];
  const east = [179, 0, 180, 0, 180, 2, 179, 2];
  const west = [-180, 0, -179, 0, -179, 2, -180, 2];
  const crossing = [179, 0, -179, 0, -179, 2, 179, 2];
  function center(parts: number[][]) {
    return getLinkTargets({
      count: 1,
      vertices: Float32Array.from(parts.flat()),
      ringOffsets: Uint32Array.from({length: parts.length + 1}, (_, index) => index * 4),
      polygonOffsets: Uint32Array.from({length: parts.length + 1}, (_, index) => index),
      featureOffsets: Uint32Array.of(0, parts.length),
      columns: {}
    })[0].center;
  }
  const [longitude, latitude] = center([greenwich, east, west]);
  for (const parts of [
    [west, greenwich, east],
    [greenwich, crossing],
    [crossing, greenwich]
  ]) {
    const [otherLongitude, otherLatitude] = center(parts);
    expect(otherLongitude).toBeCloseTo(longitude, 10);
    expect(otherLatitude).toBeCloseTo(latitude, 10);
  }
  expect(longitude).toBeGreaterThan(178);
});

test('splits only crossing geographic links and preserves their target row', () => {
  const source = {row: 4, center: [170, 1] as [number, number]};
  const ordinary = {row: 2, center: [150, 0] as [number, number]};
  const crossing = {row: 3, center: [-170, 3] as [number, number]};
  expect(getLinkSegments(source, [source, ordinary, crossing], true)).toEqual([
    {row: 2, source: [170, 1], target: [150, 0]},
    {row: 3, source: [170, 1], target: [180, 2]},
    {row: 3, source: [-180, 2], target: [-170, 3]}
  ]);
  expect(getLinkSegments(source, [crossing], false)).toEqual([
    {row: 3, source: [170, 1], target: [-170, 3]}
  ]);
});

test('display bindings validate borrowed storage and bind only the requested float32 prefix', () => {
  const device = {type: 'webgpu', limits: {maxStorageBufferBindingSize: 16}} as Device;
  const metadata = {device, byteLength: 128, usage: Buffer.STORAGE, destroyed: false};
  const buffer = metadata as Buffer;
  expect(getDisplayStorageBinding(device, buffer, 4, 'values')).toEqual({
    buffer,
    offset: 0,
    size: 16
  });
  expect(() => getDisplayStorageBinding(device, buffer, 5, 'values')).toThrow('device limit');
  expect(() =>
    getDisplayStorageBinding(device, {...metadata, byteLength: 8} as Buffer, 4, 'values')
  ).toThrow('storage range');
  expect(() =>
    getDisplayStorageBinding(device, {...metadata, destroyed: true} as Buffer, 4, 'values')
  ).toThrow('live buffer');
  expect(() =>
    getDisplayStorageBinding(device, {...metadata, device: {...device}} as Buffer, 4, 'values')
  ).toThrow('display WebGPU device');
  expect(() =>
    getDisplayStorageBinding(device, {...metadata, usage: Buffer.VERTEX} as Buffer, 4, 'values')
  ).toThrow('STORAGE');
});

test('display validators reject limits that become invalid when packed for WGSL', () => {
  expect(packDisplaySignificance(0.05, 'Map')).toBe(Math.fround(0.05));
  expect(() => packDisplaySignificance(1 - 1e-9, 'Map')).toThrow('between zero and one');
  expect(() => packDisplaySignificance(1e-50, 'Map')).toThrow('between zero and one');
  expect(() => packDisplaySignificance(Number.NaN, 'Map')).toThrow('between zero and one');
  expect(packDisplayDomain([2, -1], 'Map')).toEqual([2, -1]);
  for (const domain of [
    [0, 1e40],
    [-3e38, 3e38],
    [1, 1 + 1e-9]
  ] as const) {
    expect(() => packDisplayDomain(domain, 'Map')).toThrow('finite float32 span');
  }
});

test('display domains reject nonnumeric JavaScript endpoints without coercion', () => {
  for (const domain of [
    [null, 1],
    ['2', 4],
    [0, Symbol('value')]
  ]) {
    expect(() => packDisplayDomain(domain as unknown as [number, number], 'Map')).toThrow(
      RangeError
    );
  }
});
