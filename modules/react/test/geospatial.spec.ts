// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/api';
import * as arrow from 'apache-arrow';
import {createElement, StrictMode} from 'react';
import {flushSync} from 'react-dom';
import {createRoot} from 'react-dom/client';
import {expect, it, vi} from 'vitest';
import {Analysis} from '../src/core/analysis';
import {
  a5AggregationPipeline,
  createGeoArrowGeometrySession,
  geoArrowGeometryPipeline,
  readA5Status,
  useA5Aggregation,
  useGeoArrowGeometry,
  type ResidentGeoArrowGeometry
} from '../src/geospatial';

const POINT = new arrow.FixedSizeList(2, new arrow.Field('xy', new arrow.Float64(), false));
const TOKYO = [139.7623824402441, 35.677369792795794];
function geometryTable(type: arrow.DataType, encoding: string, rows: unknown[]) {
  const shape = arrow.vectorFromArray(rows, type);
  const table = new arrow.Table({shape});
  table.schema.fields[0].metadata.set('ARROW:extension:name', encoding);
  return table;
}

it('imports all six packed geometry layouts into another graph, preserving feature and vertex counts', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('GeoArrow requires WebGPU');
  const line = [
    [10, 20],
    [13, 20],
    [13, 22],
    [10, 20]
  ];
  const list = (type: arrow.DataType) => new arrow.List(new arrow.Field('item', type, false));
  const lines = list(POINT);
  const polygons = list(lines);
  const session = createGeoArrowGeometrySession(device, {
    localOrigin: [10, 20],
    sourceRowOffset: 41,
    sourceIds: new Uint32Array([100, 200])
  });
  try {
    for (const [type, encoding, row, count] of [
      [POINT, 'geoarrow.point', line[0], 2],
      [lines, 'geoarrow.multipoint', line, 4],
      [lines, 'geoarrow.linestring', line, 4],
      [polygons, 'geoarrow.multilinestring', [line], 4],
      [polygons, 'geoarrow.polygon', [line], 4],
      [list(polygons), 'geoarrow.multipolygon', [[line]], 4]
    ] as const) {
      const result = session.run(geometryTable(type, encoding, [row, null]));
      expect(result.featureCount).toBe(2);
      expect(result.positionCount).toBe(count);
      expect(result.encoding).toBe(encoding);
      const positions = vi.spyOn(result.positions, 'readAsync');
      const graph = new GPUCommandGraph(device);
      try {
        const {geometry, validity, sourceFeatureRows} = result.importToGraph(graph);
        expect(geometry.positions.length).toBe(count);
        expect(geometry.sourceIds?.length).toBe(2);
        expect(validity.length).toBe(2);
        expect(sourceFeatureRows.length).toBe(2);
        if (geometry.kind === 'polygons') {
          expect(geometry.featureOffsets.length).toBe(3);
          expect(geometry.polygonOffsets.length).toBe(2);
          expect(geometry.ringOffsets.length).toBe(2);
        }
        expect(positions).not.toHaveBeenCalled();
      } finally {
        graph.destroy();
      }
      expect([...new Uint32Array((await result.validity.readAsync()).buffer)]).toEqual([1, 0]);
      expect([...new Uint32Array((await result.sourceFeatureRows.readAsync()).buffer)]).toEqual([
        41, 42
      ]);
      expect([...new Float32Array((await result.positions.readAsync(0, 8)).buffer)]).toEqual([
        0, 0
      ]);
    }
  } finally {
    session.destroy();
    vi.restoreAllMocks();
  }
});

it('keeps a retained GeoArrow upload importable after replacement and reports currency independently', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('GeoArrow requires WebGPU');
  const session = createGeoArrowGeometrySession(device);
  const first = session.run(geometryTable(POINT, 'geoarrow.point', [TOKYO]));
  const release = first.retain();
  const graph = new GPUCommandGraph(device);
  try {
    expect(first.isCurrent()).toBe(true);
    const second = session.run(geometryTable(POINT, 'geoarrow.point', [[0, 0]]));
    expect(first.isCurrent()).toBe(false);
    expect(second.isCurrent()).toBe(true);
    expect(first.importToGraph(graph).geometry.positions.length).toBe(1);
    expect(first.positions.destroyed).toBe(false);
    session.destroy();
    expect(second.isCurrent()).toBe(false);
    expect(second.positions.destroyed).toBe(true);
  } finally {
    graph.destroy();
    release();
    release();
    session.destroy();
  }
  expect(first.positions.destroyed).toBe(true);
  expect(first.retain).toThrow('released');
  expect(() => first.importToGraph(graph)).toThrow('live upload');
}, 60000);

it('feeds Arrow positions to one A5 indexing and reduction graph with explicit status and retained inputs', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('A5 requires WebGPU');
  const source = createGeoArrowGeometrySession(device);
  const table = geometryTable(POINT, 'geoarrow.point', [TOKYO, TOKYO, [-73.9857, 40.7484], null]);
  const points = source.run(table);
  const values = device.createBuffer({
    data: new Float32Array([3, 7, NaN, 99]),
    usage: Buffer.STORAGE | Buffer.COPY_DST
  });
  const input = {
    positions: points.positions,
    mask: points.validity,
    values,
    retainInput: points.retain
  };
  const session = await a5AggregationPipeline.create(device, {
    count: 4,
    cellCapacity: 1,
    resolution: 8,
    masked: true,
    withValues: true
  });
  const reads = vi.spyOn(points.positions, 'readAsync');
  try {
    const first = session.run(input);
    source.destroy();
    expect(points.positions.destroyed).toBe(false);
    expect(reads).not.toHaveBeenCalled();
    expect(await readA5Status(first)).toEqual({
      invalidPositions: 0,
      unresolvedPositions: 0,
      lookupComplete: true,
      count: 1,
      requiredCount: 1,
      overflow: false,
      excludedRows: 2,
      aggregationComplete: true
    });
    const outputs = first.outputs;
    const key = await outputs.cells.readAsync();
    expect(new DataView(key.buffer, key.byteOffset).getBigUint64(0, true)).toEqual(
      0x872f880000000000n
    );
    expect(new Uint32Array((await outputs.rowCount.readAsync()).buffer)[0]).toBe(2);
    expect(new Float32Array((await outputs.sum!.readAsync()).buffer)[0]).toBe(10);
    expect(new Float32Array((await outputs.minimum!.readAsync()).buffer)[0]).toBe(3);
    expect(new Float32Array((await outputs.maximum!.readAsync()).buffer)[0]).toBe(7);
    values.write(new Float32Array([2, 4, 9, 99]));
    const second = session.run(input);
    expect(second.outputs.cells).toBe(outputs.cells);
    await expect(readA5Status(first)).rejects.toThrow('no longer current');
    expect(await readA5Status(second)).toMatchObject({
      count: 1,
      requiredCount: 2,
      overflow: true,
      aggregationComplete: false
    });
    expect(() => session.run({...input, values: outputs.rowCount})).toThrow('non-aliasing');
    expect(() => session.run({...input, mask: undefined})).toThrow('mask and values');
    session.destroy();
    expect(points.positions.destroyed).toBe(true);
    expect(values.destroyed).toBe(false);
    expect(points.retain).toThrow('released');
  } finally {
    session.destroy();
    source.destroy();
    values.destroy();
    vi.restoreAllMocks();
  }
}, 60000);

it('installs A5 replacement leases before cleanup and releases outputs when the last disposer throws', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('A5 requires WebGPU');
  const session = await a5AggregationPipeline.create(device, {count: 1, resolution: 4});
  const positions = device.createBuffer({usage: Buffer.STORAGE, data: Float32Array.from(TOKYO)});
  const releaseFirst = vi.fn(() => {
    throw new Error('First input cleanup failed');
  });
  const releaseSecond = vi.fn(() => {
    throw new Error('Second input cleanup failed');
  });
  const retainFirst = vi.fn(() => releaseFirst);
  const retainSecond = vi.fn(() => releaseSecond);
  try {
    const first = session.run({positions, retainInput: retainFirst});
    expect(first.isCurrent()).toBe(true);
    expect(() => session.run({positions, retainInput: retainSecond})).toThrow(
      'First input cleanup failed'
    );
    expect(first.isCurrent()).toBe(false);
    const second = session.run({positions, retainInput: retainSecond});
    expect(retainSecond).toHaveBeenCalledOnce();
    expect(releaseFirst).toHaveBeenCalledOnce();
    const release = second.retain();
    session.destroy();
    expect(second.isCurrent()).toBe(false);
    expect(second.outputs.cells.destroyed).toBe(false);
    expect(releaseSecond).not.toHaveBeenCalled();
    expect(release).toThrow('a5-aggregation resource cleanup failed');
    expect(release).not.toThrow();
    expect(releaseSecond).toHaveBeenCalledOnce();
    expect(second.outputs.cells.destroyed).toBe(true);
  } finally {
    try {
      session.destroy();
    } finally {
      positions.destroy();
    }
  }
}, 60000);

it('shares the upload and cell graph across Strict Mode consumers and keeps positions when resolution changes', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('A5 requires WebGPU');
  const table = geometryTable(POINT, 'geoarrow.point', [TOKYO, TOKYO]);
  const container = document.createElement('div');
  const root = createRoot(container);
  const uploads = vi.spyOn(geoArrowGeometryPipeline, 'create');
  const graphs = vi.spyOn(a5AggregationPipeline, 'create');
  function Cells({points, resolution}: {points: ResidentGeoArrowGeometry; resolution: number}) {
    const {result, error} = useA5Aggregation({
      count: points.featureCount,
      positions: points.positions,
      mask: points.validity,
      retainInput: points.retain,
      resolution
    });
    if (error) throw error;
    return result ? String(resolution) : null;
  }
  function Source({resolution}: {resolution: number}) {
    const {result, error} = useGeoArrowGeometry(table, {localOrigin: [0, 0]});
    if (error) throw error;
    return result ? createElement(Cells, {points: result, resolution}) : null;
  }
  function render(resolution: number) {
    flushSync(() =>
      root.render(
        createElement(
          StrictMode,
          null,
          createElement(
            Analysis,
            {device},
            createElement(Source, {resolution}),
            createElement(Source, {resolution})
          )
        )
      )
    );
  }
  try {
    render(8);
    await vi.waitFor(() => expect(container.textContent).toBe('88'), {timeout: 20000});
    render(8);
    expect(graphs).toHaveBeenCalledOnce();
    render(4);
    await vi.waitFor(() => expect(container.textContent).toBe('44'), {timeout: 20000});
    expect(graphs).toHaveBeenCalledTimes(2);
    expect(uploads).toHaveBeenCalledOnce();
  } finally {
    root.unmount();
    vi.restoreAllMocks();
  }
}, 60000);
