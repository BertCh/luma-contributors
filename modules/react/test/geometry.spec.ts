// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import * as arrow from 'apache-arrow';
import {createGeoArrowGeometrySession} from '../src/geospatial/geoarrow';
import {expect, it, vi} from 'vitest';
import {createPointInPolygonSession, type PointInPolygonSetup} from '../src/geometry';

// Each square spans two units. The left square has an interior hole.
const data: PointInPolygonSetup['data'] = {
  count: 2,
  vertices: new Float32Array([
    0, 0, 2, 0, 2, 2, 0, 2, 0.5, 0.5, 0.5, 1.5, 1.5, 1.5, 1.5, 0.5, 2, 0, 4, 0, 4, 2, 2, 2
  ]),
  ringOffsets: new Uint32Array([0, 4, 8, 12]),
  polygonOffsets: new Uint32Array([0, 2, 3]),
  featureOffsets: new Uint32Array([0, 1, 2])
};

it('keeps assignments resident and only reruns the zonal reduction on value updates', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Geometry requires WebGPU');
  const session = await createPointInPolygonSession(device, {
    data,
    pointCount: 6,
    statistics: true,
    geographic: true
  });
  const points = new Float32Array([0.25, 1, 1, 1, 2, 1, 3, 1, 3, 1.5, 6, 1]);
  const positions = device.createBuffer({data: points, usage: Buffer.STORAGE | Buffer.COPY_DST});
  const values = new Float32Array([1, 2, 3, 9, Number.NaN, 12]);
  const reads = vi.spyOn(positions, 'readAsync');
  try {
    const first = await session.run({positions, values});
    expect(first.joinRevision).toBe(1);
    expect(new Uint32Array((await first.pointFeatureRows.readAsync()).buffer)).toEqual(
      new Uint32Array([0, 0xffffffff, 1, 1, 1, 0xffffffff])
    );
    expect(first.isCurrent()).toBe(true);
    vi.spyOn(device, 'createBuffer').mockImplementationOnce(() => {
      throw new Error('Status staging unavailable');
    });
    await expect(first.readStatus()).rejects.toThrow('Status staging unavailable');
    const report = await first.readStatus();
    expect(report.complete).toBe(true);
    expect(Object.isFrozen(report)).toBe(true);
    expect(await first.readRow(1)).toEqual({
      count: 3,
      statistics: {validCount: 2, sum: 12, mean: 6, minimum: 3, maximum: 9}
    });
    values[2] = 7;
    const second = await session.run({positions, values, valueRevision: 1});
    expect(second.pointFeatureRows).toBe(first.pointFeatureRows);
    expect(second.statistics?.mean).toBe(first.statistics?.mean);
    expect(second.joinRevision).toBe(first.joinRevision);
    expect(first.isCurrent()).toBe(false);
    expect(await second.readStatus()).toBe(report);
    expect((await second.readRow(1)).statistics?.mean).toBe(8);
    await expect(first.readRow(1)).rejects.toThrow('no longer current');
    await expect(second.readRow(2)).rejects.toThrow(RangeError);
    positions.write(new Float32Array([0.25, 1]), 2 * 2 * 4);
    const update = {positions, values, valueRevision: 1, positionRevision: 1};
    vi.spyOn(device, 'createCommandEncoder').mockImplementationOnce(() => {
      throw new Error('Encoder unavailable');
    });
    await expect(session.run(update)).rejects.toThrow('Encoder unavailable');
    // Even with the same position revision, the failed assignment must run on retry.
    const moved = await session.run({...update, valueRevision: 2});
    expect(moved.joinRevision).toBe(2);
    expect(await moved.readStatus()).not.toBe(report);
    expect((await moved.readRow(0)).statistics?.mean).toBe(4);
    expect(reads).not.toHaveBeenCalled();
    const unpin = moved.retain();
    session.destroy();
    expect(moved.isCurrent()).toBe(false);
    expect(moved.counts.destroyed).toBe(false);
    unpin();
    unpin();
    expect(moved.counts.destroyed).toBe(true);
    expect(positions.destroyed).toBe(false);
    await expect(moved.readStatus()).rejects.toThrow('no longer current');
  } finally {
    vi.restoreAllMocks();
    session.destroy();
    positions.destroy();
  }
}, 60000);

it('refreshes positions and observations on the first bind while another session holds both uploads', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Geometry requires WebGPU');
  const setup = {data, pointCount: 1, statistics: true};
  const first = await createPointInPolygonSession(device, setup);
  const positions = Float32Array.of(0.25, 1);
  const values = Float32Array.of(4);
  try {
    const initial = await first.run({positions, values, positionRevision: 0, valueRevision: 0});
    expect((await initial.readRow(0)).statistics?.mean).toBe(4);
    positions[0] = 3;
    values[0] = 9;
    const second = await createPointInPolygonSession(device, {...setup, candidateCapacity: 1});
    try {
      const updated = await second.run({positions, values, positionRevision: 1, valueRevision: 1});
      expect((await updated.readRow(0)).count).toBe(0);
      expect((await updated.readRow(1)).statistics?.mean).toBe(9);
    } finally {
      second.destroy();
    }
  } finally {
    first.destroy();
  }
}, 60000);

it('honors closed edges, rejects invalid inputs and exposes bounded candidate loss', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Geometry requires WebGPU');
  const positions = new Float32Array([2, 1, 2.75, 1]);
  const setup = {data, pointCount: 2, boundaryRule: 'closed'} as const;
  const session = await createPointInPolygonSession(device, setup);
  try {
    const result = await session.run({positions});
    expect(result.statistics).toBeUndefined();
    expect((await result.readRow(0)).count).toBe(1);
    expect((await result.readRow(1)).count).toBe(1);
    positions[0] = 3;
    const refreshed = await session.run({positions});
    expect((await refreshed.readRow(1)).count).toBe(2);
    positions[0] = 2;
    await expect(session.run({positions: result.counts})).rejects.toThrow('alias');
    await expect(session.run({positions: new Float32Array(3)})).rejects.toThrow('4 values');
  } finally {
    session.destroy();
  }
  const limited = await createPointInPolygonSession(device, {...setup, candidateCapacity: 1});
  try {
    const result = await limited.run({positions});
    const report = await result.readStatus();
    expect(report.complete).toBe(false);
    expect(report.overflow).toBe(true);
    expect(report.candidateCount).toBeGreaterThan(1);
  } finally {
    limited.destroy();
  }
  const verified = await createPointInPolygonSession(device, {
    ...setup,
    candidateCapacity: 1,
    verify: true
  });
  const createBuffer = device.createBuffer.bind(device);
  const allocation = vi.spyOn(device, 'createBuffer');
  function reportCandidateCount(count: number) {
    allocation.mockImplementationOnce(props => {
      const staging = createBuffer(props);
      const bytes = new Uint8Array(Uint32Array.of(1, count, 0).buffer);
      vi.spyOn(staging, 'readAsync').mockResolvedValue(bytes);
      return staging;
    });
  }
  try {
    await expect(verified.run({positions})).rejects.toThrow('Retry with candidateCapacity');
    reportCandidateCount(0x7fffffff);
    await expect(verified.run({positions})).rejects.toThrow(
      /2147483647.*retry limits.*Batch points/
    );
    reportCandidateCount(0xffffffff);
    await expect(verified.run({positions})).rejects.toThrow(
      /at least 4294967295.*saturated.*Batch points/
    );
  } finally {
    allocation.mockRestore();
    verified.destroy();
  }
}, 60000);

it('releases every polygon output once when the last retained lease throws during cleanup', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Geometry requires WebGPU');
  const session = await createPointInPolygonSession(device, {data, pointCount: 1});
  const result = await session.run({positions: Float32Array.of(0.25, 1)});
  const release = result.retain();
  const buffer = result.counts;
  const destroyBuffer = buffer.destroy.bind(buffer);
  const dispose = vi.spyOn(buffer, 'destroy').mockImplementationOnce(() => {
    destroyBuffer();
    throw new Error('Output cleanup failed');
  });
  try {
    session.destroy();
    expect(result.counts.destroyed).toBe(false);
    expect(release).toThrow('PointInPolygon outputs resource cleanup failed');
    expect(result.counts.destroyed).toBe(true);
    expect(result.pointFeatureRows.destroyed).toBe(true);
    expect(result.status.candidateCount.destroyed).toBe(true);
    expect(release).not.toThrow();
    expect(dispose).toHaveBeenCalledOnce();
    expect(result.retain).toThrow('released');
  } finally {
    dispose.mockRestore();
    release();
    session.destroy();
  }
}, 60000);

it('imports GeoArrow polygon storage with its original row order and pins it until teardown', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Geometry requires WebGPU');
  const point = new arrow.FixedSizeList(2, new arrow.Field('xy', new arrow.Float64(), false));
  const list = (type: arrow.DataType) => new arrow.List(new arrow.Field('item', type, false));
  const ring = [
    [10, 20],
    [13, 20],
    [13, 23],
    [10, 23],
    [10, 20]
  ];
  const table = new arrow.Table({shape: arrow.vectorFromArray([null, [ring]], list(list(point)))});
  table.schema.fields[0].metadata.set('ARROW:extension:name', 'geoarrow.polygon');
  const source = createGeoArrowGeometrySession(device, {localOrigin: [10, 20]});
  const polygons = source.run(table);
  const reads = vi.spyOn(polygons.positions, 'readAsync');
  try {
    const session = await createPointInPolygonSession(device, {data: polygons, pointCount: 2});
    try {
      source.destroy();
      expect(polygons.positions.destroyed).toBe(false);
      const result = await session.run({positions: new Float32Array([1, 1, 4, 4])});
      expect((await result.readRow(0)).count).toEqual(0);
      expect((await result.readRow(1)).count).toEqual(1);
      expect(reads).not.toHaveBeenCalled();
    } finally {
      session.destroy();
    }
    expect(polygons.positions.destroyed).toBe(true);
  } finally {
    source.destroy();
    vi.restoreAllMocks();
  }
}, 60000);
