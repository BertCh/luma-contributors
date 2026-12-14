// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import * as arrow from 'apache-arrow';
import {expect, it, vi} from 'vitest';
import {createIDWSession} from '../src/interpolation/session';
import {createResidentPoints} from '../src/workspace/resident-points';

it('keeps Arrow sample rows aligned through masked IDW without input readback', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Resident points require WebGPU');
  const point = new arrow.FixedSizeList(2, new arrow.Field('xy', new arrow.Float64(), false));
  const table = new arrow.Table({
    shape: arrow.vectorFromArray(
      [[0.5, 1.5], null, [0.5, 0.5], [1.5, 0.5], [NaN, NaN], [1.5, 1.5], [1.5, 0.5]],
      point
    ),
    value: arrow.vectorFromArray([0, 99, 12, null, 99, 99, Infinity], new arrow.Float64()),
    include: arrow.vectorFromArray([1, 1, 1, 1, 1, 0, 1], new arrow.Uint8())
  });
  table.schema.fields[0].metadata.set('ARROW:extension:name', 'geoarrow.point');
  const batches = table.slice(0, 4).concat(table.slice(4));
  const points = await createResidentPoints(device, batches, {
    valueColumn: 'value',
    maskColumn: 'include'
  });
  const release = points.retain();
  points.destroy();
  points.destroy();
  try {
    const {sampleCount, masked, mask, positions, values} = points;
    expect(masked).toBe(true);
    const reads = [positions, values, mask!].map(buffer => vi.spyOn(buffer, 'readAsync'));
    const session = await createIDWSession(device, {
      sampleCount,
      masked,
      width: 2,
      height: 2,
      bounds: [0, 0, 2, 2]
    });
    try {
      const prediction = session.run({...points, settings: {searchRadius: 3}});
      const bytes = await prediction.values.readAsync();
      const result = new Float32Array(bytes.buffer, bytes.byteOffset, 4);
      [0, 4, 12, 8].forEach((value, index) => expect(result[index]).toBeCloseTo(value, 4));
      for (const read of reads) expect(read).not.toHaveBeenCalled();
      const flags = await mask!.readAsync();
      expect([...new Uint32Array(flags.buffer, flags.byteOffset, sampleCount)]).toEqual([
        1, 0, 1, 0, 0, 0, 0
      ]);
    } finally {
      session.destroy();
    }
  } finally {
    vi.restoreAllMocks();
    release();
    release();
  }
  expect(points.positions.destroyed && points.values.destroyed && points.mask?.destroyed).toBe(
    true
  );
  expect(points.retain).toThrow('released');
}, 60000);
