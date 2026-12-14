// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import * as arrow from 'apache-arrow';
import {expect, it, vi} from 'vitest';
import {createResidentPoints} from '../src/workspace/resident-points';

function recordingDevice() {
  const createBuffer = vi.fn(({data}: {data: Float32Array | Uint32Array}) => ({
    data,
    destroy: vi.fn()
  }));
  const device = {
    type: 'webgpu',
    limits: {maxStorageBufferBindingSize: 1024, maxBufferSize: 1024},
    createBuffer
  } as unknown as Device;
  return {device, createBuffer};
}

function measurements() {
  const point = new arrow.FixedSizeList(2, new arrow.Field('xy', new arrow.Float64(), false));
  const table = new arrow.Table({
    shape: arrow.vectorFromArray(
      [
        [0, 0],
        [128.125, 11],
        [128.25, 10],
        [128.5, 12]
      ],
      point
    ),
    observation: arrow.vectorFromArray([100, 2, 3, 4], new arrow.Float32()),
    flag: arrow.vectorFromArray([true, false, true, null], new arrow.Bool()),
    overflow: arrow.vectorFromArray([0, 0, 1e40, 0], new arrow.Float64())
  });
  table.schema.fields[0].metadata.set('ARROW:extension:name', 'geoarrow.point');
  return table;
}

it('uses sliced logical rows, preserves the local frame and omits redundant masks', async () => {
  const {device, createBuffer} = recordingDevice();
  const table = measurements().slice(1);
  const options = {valueColumn: 'observation', localOrigin: [128, 10]} as const;
  const source = await createResidentPoints(device, table, options);
  expect(source.sampleCount).toBe(3);
  expect(source.masked).toBe(false);
  expect(source.mask).toBeUndefined();
  expect(source.frame.localOrigin).toEqual([128, 10]);
  expect(createBuffer.mock.calls.map(([{data}]) => Array.from(data))).toEqual([
    [0.125, 1, 0.25, 0, 0.5, 2],
    [2, 3, 4]
  ]);
  source.destroy();
  const filtered = await createResidentPoints(device, table, {...options, maskColumn: 'flag'});
  expect(createBuffer.mock.calls[4][0].data).toEqual(new Uint32Array([0, 1, 0]));
  filtered.destroy();
});

it('validates before uploading and rolls back a partially allocated dataset', async () => {
  const {device, createBuffer} = recordingDevice();
  const table = measurements();
  await expect(createResidentPoints(device, table, {valueColumn: 'flag'})).rejects.toThrow(
    'value column'
  );
  await expect(createResidentPoints(device, table, {valueColumn: 'overflow'})).rejects.toThrow(
    'float32 range'
  );
  await expect(
    createResidentPoints(device, table, {valueColumn: 'observation', maskColumn: 'unknown'})
  ).rejects.toThrow('mask column');
  expect(createBuffer).not.toHaveBeenCalled();
  const destroy = vi.fn();
  createBuffer
    .mockImplementationOnce(({data}) => ({data, destroy}))
    .mockImplementationOnce(() => {
      throw new Error('Allocation failed');
    });
  await expect(createResidentPoints(device, table, {valueColumn: 'observation'})).rejects.toThrow(
    'Allocation failed'
  );
  expect(destroy).toHaveBeenCalledOnce();
});
