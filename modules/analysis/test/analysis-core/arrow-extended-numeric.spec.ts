// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {makeGPUAnalyticsTableFromArrowTable} from '@luma.gl/graph/arrow';
import type {GPUData} from '@luma.gl/graph/gpu-data';
import * as arrow from 'apache-arrow';
import {expect, it} from 'vitest';
import {prepareArrowTableForGPUAnalytics} from '../../src/analysis-core/graph-support/arrow-analytics-normalization';
import {makeGPUTimeVectorFromPreparedArrowColumn} from '../../src/analysis-core/graph-support/arrow-analytics-time-upload';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {
  encodeExpectedTimeWords,
  EXPECTED_NUMERIC_ROWS,
  getExpectedVectorValidity,
  makeExtendedNumericSource,
  makeOffsetNumericLists
} from './arrow-extended-numeric-oracle';

async function readChunk(
  chunk: GPUData,
  ArrayType: {
    new (
      buffer: ArrayBufferLike,
      byteOffset: number,
      length: number
    ): Float32Array | Int32Array | Uint32Array;
    readonly BYTES_PER_ELEMENT: number;
  },
  width = 1
): Promise<number[]> {
  const bytes = await chunk.buffer.readAsync(
    chunk.byteOffset,
    chunk.length * width * ArrayType.BYTES_PER_ELEMENT
  );
  return Array.from(new ArrayType(bytes.buffer, bytes.byteOffset, chunk.length * width));
}

it('uploads decoded numbers, nullable packed vectors, halves and exact time', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const prepared = prepareArrowTableForGPUAnalytics(makeExtendedNumericSource(), {
    extendedNumericTypes: true
  });
  const uploaded = makeGPUAnalyticsTableFromArrowTable(device, prepared.table);
  try {
    const time = makeGPUTimeVectorFromPreparedArrowColumn(device, prepared.timeColumns['time']);
    try {
      expect(uploaded.table.batches.map(batch => batch.numRows)).toEqual([4, 3]);
      const {amount, half, position} = uploaded.table.gpuVectors;
      expect(amount.format).toBe('sint32');
      expect(half.format).toBe('float32');
      expect(position.format).toBe('float32x3');
      expect(uploaded.nullCounts['position']).toEqual([2, 1]);
      expect(time.temporalContext).toMatchObject({unit: 'nanosecond', timeZone: 'UTC'});

      for (const [batch, expected] of EXPECTED_NUMERIC_ROWS.entries()) {
        const amounts = await readChunk(amount.data[batch], Int32Array);
        const halves = await readChunk(half.data[batch], Float32Array);
        const positions = await readChunk(position.data[batch], Float32Array, 3);
        expect(position.data[batch].byteStride).toBe(12);
        expect(await readChunk(uploaded.validity['amount']!.data[batch], Uint32Array)).toEqual(
          expected.amount.map(value => Number(value !== null))
        );
        expect(await readChunk(uploaded.validity['half']!.data[batch], Uint32Array)).toEqual(
          expected.half.map(value => Number(value !== null))
        );
        expect(await readChunk(uploaded.validity['position']!.data[batch], Uint32Array)).toEqual(
          getExpectedVectorValidity(expected.position)
        );
        expected.amount.forEach((value, row) => {
          if (value !== null) expect(amounts[row]).toBe(value);
        });
        expected.half.forEach((value, row) => {
          if (value !== null) expect(halves[row]).toBe(value);
        });
        expected.position.forEach((vector, row) => {
          vector?.forEach((value, component) => {
            if (value !== null) expect(positions[row * 3 + component]).toBe(value);
          });
        });
        expect(await readChunk(time.timestamps.data[batch], Uint32Array, 2)).toEqual(
          encodeExpectedTimeWords(expected.time)
        );
        expect(await readChunk(time.validity.data[batch], Uint32Array)).toEqual(
          expected.time.map(value => Number(value !== null))
        );
      }
    } finally {
      time.destroy();
    }
  } finally {
    uploaded.table.destroy();
    for (const validity of Object.values(uploaded.validity)) validity?.destroy();
  }
});

it('uploads the same row from sliced and padded offset lists', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const childType of [new arrow.Int32(), new arrow.Int16()]) {
    for (const source of makeOffsetNumericLists(childType)) {
      const prepared = prepareArrowTableForGPUAnalytics(source, {extendedNumericTypes: true});
      const uploaded = makeGPUAnalyticsTableFromArrowTable(device, prepared.table);
      try {
        const position = uploaded.table.gpuVectors['position'];
        expect(position.format).toBe('sint32x2');
        expect(await readChunk(position.data[0], Int32Array, 2)).toEqual([20, 21]);
      } finally {
        uploaded.table.destroy();
        for (const validity of Object.values(uploaded.validity)) validity?.destroy();
      }
    }
  }
});
