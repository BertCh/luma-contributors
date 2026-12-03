// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {makeCPUVectorFromGPUVector} from '@luma.gl/graph/gpu-data';
import * as arrow from 'apache-arrow';
import {expect, it} from 'vitest';
import {prepareArrowTableForGPUAnalytics} from '../../src/analysis-core/graph-support/arrow-analytics-normalization';
import {makeGPUTimeSpanVectorFromPreparedArrowColumn} from '../../src/analysis-core/graph-support/arrow-analytics-time-upload';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {
  encodeExpectedTimeSpanRows,
  EXPECTED_TIME_SPAN_NAMES,
  makeArrowTimeSpansFixture,
  readArrowTimeSpanRows
} from './arrow-analytics-time-spans-oracle';

it('uploads the same signed words, validity and batch boundaries as Arrow JS decodes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const source = makeArrowTimeSpansFixture();
  const prepared = prepareArrowTableForGPUAnalytics(source, {extendedTemporalTypes: true});
  const columns = prepared.timeSpanColumns!;
  expect(Object.keys(columns)).toEqual(EXPECTED_TIME_SPAN_NAMES);
  for (const name of EXPECTED_TIME_SPAN_NAMES) {
    const column = columns[name];
    const upload = makeGPUTimeSpanVectorFromPreparedArrowColumn(device, column);
    try {
      expect(upload.metadata).toBe(column);
      expect(upload).not.toHaveProperty('temporalContext');
      const values = await makeCPUVectorFromGPUVector(upload.values);
      const validity = await makeCPUVectorFromGPUVector(upload.validity);
      const format = name === 'calendar' ? 'sint32' : name === 'dayTime' ? 'sint32x2' : 'uint32x2';
      const width = name === 'calendar' ? 1 : 2;
      expect(values.format).toBe(format);
      expect(validity.format).toBe('uint32');
      expect(values.data.map(chunk => chunk.length)).toEqual([3, 4]);
      expect(validity.data.map(chunk => chunk.length)).toEqual([3, 4]);
      for (const [batchIndex, batch] of source.batches.entries()) {
        const expected = encodeExpectedTimeSpanRows(readArrowTimeSpanRows(batch, name), width);
        const valueChunk = values.data[batchIndex];
        const validityChunk = validity.data[batchIndex];
        expect(valueChunk.byteStride).toBe(width * Uint32Array.BYTES_PER_ELEMENT);
        expect(validityChunk.byteStride).toBe(Uint32Array.BYTES_PER_ELEMENT);
        expect(
          new Uint32Array(valueChunk.buffer, valueChunk.byteOffset, width * batch.numRows)
        ).toEqual(expected.words);
        expect(new Uint32Array(validityChunk.buffer, validityChunk.byteOffset, batch.numRows)).toEqual(
          expected.validity
        );
      }
    } finally {
      upload.destroy();
    }
  }
});

it('keeps a schema-only duration and a physical zero-row batch distinct', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const type = new arrow.DurationMillisecond();
  const emptyBatch = new arrow.RecordBatch({duration: arrow.makeData({type})});
  for (const batches of [[], [emptyBatch]]) {
    const source = new arrow.Table(emptyBatch.schema, batches);
    const prepared = prepareArrowTableForGPUAnalytics(source, {extendedTemporalTypes: true});
    const upload = makeGPUTimeSpanVectorFromPreparedArrowColumn(
      device,
      prepared.timeSpanColumns!['duration']
    );
    try {
      expect(upload.values.length).toBe(0);
      expect(upload.validity.length).toBe(0);
      const expectedLengths = batches.map(() => 0);
      expect(upload.values.data.map(chunk => chunk.length)).toEqual(expectedLengths);
      expect(upload.validity.data.map(chunk => chunk.length)).toEqual(expectedLengths);
    } finally {
      upload.destroy();
    }
  }
});
