// vis.gl analysis
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import {GPUData, GPUVector} from '@luma.gl/graph/api';
import {GPU_IRREGULAR_TEMPORAL_AXIS, type GPUTemporalContext} from '../contracts/temporal-context';
import {
  getTypedArrayName,
  validateGPUStorageBindingByteLength,
  validateMaximumCount,
  validateRequirement
} from '../kernels/gpu-contributor-utils';
import type {PreparedArrowAnalyticsTimeColumn} from './arrow-analytics-normalization';
import {
  isArrowAnalyticsTimeUnit,
  type PreparedArrowAnalyticsTimeSpanColumn
} from './arrow-analytics-time-spans';

// Empty chunks keep a nonzero backing buffer with room for either supported row width.
const EMPTY_TIME_UPLOAD_WORD_COUNT = 2;

export type GPUTimeVectorFromPreparedArrowColumn = {
  timestamps: GPUVector<'uint32x2'>;
  validity: GPUVector<'uint32'>;
  metadata: PreparedArrowAnalyticsTimeColumn;
  destroy(): void;
};

/** An upload together with the context of its `timestamps`; see `makeGPUTimeVectorFromPreparedArrowColumn`. */
export type GPUTimeVectorWithTemporalContext = GPUTimeVectorFromPreparedArrowColumn & {
  /** Unit, Unix epoch, Int64-word encoding and time zone of `timestamps`. */
  temporalContext: GPUTemporalContext;
};

/**
 * Describes a prepared column as uploaded: Int64 words of its own unit counted from the Unix epoch,
 * which is what Arrow timestamps and dates store and what declaring a unit for an Int64 column
 * asserts (spread another `epoch` over the result otherwise). The axis is irregular because
 * spacing is never read from the rows.
 */
export function getGPUTemporalContextFromPreparedArrowColumn(
  column: PreparedArrowAnalyticsTimeColumn
): GPUTemporalContext {
  return Object.freeze({
    unit: column.unit,
    epoch: 'unix',
    encoding: 'int64-words',
    ...(column.timeZone ? {timeZone: column.timeZone} : {}),
    axis: GPU_IRREGULAR_TEMPORAL_AXIS
  });
}

/** Uploads exact time words and validity independently of dataframe scalar arithmetic. */
export function makeGPUTimeVectorFromPreparedArrowColumn(
  device: Device,
  column: PreparedArrowAnalyticsTimeColumn
): GPUTimeVectorWithTemporalContext {
  if (
    column.chunks.length !== column.validity.length ||
    column.chunks.some((chunk, index) => chunk.length !== column.validity[index].length * 2)
  ) {
    throw new Error('Time words and validity must preserve identical batch topology');
  }
  const temporalContext = getGPUTemporalContextFromPreparedArrowColumn(column);
  const {values, validity, destroy} = uploadTimeVectors(
    device,
    column.name,
    'uint32x2',
    column.chunks,
    column.validity
  );
  return {timestamps: values, validity, metadata: column, temporalContext, destroy};
}

/** The caller owns this upload and releases both vectors with destroy(). */
export type GPUTimeSpanVectorFromPreparedArrowColumn<
  Column extends PreparedArrowAnalyticsTimeSpanColumn = PreparedArrowAnalyticsTimeSpanColumn
> = {
  values: GPUVector<Column['format']>;
  validity: GPUVector<'uint32'>;
  metadata: Column;
  destroy(): void;
};

/** Uploads exact duration or interval words in the format specified by the prepared column. */
export function makeGPUTimeSpanVectorFromPreparedArrowColumn<
  Column extends PreparedArrowAnalyticsTimeSpanColumn
>(device: Device, column: Column): GPUTimeSpanVectorFromPreparedArrowColumn<Column> {
  const operation = 'makeGPUTimeSpanVectorFromPreparedArrowColumn';
  const {name, kind, unit, units, chunks, validity} = column;
  const format: Column['format'] = column.format;
  const validLayout =
    (kind === 'duration' &&
      format === 'uint32x2' &&
      isArrowAnalyticsTimeUnit(unit) &&
      units === undefined) ||
    (kind === 'year-month' && format === 'sint32' && unit === 'month' && units === undefined) ||
    (kind === 'day-time' &&
      format === 'sint32x2' &&
      unit === undefined &&
      Array.isArray(units) &&
      units.length === 2 &&
      units[0] === 'day' &&
      units[1] === 'millisecond');
  validateRequirement(
    operation,
    validLayout,
    `column "${name}" layout received kind ${String(kind)}, format ${String(format)}, unit ${String(unit)}, units ${String(units)}; ` +
      'expected duration/uint32x2 with second, millisecond, microsecond or nanosecond, ' +
      'year-month/sint32 with month, or day-time/sint32x2 with [day, millisecond]'
  );
  const wordsPerRow = getTimeWordsPerRow(format);
  validateRequirement(
    operation,
    chunks.length === validity.length,
    `column "${name}" chunks and validity must have the same batch count; received ${chunks.length} and ${validity.length}`
  );
  for (const [batchIndex, chunk] of chunks.entries()) {
    const validityChunk = validity[batchIndex];
    validateRequirement(
      operation,
      getTypedArrayName(chunk) === 'Uint32Array' &&
        getTypedArrayName(validityChunk) === 'Uint32Array' &&
        chunk.length === validityChunk.length * wordsPerRow,
      `column "${name}" chunks[${batchIndex}] and validity[${batchIndex}] must be Uint32Array with ${wordsPerRow} value words per validity row`
    );
    for (const [part, words] of [
      ['chunks', chunk],
      ['validity', validityChunk]
    ] as const) {
      const binding = `column "${name}" ${part}[${batchIndex}]`;
      const byteLength =
        words.byteLength || EMPTY_TIME_UPLOAD_WORD_COUNT * Uint32Array.BYTES_PER_ELEMENT;
      validateGPUStorageBindingByteLength(
        device,
        operation,
        binding,
        byteLength,
        'use smaller Arrow record batches'
      );
      validateMaximumCount(
        operation,
        `${binding} byteLength (device maxBufferSize)`,
        byteLength,
        device.limits.maxBufferSize,
        'device.limits.maxBufferSize'
      );
    }
  }
  return {
    ...uploadTimeVectors<Column['format']>(device, name, format, chunks, validity),
    metadata: column
  };
}

type TimeUploadFormat = PreparedArrowAnalyticsTimeSpanColumn['format'] | 'uint32';

function uploadTimeVectors<Format extends TimeUploadFormat>(
  device: Device,
  name: string,
  format: Format,
  chunks: readonly Uint32Array[],
  validityChunks: readonly Uint32Array[]
) {
  const values: GPUData<Format>[] = [];
  const validity: GPUData<'uint32'>[] = [];
  try {
    for (let batchIndex = 0; batchIndex < chunks.length; batchIndex++) {
      values.push(uploadTimeChunk(device, chunks[batchIndex], format, name));
      validity.push(
        uploadTimeChunk(device, validityChunks[batchIndex], 'uint32', `${name}-validity`)
      );
    }
    const valueVector = new GPUVector<Format>({
      name,
      type: 'data',
      format,
      data: values,
      ownsData: true
    });
    const validityVector = new GPUVector<'uint32'>({
      name: `${name}-validity`,
      type: 'data',
      format: 'uint32',
      data: validity,
      ownsData: true
    });
    return {
      values: valueVector,
      validity: validityVector,
      destroy() {
        valueVector.destroy();
        validityVector.destroy();
      }
    };
  } catch (error) {
    for (const data of [...values, ...validity]) data.destroy();
    throw error;
  }
}

function getTimeWordsPerRow(format: TimeUploadFormat): number {
  return format === 'uint32' || format === 'sint32' ? 1 : 2;
}

function uploadTimeChunk<Format extends TimeUploadFormat>(
  device: Device,
  values: Uint32Array,
  format: Format,
  name: string
): GPUData<Format> {
  const buffer = device.createBuffer({
    id: name,
    data: values.length ? values : new Uint32Array(EMPTY_TIME_UPLOAD_WORD_COUNT),
    usage: Buffer.STORAGE | Buffer.VERTEX | Buffer.COPY_SRC | Buffer.COPY_DST
  });
  try {
    return new GPUData<Format>({
      buffer,
      format,
      length: values.length / getTimeWordsPerRow(format),
      bufferOwnership: 'adopt'
    });
  } catch (error) {
    buffer.destroy();
    throw error;
  }
}
