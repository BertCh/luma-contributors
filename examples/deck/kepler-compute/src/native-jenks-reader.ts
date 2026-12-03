// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUData, GPUVector} from '@luma.gl/graph/gpu-data';
import type {KeplerMemoryReservation} from '@luma-contributors/kepler';
import {validateRequirement} from '@luma-contributors/analysis/analysis-core';
import type {NativeJenksThresholds} from './native-style-plan';

/** Bytes per row of the transferred Float32 list, the worker's sorted copy and its unique positions. */
const BYTES_PER_ROW = 4 + 4 + 8;
const ELEMENT_BYTES = 4;

export type NativeJenksReadProps = {
  source: {datasetId: string; revision: number};
  column: string;
  classCount: number;
  values: GPUVector<'float32'>;
  validity?: GPUVector<'uint32'>;
  /** Present for selected domains; nonzero rows are included. */
  mask?: GPUVector<'uint32'>;
  selectionRevision?: number;
  signal?: AbortSignal;
  /** True while the submitted mask still represents selectionRevision. */
  isCurrent?: () => boolean;
  reserveMemory(
    byteLength: number,
    memoryKind?: 'cpu' | 'gpu',
    category?: 'source' | 'output' | 'scratch' | 'readback'
  ): KeplerMemoryReservation;
  /** Receives an owned packed list of the finite values in the requested domain. */
  computeBreaks(values: Float32Array, classCount: number): Promise<number[]>;
};

type JenksReadCursor = {
  chunks: readonly GPUData<'float32' | 'uint32'>[];
  chunkIndex: number;
  offset: number;
};

function checkCurrent({signal, isCurrent}: NativeJenksReadProps): void {
  signal?.throwIfAborted();
  if (isCurrent && !isCurrent()) throw new DOMException('Jenks mask generation changed', 'AbortError');
}

function getReadByteLength(rowCount: number, byteStride: number): number {
  return rowCount ? (rowCount - 1) * byteStride + ELEMENT_BYTES : 0;
}

function createReadCursor(
  vector: GPUVector<'float32' | 'uint32'>,
  name: string,
  rowCount: number
): JenksReadCursor {
  validateRequirement(
    'native-jenks',
    Number.isSafeInteger(rowCount) &&
      rowCount >= 0 &&
      vector.length === rowCount &&
      vector.data.every(chunk => Number.isSafeInteger(chunk.length) && chunk.length >= 0) &&
      vector.data.reduce((count, chunk) => count + chunk.length, 0) === rowCount,
    `${name} must cover exactly ${rowCount} logical rows`
  );
  const chunks = vector.data.filter(chunk => chunk.length > 0);
  validateRequirement(
    'native-jenks',
    chunks.every(
      chunk =>
        Number.isSafeInteger(chunk.byteOffset) &&
        chunk.byteOffset >= 0 &&
        Number.isSafeInteger(chunk.byteStride) &&
        chunk.byteStride >= ELEMENT_BYTES &&
        Number.isSafeInteger(chunk.byteOffset + getReadByteLength(chunk.length, chunk.byteStride))
    ),
    `${name} byte layouts require nonnegative safe offsets and a safe stride of at least 4 bytes`
  );
  return {chunks, chunkIndex: 0, offset: 0};
}

function getRemainingRows(cursor: JenksReadCursor): number {
  return cursor.chunks[cursor.chunkIndex].length - cursor.offset;
}

async function readRows(cursor: JenksReadCursor, rowCount: number) {
  const chunk = cursor.chunks[cursor.chunkIndex];
  const {byteStride} = chunk;
  const byteOffset = chunk.byteOffset + cursor.offset * byteStride;
  const byteLength = getReadByteLength(rowCount, byteStride);
  cursor.offset += rowCount;
  if (cursor.offset === chunk.length) {
    cursor.chunkIndex++;
    cursor.offset = 0;
  }
  const bytes = await chunk.buffer.readAsync(byteOffset, byteLength);
  return {bytes: new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength), byteStride};
}

/**
 * Accounted readback returning revision-bound thresholds. The reservation covers the full value
 * list, the native worker's working copies and the largest chunk. Cancellation drains the
 * current chunk before releasing the reservation and skips all subsequent work.
 */
export async function readNativeJenksThresholds(
  props: NativeJenksReadProps
): Promise<NativeJenksThresholds> {
  const {column, classCount, selectionRevision, computeBreaks} = props;
  checkCurrent(props);
  const source = {...props.source};
  const rowCount = props.values.length;
  const valueCursor = createReadCursor(props.values, 'values', rowCount);
  const validityCursor = props.validity && createReadCursor(props.validity, 'validity', rowCount);
  const maskCursor = props.mask && createReadCursor(props.mask, 'mask', rowCount);
  let chunkRows = 0;
  for (const chunk of valueCursor.chunks) chunkRows = Math.max(chunkRows, chunk.length);
  let chunkBytes = chunkRows * ELEMENT_BYTES;
  for (const cursor of [valueCursor, validityCursor, maskCursor]) {
    // Each aligned run is at most one value chunk long. Include any physical padding read.
    let maximumBytes = chunkRows * ELEMENT_BYTES;
    for (const chunk of cursor?.chunks ?? []) {
      maximumBytes = Math.max(
        maximumBytes,
        getReadByteLength(Math.min(chunkRows, chunk.length), chunk.byteStride)
      );
    }
    chunkBytes += maximumBytes;
  }
  const reservation = props.reserveMemory(
    rowCount * BYTES_PER_ROW + chunkBytes,
    'cpu',
    'readback'
  );
  try {
    const finiteValues = new Float32Array(rowCount);
    let finiteCount = 0;
    for (let rowsRead = 0; rowsRead < rowCount; ) {
      checkCurrent(props);
      const runLength = Math.min(
        getRemainingRows(valueCursor),
        validityCursor ? getRemainingRows(validityCursor) : rowCount,
        maskCursor ? getRemainingRows(maskCursor) : rowCount
      );
      // Drain all sibling reads before releasing borrowed buffers, even if one read fails.
      const [valuesRead, validityRead, maskRead] = await Promise.allSettled([
        readRows(valueCursor, runLength),
        validityCursor && readRows(validityCursor, runLength),
        maskCursor && readRows(maskCursor, runLength)
      ]);
      checkCurrent(props);
      if (valuesRead.status === 'rejected') throw valuesRead.reason;
      if (validityRead.status === 'rejected') throw validityRead.reason;
      if (maskRead.status === 'rejected') throw maskRead.reason;
      const values = valuesRead.value;
      const {value: validity} = validityRead;
      const {value: mask} = maskRead;
      for (let row = 0; row < runLength; row++) {
        if (validity && !validity.bytes.getUint32(row * validity.byteStride, true)) continue;
        if (mask && !mask.bytes.getUint32(row * mask.byteStride, true)) continue;
        const value = values.bytes.getFloat32(row * values.byteStride, true);
        if (Number.isFinite(value)) finiteValues[finiteCount++] = value;
      }
      rowsRead += runLength;
    }
    // Pack the backing allocation to its exact length for transfer without a further copy.
    const values = finiteCount === rowCount ? finiteValues : finiteValues.slice(0, finiteCount);
    checkCurrent(props);
    const thresholds = await computeBreaks(values, classCount);
    checkCurrent(props);
    return {
      source,
      column,
      classCount,
      ...(selectionRevision !== undefined ? {selectionRevision} : {}),
      values: thresholds
    };
  } finally {
    reservation.release();
  }
}
