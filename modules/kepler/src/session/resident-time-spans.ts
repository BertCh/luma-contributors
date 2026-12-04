// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {
  makeGPUTimeSpanVectorFromPreparedArrowColumn,
  validateRequirement,
  type GPUTimeSpanVectorFromPreparedArrowColumn,
  type PreparedArrowAnalyticsTable
} from '@luma-contributors/analysis/analysis-core';

export type KeplerResidentTimeSpanColumns = Readonly<
  Record<string, Readonly<GPUTimeSpanVectorFromPreparedArrowColumn>>
>;

// Matches the two-word backing allocation in the Analysis uploader for each empty chunk.
export const EMPTY_TIME_BUFFER_BYTES = 2 * Uint32Array.BYTES_PER_ELEMENT;

/** Validate dataset alignment and size the value and validity buffers before reserving GPU bytes. */
export function getTimeSpanUploadByteLength(prepared: PreparedArrowAnalyticsTable): number {
  const operation = 'KeplerComputeSession';
  let byteLength = 0;
  for (const [name, column] of Object.entries(prepared.timeSpanColumns ?? {})) {
    const property = `timeSpanColumns[${JSON.stringify(name)}]`;
    validateRequirement(
      operation,
      column.name === name &&
        !prepared.table.schema.fields.some(field => field.name === name) &&
        !Object.hasOwn(prepared.timeColumns, name),
      `${property} must match the column name and be distinct from scalar and timestamp columns`
    );
    validateRequirement(
      operation,
      column.chunks.length === prepared.sourceBatches.length &&
        column.validity.length === prepared.sourceBatches.length,
      `${property} must have one value chunk and one validity chunk per source batch (${prepared.sourceBatches.length})`
    );
    const wordsPerRow = column.format === 'sint32' ? 1 : 2;
    for (const [batchIndex, {sourceRowCount}] of prepared.sourceBatches.entries()) {
      const words = column.chunks[batchIndex];
      const validity = column.validity[batchIndex];
      validateRequirement(
        operation,
        words?.length === sourceRowCount * wordsPerRow && validity?.length === sourceRowCount,
        `${property} batch ${batchIndex} requires ${sourceRowCount * wordsPerRow} value words and ${sourceRowCount} validity rows`
      );
      byteLength +=
        (words.byteLength || EMPTY_TIME_BUFFER_BYTES) +
        (validity.byteLength || EMPTY_TIME_BUFFER_BYTES);
    }
  }
  return byteLength;
}

export function uploadResidentTimeSpans(
  device: Device,
  prepared: PreparedArrowAnalyticsTable
): KeplerResidentTimeSpanColumns {
  const columns: Record<string, KeplerResidentTimeSpanColumns[string]> = Object.create(null);
  try {
    for (const [name, column] of Object.entries(prepared.timeSpanColumns ?? {})) {
      columns[name] = Object.freeze(makeGPUTimeSpanVectorFromPreparedArrowColumn(device, column));
    }
    return Object.freeze(columns);
  } catch (error) {
    destroyResidentTimeSpans(columns);
    throw error;
  }
}

export function destroyResidentTimeSpans(columns: KeplerResidentTimeSpanColumns): void {
  for (const column of Object.values(columns)) column.destroy();
}
