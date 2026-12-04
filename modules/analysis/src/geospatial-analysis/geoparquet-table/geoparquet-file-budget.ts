// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUGeoParquetTableProps} from './geoparquet-table-types';

type PageBatch = GPUGeoParquetTableProps['pageBatch']['source'];
type Column = PageBatch['columns'][number];
type Page = Column['pages'][number];

/** @internal Counts whole retained backing buffers, including descriptor aliases and subviews. */
export function countGeoParquetBackingBytes(value: object, buffers: Set<ArrayBufferLike>): number {
  const visited = new Set<object>();
  const pending: unknown[] = [value];
  let byteLength = 0;
  while (pending.length) {
    const entry = pending.pop();
    if (entry === null || typeof entry !== 'object' || visited.has(entry)) continue;
    visited.add(entry);
    const buffer = ArrayBuffer.isView(entry)
      ? entry.buffer
      : entry instanceof ArrayBuffer ||
          (typeof SharedArrayBuffer !== 'undefined' && entry instanceof SharedArrayBuffer)
        ? entry
        : undefined;
    if (buffer) {
      if (!buffers.has(buffer)) {
        buffers.add(buffer);
        byteLength += buffer.byteLength;
      }
    } else {
      for (const child of Object.values(entry)) pending.push(child);
    }
  }
  return byteLength;
}

/** @internal Bounds both the aligned upload and the separate typed arrays before planning. */
export function preflightGeoParquetPlanning(
  contributorId: string,
  batch: PageBatch,
  maximumSlotCount: number,
  maximumUploadBytes: number,
  remainingFrameBytes: number
): void {
  let uploadBytes = 0;
  let descriptorBytes = 0;
  for (const column of batch.columns) {
    validateCapacity(
      contributorId,
      'pageBatch column valueCount',
      column.valueCount,
      0,
      maximumSlotCount
    );
    const pages = column.dictionary ? [column.dictionary, ...column.pages] : column.pages;
    for (const page of pages) {
      const countName =
        page.type === 'dictionary'
          ? 'pageBatch dictionary valueCount'
          : 'pageBatch page valueCount';
      validateCapacity(contributorId, countName, page.valueCount, 0, maximumSlotCount);
      validateCapacity(
        contributorId,
        'pageBatch page byteLength',
        page.data.byteLength,
        0,
        maximumUploadBytes
      );
      validateRequirement(
        contributorId,
        page.compressionState === 'decompressed',
        'pageBatch page compressionState must be decompressed for bounded file planning'
      );
      const values = getSectionLength(contributorId, page, page.values, page.data.byteLength);
      const definitions = getSectionLength(contributorId, page, page.definitionLevels);
      const repetitions = getSectionLength(contributorId, page, page.repetitionLevels);
      const descriptors = boundPageDescriptors(
        contributorId,
        column,
        page,
        values,
        definitions,
        repetitions
      );
      descriptorBytes += descriptors;
      // Reserve four-byte alignment for values, two level streams, and a delta payload.
      // Descriptors are already word aligned.
      uploadBytes += values + definitions + repetitions + descriptors + 12;
      if (page.encoding === 'DELTA_LENGTH_BYTE_ARRAY') uploadBytes += values;
    }
  }
  validateCapacity(
    contributorId,
    'pageBatch planned upload byteLength',
    uploadBytes,
    0,
    maximumUploadBytes
  );
  validateCapacity(
    contributorId,
    'file additional planned frame byteLength',
    uploadBytes + descriptorBytes,
    0,
    remainingFrameBytes
  );
}

function getSectionLength(
  contributorId: string,
  page: Page,
  section: Page['values'],
  fallback = 0
): number {
  if (!section) return fallback;
  validateCapacity(
    contributorId,
    'pageBatch page section byteOffset',
    section.byteOffset,
    0,
    page.data.byteLength
  );
  validateCapacity(
    contributorId,
    'pageBatch page section byteLength',
    section.byteLength,
    0,
    page.data.byteLength - section.byteOffset
  );
  return section.byteLength;
}

function boundPageDescriptors(
  contributorId: string,
  column: Column,
  page: Page,
  values: number,
  definitions: number,
  repetitions: number
): number {
  const {valueCount, encoding} = page;
  // The hybrid parser produces a four-word descriptor per run. Each run consumes at
  // least one encoded header byte and emits at least one slot.
  const hybridBound = (byteLength: number) => 16 * Math.min(byteLength, valueCount);
  const levelBytes =
    (page.definitionLevelEncoding === 'RLE' && column.maxDefinitionLevel > 0
      ? hybridBound(definitions)
      : 0) +
    (page.repetitionLevelEncoding === 'RLE' && column.maxRepetitionLevel > 0
      ? hybridBound(repetitions)
      : 0);
  if (encoding === 'PLAIN') {
    // BYTE_ARRAY planning retains three uint32 vectors, each at most the header slot count.
    return levelBytes + (column.physicalType === 'BYTE_ARRAY' ? 12 * valueCount : 0);
  }
  if (page.type !== 'dictionary') {
    if (encoding === 'BYTE_STREAM_SPLIT') return levelBytes;
    if (encoding === 'RLE_DICTIONARY' || encoding === 'PLAIN_DICTIONARY') {
      return levelBytes + hybridBound(values);
    }
    // A length mini-block requires a width byte and yields a five-word descriptor.
    // Use encoded length because a malformed stream can disagree with the page header.
    if (encoding === 'DELTA_LENGTH_BYTE_ARRAY' && column.physicalType === 'BYTE_ARRAY') {
      return levelBytes + 20 * values;
    }
  }
  validateRequirement(
    contributorId,
    false,
    `pageBatch page encoding ${encoding} requires CPU fallback for bounded file planning`
  );
}
