// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  ParquetDatasetBatchProvenance,
  ParquetDatasetPartitionValue
} from '@loaders.gl/tables/parquet';
import type {RecordBatch} from 'apache-arrow';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

// Documented by loaders.gl. The 5.0.3 bundled entry does not export its provenance accessor.
const PARQUET_PROVENANCE_KEY = 'loaders.gl.parquetProvenance';
const UINT32_RADIX = 0x100000000;

/** Original partition and source position for one nonempty resident chunk. */
export type GPUParquetDatasetChunk = Readonly<{
  datasetFileId: string;
  datasetFileIndex: number;
  rowGroupIndex: number;
  partitions?: Readonly<Record<string, ParquetDatasetPartitionValue>>;
  /** Dense logical row offset in this scan. */
  rowOffset: number;
  rowCount: number;
}>;

export function readPartitionedTableChunk(
  id: string,
  batch: RecordBatch,
  rowOffset: number
): {
  chunk: GPUParquetDatasetChunk;
  firstSourceRow: number;
  lastSourceRow: number;
  sourceRows: Uint32Array<ArrayBuffer>;
} {
  // Native loaders.gl batches carry their provenance in batch metadata. Composed scan
  // providers can also attach it to the schema.
  const encoded =
    batch.metadata.get(PARQUET_PROVENANCE_KEY) ?? batch.schema.metadata.get(PARQUET_PROVENANCE_KEY);
  let provenance: Partial<ParquetDatasetBatchProvenance> | undefined;
  try {
    provenance = encoded === undefined ? undefined : JSON.parse(encoded);
  } catch {
    // The same diagnostic covers missing and unreadable metadata.
  }
  validateRequirement(
    id,
    typeof provenance?.datasetFileId === 'string' &&
      provenance.datasetFileId.length > 0 &&
      provenance.rowCount === batch.numRows,
    'source.scan must supply loaders.gl dataset provenance with a file ID and matching rowCount'
  );
  const {
    datasetFileId,
    datasetFileIndex = -1,
    rowGroupIndex = -1,
    datasetPartitions,
    rowOffset: fileRowOffset = -1,
    rowIndices
  } = provenance;
  validateCapacity(
    id,
    'source.scan datasetFileIndex',
    datasetFileIndex,
    0,
    Number.MAX_SAFE_INTEGER
  );
  validateCapacity(id, 'source.scan rowGroupIndex', rowGroupIndex, 0, Number.MAX_SAFE_INTEGER);
  validateCapacity(id, 'source.scan rowOffset', fileRowOffset, 0, Number.MAX_SAFE_INTEGER);
  validateRequirement(
    id,
    rowIndices === undefined ||
      (Array.isArray(rowIndices) &&
        rowIndices.length === batch.numRows &&
        rowIndices[0] === fileRowOffset),
    'source.scan rowIndices must have one absolute row per batch row starting at rowOffset'
  );

  let lastSourceRow = fileRowOffset + (batch.numRows - 1);
  if (rowIndices === undefined) {
    validateCapacity(
      id,
      'source.scan last source row',
      lastSourceRow,
      fileRowOffset,
      Number.MAX_SAFE_INTEGER
    );
  } else {
    // The sparse list comes from scan metadata. Its order and range cannot be inferred
    // from the endpoints, so check it at the metadata boundary before packing.
    let previousRow = fileRowOffset - 1;
    for (const sourceRow of rowIndices) {
      validateCapacity(
        id,
        'source.scan sparse source row',
        sourceRow,
        previousRow + 1,
        Number.MAX_SAFE_INTEGER
      );
      previousRow = sourceRow;
    }
    lastSourceRow = previousRow;
  }
  const sourceRows = new Uint32Array(batch.numRows * 2);
  for (let rowIndex = 0; rowIndex < batch.numRows; rowIndex++) {
    const sourceRow = rowIndices?.[rowIndex] ?? fileRowOffset + rowIndex;
    sourceRows[2 * rowIndex] = sourceRow % UINT32_RADIX;
    sourceRows[2 * rowIndex + 1] = Math.floor(sourceRow / UINT32_RADIX);
  }

  const chunk = Object.freeze({
    datasetFileId,
    datasetFileIndex,
    rowGroupIndex,
    partitions: datasetPartitions ? Object.freeze({...datasetPartitions}) : undefined,
    rowOffset,
    rowCount: batch.numRows
  });
  return {chunk, firstSourceRow: fileRowOffset, lastSourceRow, sourceRows};
}
