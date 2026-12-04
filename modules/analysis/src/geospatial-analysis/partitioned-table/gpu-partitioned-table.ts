// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {
  getGPUVectorFormatFromArrowDataType,
  makeGPUAnalyticsTableFromArrowTable
} from '@luma.gl/graph/arrow';
import {GPUData, GPUVector, getGPUVectorFormatInfo} from '@luma.gl/graph/gpu-data';
import {isGPUTableIndexColumnName} from '@luma.gl/graph/gpu-tables';
import type {
  ParquetDatasetBoundingBox,
  ParquetDatasetReadOptions,
  ParquetDatasetSource
} from '@loaders.gl/tables/parquet';
import {DataType, Precision, Table} from 'apache-arrow';
import {
  validateCapacity,
  validateGPUStorageBindingByteLength,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  readPartitionedTableChunk,
  type GPUParquetDatasetChunk
} from './partitioned-table-provenance';

const CONTRIBUTOR_ID = 'partitioned-table';
// Logical offsets must fit the uint32 row domain of chunked consumers.
const MAXIMUM_ROW_COUNT = 0xfffffffe;
// Bound resident GPU memory separately from the loader's transient decode memory.
const DEFAULT_MAXIMUM_RESIDENT_BYTES = 256 * 1024 * 1024;
// Bound the number of GPU allocations per batch and the number of resident batch descriptors.
const MAXIMUM_COLUMNS = 64;
const MAXIMUM_CHUNKS = 32768;
const DEFAULT_BATCH_SIZE = 65536;
const STORAGE_USAGE = Buffer.STORAGE | Buffer.COPY_DST | Buffer.COPY_SRC;
const UINT32_ROW_BYTES = 4;
const SOURCE_ROW_BYTES = 2 * UINT32_ROW_BYTES;

type ScalarFormat = 'float32' | 'sint32' | 'uint32';
export type PartitionedTableScanFormat = ScalarFormat | `${ScalarFormat}x${2 | 3 | 4}`;
type ColumnFormats = Readonly<Record<string, PartitionedTableScanFormat>>;
type ScanOptions = Pick<
  ParquetDatasetReadOptions,
  | 'bbox'
  | 'partitions'
  | 'geometryColumn'
  | 'predicate'
  | 'batchSize'
  | 'fileConcurrency'
  | 'signal'
>;

export type PartitionedTableScanProps<Columns extends ColumnFormats = ColumnFormats> = Readonly<{
  /** Caller-owned source. Upload borrows it for one scan and leaves it open. */
  source: Pick<ParquetDatasetSource, 'scan'>;
  /** Names and exact GPU formats of the top-level numeric Arrow columns to project. */
  columns: Columns;
  /** loaders.gl scan settings. Missing descriptor statistics are handled by the source. */
  query?: ScanOptions;
  /** Budget for resident value, validity and source-row buffer payloads. Defaults to 256 MiB. */
  maximumResidentBytes?: number;
  /** Maximum number of nonempty batches retained. Defaults to 32,768. */
  maximumChunks?: number;
}>;

export type PartitionedTableScanOutput<Columns extends ColumnFormats = ColumnFormats> = Readonly<{
  /** Batch-aligned numeric vectors. Import them with graph.importGPUVector. */
  columns: {[Name in keyof Columns]: GPUVector<Columns[Name]>};
  /** Always present for each selected column. Nonzero marks a valid Arrow row. */
  validity: {[Name in keyof Columns]: GPUVector<'uint32'>};
  /** Absolute file row per row as little-endian (low, high) uint32 words. */
  sourceRows: GPUVector<'uint32x2'>;
  /** The scan does not distinguish descriptor IDs from provider-position fallback IDs. */
  sourceIdentityScope: 'scan-local';
  /** Pair each sourceRows chunk with its datasetFileId to identify a row within this scan. */
  chunks: readonly GPUParquetDatasetChunk[];
  rowCount: number;
  /** Releases the upload's storage after all dependent submissions finish. Idempotent. */
  destroy(): void;
}>;

function isSupportedFormat(format: string): format is PartitionedTableScanFormat {
  return /^(float32|sint32|uint32)(x[234])?$/.test(format);
}

function isSupportedArrowType(type: DataType): boolean {
  if (DataType.isFixedSizeList(type)) {
    return type.listSize >= 2 && type.listSize <= 4 && isSupportedArrowScalar(type.valueType);
  }
  return isSupportedArrowScalar(type);
}

function isSupportedArrowScalar(type: DataType): boolean {
  return (
    (DataType.isInt(type) && type.bitWidth === 32) ||
    (DataType.isFloat(type) && type.precision === Precision.SINGLE)
  );
}

function snapshotQuery(query: ScanOptions, columns: readonly string[]): ParquetDatasetReadOptions {
  // Normalize the intersected scan bounds types before spreading the tuple.
  const bbox: ParquetDatasetBoundingBox | undefined = query.bbox;
  const {partitions, geometryColumn, predicate, fileConcurrency, signal} = query;
  const batchSize = query.batchSize ?? DEFAULT_BATCH_SIZE;
  validateCapacity(CONTRIBUTOR_ID, 'query.batchSize', batchSize, 1, MAXIMUM_ROW_COUNT);
  if (fileConcurrency !== undefined) {
    validateCapacity(
      CONTRIBUTOR_ID,
      'query.fileConcurrency',
      fileConcurrency,
      1,
      MAXIMUM_ROW_COUNT
    );
  }
  if (bbox !== undefined) {
    validateRequirement(
      CONTRIBUTOR_ID,
      [4, 6, 8].includes(bbox.length) &&
        Array.from(bbox).every(Number.isFinite) &&
        bbox[1] <= bbox[bbox.length / 2 + 1],
      'query.bbox must contain 4, 6 or 8 finite coordinates with south <= north'
    );
  }
  return {
    columns,
    batchSize,
    fileConcurrency,
    geometryColumn,
    signal,
    bbox: bbox && [...bbox],
    partitions:
      partitions &&
      Object.fromEntries(
        Object.entries(partitions).map(([name, value]) => [
          name,
          Array.isArray(value) ? [...value] : value
        ])
      ),
    predicate: predicate && structuredClone(predicate)
  };
}

function uploadUint32Rows<Format extends 'uint32' | 'uint32x2'>(
  device: Device,
  format: Format,
  data: Uint32Array<ArrayBuffer>,
  length: number
): GPUData<Format> {
  const buffer = device.createBuffer({data, usage: STORAGE_USAGE});
  try {
    return new GPUData({buffer, format, length, ownsBuffer: true}) as GPUData<Format>;
  } catch (error) {
    buffer.destroy();
    throw error;
  }
}

/**
 * Host-side Parquet dataset ingress. Compile-time settings are the projection, scan options
 * and residency budgets. Each upload materializes a new snapshot with no graph commands.
 */
export class PartitionedTableScan<const Columns extends ColumnFormats = ColumnFormats> {
  private readonly scan: ParquetDatasetSource['scan'];
  private readonly columns: readonly [string, PartitionedTableScanFormat][];
  private readonly query: ParquetDatasetReadOptions;
  private readonly maximumResidentBytes: number;
  private readonly maximumChunks: number;

  constructor(props: PartitionedTableScanProps<Columns>) {
    const {source, query, maximumResidentBytes, maximumChunks} = props;
    validateRequirement(
      CONTRIBUTOR_ID,
      typeof source?.scan === 'function',
      'source.scan must be a Parquet dataset scan function'
    );
    this.scan = source.scan.bind(source);
    this.columns = Object.entries(props.columns);
    validateCapacity(CONTRIBUTOR_ID, 'columns count', this.columns.length, 1, MAXIMUM_COLUMNS);
    for (const [name, format] of this.columns) {
      validateRequirement(
        CONTRIBUTOR_ID,
        Boolean(name) && !(name in Object.prototype) && !isGPUTableIndexColumnName(name),
        'columns names must be nonempty and available to the GPU table adapter'
      );
      validateRequirement(
        CONTRIBUTOR_ID,
        isSupportedFormat(format),
        `columns.${name} must be float32, sint32 or uint32 with one to four components`
      );
    }
    this.query = snapshotQuery(
      query ?? {},
      this.columns.map(([name]) => name)
    );
    this.maximumResidentBytes = maximumResidentBytes ?? DEFAULT_MAXIMUM_RESIDENT_BYTES;
    this.maximumChunks = maximumChunks ?? MAXIMUM_CHUNKS;
    validateCapacity(
      CONTRIBUTOR_ID,
      'maximumResidentBytes',
      this.maximumResidentBytes,
      1,
      Number.MAX_SAFE_INTEGER
    );
    validateCapacity(CONTRIBUTOR_ID, 'maximumChunks', this.maximumChunks, 1, MAXIMUM_CHUNKS);
  }

  /** Consumes one ordered scan. A failed or cancelled scan releases all unpublished storage. */
  async upload(device: Device): Promise<PartitionedTableScanOutput<Columns>> {
    const columns = this.columns.map(([name, format]) => ({
      name,
      format,
      rowBytes: getGPUVectorFormatInfo(format).byteLength,
      data: [] as GPUData<PartitionedTableScanFormat>[],
      validity: [] as GPUData<'uint32'>[]
    }));
    const rowBytes = columns.reduce(
      (bytes, column) => bytes + column.rowBytes + UINT32_ROW_BYTES,
      SOURCE_ROW_BYTES
    );
    const largestRowBytes = Math.max(...columns.map(column => column.rowBytes), SOURCE_ROW_BYTES);
    const chunks: GPUParquetDatasetChunk[] = [];
    const sourceRows: GPUData<'uint32x2'>[] = [];
    const owners: {destroy(): void}[] = [];
    const filePositions = new Map<string, {fileIndex: number; lastRow: number}>();
    let rowCount = 0;
    const destroy = () => {
      for (const owner of owners) owner.destroy();
      owners.length = 0;
    };
    try {
      this.query.signal?.throwIfAborted();
      for await (const batch of this.scan(this.query)) {
        this.query.signal?.throwIfAborted();
        if (batch.numRows === 0) continue;
        const nextRowCount = rowCount + batch.numRows;
        validateMaximumCount(
          CONTRIBUTOR_ID,
          'source.scan rowCount',
          nextRowCount,
          MAXIMUM_ROW_COUNT
        );
        validateMaximumCount(
          CONTRIBUTOR_ID,
          'maximumChunks',
          chunks.length + 1,
          this.maximumChunks
        );
        validateMaximumCount(
          CONTRIBUTOR_ID,
          'maximumResidentBytes',
          nextRowCount * rowBytes,
          this.maximumResidentBytes
        );
        const bindingBytes = batch.numRows * largestRowBytes;
        validateGPUStorageBindingByteLength(
          device,
          CONTRIBUTOR_ID,
          'source.scan chunk',
          bindingBytes,
          'reduce query.batchSize'
        );
        validateMaximumCount(
          CONTRIBUTOR_ID,
          'source.scan chunk bytes',
          bindingBytes,
          device.limits.maxBufferSize
        );
        for (const {name, format} of columns) {
          const type = batch.getChild(name)?.type;
          validateRequirement(
            CONTRIBUTOR_ID,
            type !== undefined &&
              isSupportedArrowType(type) &&
              getGPUVectorFormatFromArrowDataType(type) === format,
            `source.scan column "${name}" must be an Arrow numeric column matching ${format}`
          );
        }
        const lineage = readPartitionedTableChunk(CONTRIBUTOR_ID, batch, rowCount);
        const {datasetFileId, datasetFileIndex} = lineage.chunk;
        const previousFilePosition = filePositions.get(datasetFileId);
        validateRequirement(
          CONTRIBUTOR_ID,
          previousFilePosition === undefined || previousFilePosition.fileIndex === datasetFileIndex,
          'source.scan datasetFileId must identify a unique source file; supply distinct descriptor IDs'
        );
        validateRequirement(
          CONTRIBUTOR_ID,
          previousFilePosition === undefined ||
            lineage.firstSourceRow > previousFilePosition.lastRow,
          'source.scan source rows must increase across successive batches of a file'
        );
        filePositions.set(datasetFileId, {
          fileIndex: datasetFileIndex,
          lastRow: lineage.lastSourceRow
        });

        const uploaded = makeGPUAnalyticsTableFromArrowTable(
          device,
          new Table(batch.schema, [batch]),
          {
            columns: this.query.columns,
            packBatches: false
          }
        );
        owners.push(uploaded.table);
        for (const validity of Object.values(uploaded.validity)) {
          if (validity) owners.push(validity);
        }
        for (const column of columns) {
          const columnData = uploaded.table.gpuVectors[column.name].data[0];
          column.data.push(columnData as GPUData<PartitionedTableScanFormat>);
          const uploadedValidity = uploaded.validity[column.name]?.data[0];
          const validity =
            uploadedValidity ??
            uploadUint32Rows(
              device,
              'uint32',
              new Uint32Array(batch.numRows).fill(1),
              batch.numRows
            );
          if (!uploadedValidity) owners.push(validity);
          column.validity.push(validity);
        }
        const sourceRowData = uploadUint32Rows(
          device,
          'uint32x2',
          lineage.sourceRows,
          batch.numRows
        );
        owners.push(sourceRowData);
        sourceRows.push(sourceRowData);
        chunks.push(lineage.chunk);
        rowCount = nextRowCount;
      }
      this.query.signal?.throwIfAborted();
      return {
        columns: Object.fromEntries(
          columns.map(({name, format, data}) => [
            name,
            new GPUVector({type: 'data', name, format, data})
          ])
        ) as PartitionedTableScanOutput<Columns>['columns'],
        validity: Object.fromEntries(
          columns.map(({name, validity}) => [
            name,
            new GPUVector({
              type: 'data',
              name: `${name}-validity`,
              format: 'uint32',
              data: validity
            })
          ])
        ) as PartitionedTableScanOutput<Columns>['validity'],
        sourceRows: new GPUVector({
          type: 'data',
          name: 'source-rows',
          format: 'uint32x2',
          data: sourceRows
        }),
        sourceIdentityScope: 'scan-local',
        chunks: Object.freeze(chunks),
        rowCount,
        destroy
      };
    } catch (error) {
      destroy();
      throw error;
    }
  }
}
