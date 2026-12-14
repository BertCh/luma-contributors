// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  readGeoParquetGeometryMetadata,
  resolveGeoParquetGeometryKind,
  type GeoParquetGeometryMetadata
} from './geoparquet-metadata';
import type {GPUGeoParquetTableOutput, GPUGeoParquetTableProps} from './geoparquet-table-types';
import {prepareGeoParquetTableInput} from './gpu-geoparquet-table';
import {validateGeoParquetFileSchema, type GeoParquetFooterElement} from './geoparquet-file-schema';
import {countGeoParquetBackingBytes} from './geoparquet-file-budget';

const CONTRIBUTOR_ID = 'GPUGeoParquetTable';
// Preflight the complete file before starting a resident upload. Bound both the
// encoded file and the page storage retained by the host across all row groups.
const MAXIMUM_FILE_BYTES = 256 * 1024 * 1024;
const MAXIMUM_RETAINED_FRAME_BYTES = 256 * 1024 * 1024;
const MAXIMUM_FILE_ROW_GROUPS = 1024;
// Opening magic, footer length and closing magic.
const MINIMUM_PARQUET_FILE_BYTES = 12;

type RowGroupMetadata = Readonly<{index: number; rowOffset: number; rowCount: number}>;
type FooterRowGroupMetadata = RowGroupMetadata &
  Readonly<{
    /** Sources report normalized offset-index metadata for indexed native leaves. */
    columns?: readonly Readonly<{
      path: readonly string[];
      offsetIndexOffset?: number;
      offsetIndexByteLength?: number;
    }>[];
  }>;
type PageBatch = GPUGeoParquetTableProps['pageBatch']['source'] & {
  readonly rowGroup: RowGroupMetadata;
};
type GeometryKind = GPUGeoParquetTableOutput['geometry']['kind'];

/** Structural subset of the public loaders.gl ParquetSource API. */
export type GeoParquetPageSource = {
  getMetadata(options: {signal?: AbortSignal; formatSpecificMetadata: true}): Promise<{
    readonly keyValueMetadata: Readonly<Record<string, string>>;
    readonly rowCount: number;
    readonly rowGroups: readonly FooterRowGroupMetadata[];
    readonly formatSpecificMetadata?: {readonly schema: readonly GeoParquetFooterElement[]};
  }>;
  readPages(options: {
    rowGroups?: readonly number[];
    columns: readonly string[];
    signal?: AbortSignal;
  }): AsyncIterable<PageBatch>;
  close(): Promise<void>;
};

export type GeoParquetFileOptions = Readonly<{
  /** Returns a fresh, unfiltered source over the supplied Blob. Framing closes it. */
  openSource: (file: Blob) => GeoParquetPageSource | Promise<GeoParquetPageSource>;
  /** Defaults to the footer's primary geometry column. */
  geometryColumn?: string;
  /** Inferred from geometry metadata unless supplied. Required for untyped WKB. */
  geometryKind?: GeometryKind;
  /** Top-level INT32 or FLOAT attributes to project alongside the geometry. Defaults to none. */
  scalarColumns?: readonly string[];
  signal?: AbortSignal;
}>;

export type GeoParquetScanOptions = Omit<GeoParquetFileOptions, 'openSource'> & {
  /** Strictly increasing physical group indices. Omit for all groups. */
  rowGroups?: readonly number[];
  /** Host backing bytes retained for a single batch and its decode plan. */
  maximumGroupBytes?: number;
};

export type GeoParquetFileRowGroup = Readonly<
  Pick<GPUGeoParquetTableProps, 'pageBatch' | 'geo' | 'rowCount' | 'nativeOffsetIndex'> & {
    /** Absolute file row offset. The contributor's output source rows remain group-local. */
    rowOffset: number;
    rowGroupIndex: number;
    geometryColumn: string;
    attributes: Readonly<Record<string, 'sint32' | 'float32'>>;
    /** Minimum capacities in elements. Offset lengths include their terminal element. */
    outputLengths: Readonly<{
      positions: number;
      featureOffsets: number;
      lineOffsets: number;
      polygonOffsets: number;
      ringOffsets: number;
    }>;
  }
>;

export type GeoParquetFileFrame = Readonly<{
  geometryKind: GeometryKind;
  metadata: GeoParquetGeometryMetadata;
  rowCount: number;
  rowGroups: readonly GeoParquetFileRowGroup[];
}>;

/** Reads a complete file and checks each projected row group for the existing GPU table route. */
export async function frameGeoParquetFile(
  file: Blob | Uint8Array,
  options: GeoParquetFileOptions
): Promise<GeoParquetFileFrame> {
  const {openSource, signal, geometryColumn, geometryKind} = options;
  const scalarColumns = [...(options.scalarColumns ?? [])];
  const id = CONTRIBUTOR_ID;
  signal?.throwIfAborted();
  validateRequirement(
    id,
    typeof openSource === 'function',
    'openSource must create a Parquet page source'
  );
  validateRequirement(
    id,
    file instanceof Blob || file instanceof Uint8Array,
    'file must be a Blob or Uint8Array'
  );
  validateCapacity(
    id,
    'file.byteLength',
    file instanceof Blob ? file.size : file.byteLength,
    MINIMUM_PARQUET_FILE_BYTES,
    MAXIMUM_FILE_BYTES
  );
  validateScalarColumns(scalarColumns);
  // Blob takes a snapshot of exactly this view, including for a sliced or pooled byte array.
  const source = await openSource(file instanceof Blob ? file : createFileBlob(file));
  let frame: GeoParquetFileFrame;
  try {
    const {metadata, kind, footer, groups} = await prepareGeoParquetScan(
      source,
      {signal, geometryColumn, geometryKind, scalarColumns},
      true
    );
    const rowGroups: GeoParquetFileRowGroup[] = [];
    for await (const group of groups) rowGroups.push(group);
    frame = Object.freeze({
      geometryKind: kind,
      metadata,
      rowCount: footer.rowCount,
      rowGroups: Object.freeze(rowGroups)
    });
  } finally {
    await source.close();
  }
  signal?.throwIfAborted();
  return frame;
}

function validateScalarColumns(scalarColumns: readonly string[]) {
  const id = CONTRIBUTOR_ID;
  validateRequirement(
    id,
    scalarColumns.every(name => typeof name === 'string' && name.length > 0) &&
      new Set(scalarColumns).size === scalarColumns.length,
    'scalarColumns must contain distinct nonempty top-level column names'
  );
}

/**
 * Stream complete projected groups from a caller-owned source, including remote sources.
 * No exact predicate is implied by a group selection. Apply it to decoded rows downstream.
 * Advancing releases the scanner's previous group. Consumers own any groups they retain.
 */
export async function* scanGeoParquetRowGroups(
  source: GeoParquetPageSource,
  options: GeoParquetScanOptions = {}
): AsyncGenerator<GeoParquetFileRowGroup> {
  const {groups} = await prepareGeoParquetScan(source, options, false);
  yield* groups;
}

async function prepareGeoParquetScan(
  source: GeoParquetPageSource,
  options: GeoParquetScanOptions,
  wholeFile: boolean
) {
  const id = CONTRIBUTOR_ID;
  const {signal, geometryColumn, geometryKind} = options;
  const scalarColumns = [...(options.scalarColumns ?? [])];
  const rowGroups = wholeFile ? undefined : options.rowGroups?.slice();
  const maximumGroupBytes = wholeFile
    ? MAXIMUM_RETAINED_FRAME_BYTES
    : (options.maximumGroupBytes ?? MAXIMUM_RETAINED_FRAME_BYTES);
  validateCapacity(id, 'maximumGroupBytes', maximumGroupBytes, 1, MAXIMUM_RETAINED_FRAME_BYTES);
  if (!wholeFile) validateScalarColumns(scalarColumns);
  signal?.throwIfAborted();
  const footer = await source.getMetadata({signal, formatSpecificMetadata: true});
  signal?.throwIfAborted();
  const geo = footer.keyValueMetadata['geo'];
  const metadata = readGeoParquetGeometryMetadata(geo, geometryColumn, id);
  const kind = resolveGeoParquetGeometryKind(id, metadata, geometryKind);
  validateRequirement(
    id,
    !scalarColumns.includes(metadata.columnName),
    'scalarColumns must exclude the selected geometryColumn'
  );
  validateGeoParquetFileSchema(id, footer.formatSpecificMetadata?.schema, metadata, scalarColumns);
  if (wholeFile) {
    validateCapacity(
      id,
      'file.rowGroups.length',
      footer.rowGroups.length,
      0,
      MAXIMUM_FILE_ROW_GROUPS
    );
  }
  let nextOffset = 0;
  for (const [index, group] of footer.rowGroups.entries()) {
    validateRequirement(
      id,
      group.index === index &&
        group.rowOffset === nextOffset &&
        Number.isSafeInteger(group.rowCount) &&
        group.rowCount >= 0,
      'file.rowGroups must match the footer in contiguous file order'
    );
    nextOffset += group.rowCount;
  }
  validateRequirement(
    id,
    Number.isSafeInteger(nextOffset) && nextOffset === footer.rowCount,
    'file.rowGroups must cover the complete footer row count'
  );
  if (rowGroups) {
    for (const [position, index] of rowGroups.entries()) {
      validateCapacity(id, 'rowGroups index', index, 0, footer.rowGroups.length - 1);
      validateRequirement(
        id,
        position === 0 || index > rowGroups[position - 1],
        'rowGroups must be strictly increasing'
      );
    }
  }
  const columns = [metadata.columnName, ...scalarColumns];
  async function* readGroups(): AsyncGenerator<GeoParquetFileRowGroup> {
    const retainedPageBuffers = new Set<ArrayBufferLike>();
    let retainedBytes = 0;
    let received = 0;
    signal?.throwIfAborted();
    if (rowGroups?.length === 0) return;
    for await (const batch of source.readPages({
      columns: [...columns],
      signal,
      ...(rowGroups && {rowGroups: [...rowGroups]})
    })) {
      signal?.throwIfAborted();
      const rowGroupIndex = rowGroups ? rowGroups[received] : received;
      const expected = footer.rowGroups[rowGroupIndex];
      validateRequirement(
        id,
        expected !== undefined &&
          batch.rowGroup.index === rowGroupIndex &&
          batch.rowGroup.rowOffset === expected.rowOffset &&
          batch.rowGroup.rowCount === expected.rowCount,
        'file.rowGroups must match the requested footer groups in file order'
      );
      const {rowCount, rowOffset} = expected;
      validateRequirement(
        id,
        batch.residualFilter === undefined &&
          batch.filterColumns.length === 0 &&
          batch.columns.every(column => columns.includes(column.path[0])),
        'file.rowGroups must contain only the unfiltered projected columns'
      );
      retainedBytes += countGeoParquetBackingBytes(batch, retainedPageBuffers);
      validateCapacity(id, 'file retained frame byteLength', retainedBytes, 0, maximumGroupBytes);
      const {pageBatch, attributes, outputLengths} = prepareGeoParquetTableInput(
        id,
        batch,
        metadata,
        rowCount,
        scalarColumns,
        maximumGroupBytes - retainedBytes
      );
      retainedBytes += countGeoParquetBackingBytes(pageBatch, retainedPageBuffers);
      validateCapacity(id, 'file retained frame byteLength', retainedBytes, 0, maximumGroupBytes);
      const nativeOffsetIndex =
        metadata.encoding === 'WKB'
          ? undefined
          : getNativeOffsetIndex(expected, metadata.columnName);
      yield Object.freeze({
        geo,
        geometryColumn: metadata.columnName,
        rowCount,
        rowOffset,
        rowGroupIndex,
        pageBatch,
        ...(nativeOffsetIndex && {nativeOffsetIndex}),
        attributes: Object.freeze(attributes),
        outputLengths: Object.freeze({...outputLengths, featureOffsets: rowCount + 1})
      });
      signal?.throwIfAborted();
      if (!wholeFile) {
        retainedPageBuffers.clear();
        retainedBytes = 0;
      }
      received++;
    }
    signal?.throwIfAborted();
    validateRequirement(
      id,
      received === (rowGroups?.length ?? footer.rowGroups.length),
      wholeFile
        ? 'file.rowGroups must cover the complete footer row count'
        : 'source.readPages must return every requested row group'
    );
  }
  return {metadata, kind, footer, groups: readGroups()};
}

function getNativeOffsetIndex(rowGroup: FooterRowGroupMetadata, geometryColumn: string) {
  const hasIndex = (axis: 'x' | 'y') =>
    rowGroup.columns?.some(
      column =>
        column.path[0] === geometryColumn &&
        column.path.at(-1) === axis &&
        (column.offsetIndexOffset !== undefined || column.offsetIndexByteLength !== undefined)
    ) ?? false;
  return Object.freeze({x: hasIndex('x'), y: hasIndex('y')});
}

function createFileBlob(bytes: Uint8Array): Blob {
  const fileBytes =
    bytes.buffer instanceof ArrayBuffer
      ? new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength)
      : new Uint8Array(bytes);
  return new Blob([fileBytes]);
}

/**
 * Upload boundary for callers with an existing whole-file decoder.
 * Any framing refusal uses the original file. Cancellation and GPU upload errors propagate.
 */
export async function routeGeoParquetFileUpload<FramedResult, FallbackResult>(
  file: Blob | Uint8Array,
  options: GeoParquetFileOptions & {
    uploadFramed: (frame: GeoParquetFileFrame) => Promise<FramedResult>;
    uploadFallback: (file: Blob | Uint8Array, reason: unknown) => Promise<FallbackResult>;
  }
): Promise<FramedResult | FallbackResult> {
  const {signal, uploadFramed, uploadFallback} = options;
  let frame: GeoParquetFileFrame;
  try {
    frame = await frameGeoParquetFile(file, options);
  } catch (error) {
    signal?.throwIfAborted();
    if (error instanceof Error && error.name === 'AbortError') throw error;
    return uploadFallback(file, error);
  }
  signal?.throwIfAborted();
  return uploadFramed(frame);
}
