// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as arrow from 'apache-arrow';
import {parseCsvRows} from './csv-rows.mjs';
import {
  ENCODING_LAYOUTS,
  isNativeGeoArrowEncoding
} from './geometry-preparation/geometry-native-geoarrow';
import {
  prepareKeplerGeoParquetMapRoles,
  readKeplerGeoParquetColumns
} from './geoparquet-map-geometry';
import type {CoordinateRoles} from './point-position-source';
import type {SourceCandidate} from './source-workspace-panel';
import {routeArrowTable} from './source-type-routes';

export {detectDelimiter} from './csv-rows.mjs';

/**
 * Remote and local previews into an Arrow table before explicit GPU upload.
 * loaders.gl decodes CSV and Parquet, and Apache Arrow decodes IPC files and streams.
 * GeoJSON is parsed with `JSON.parse` and flattened here.
 */
export type RemoteSourceFormat = 'csv' | 'geojson' | 'parquet' | 'arrow';

export type RemoteLoadProgress = {loadedBytes: number; totalBytes: number | null};

export type RemoteLoadOptions = {
  signal?: AbortSignal;
  maximumBytes?: number;
  onProgress?: (progress: RemoteLoadProgress) => void;
  fetchFunction?: typeof fetch;
};

export type SourceTypeRoutingOptions = {
  /** Retain IPC source types for explicit preparation instead of converting wide integers to labels. */
  preserveArrowTypes?: boolean;
  signal?: AbortSignal;
};

export const REMOTE_SOURCE_MAXIMUM_BYTES = 128 * 1024 * 1024;
export const REMOTE_SOURCE_FILE_ACCEPT =
  '.arrow,.feather,.ipc,.csv,.tsv,.geojson,.json,.parquet,.geoparquet';

export type KeplerParquetSource = Readonly<{
  bytes?: Uint8Array;
  pointGeometryColumns: ReadonlyMap<string, string>;
  blockedGeometryColumns: ReadonlySet<string>;
}>;

const EXTENSION_FORMATS: Readonly<Record<string, RemoteSourceFormat>> = {
  csv: 'csv',
  tsv: 'csv',
  txt: 'csv',
  geojson: 'geojson',
  json: 'geojson',
  parquet: 'parquet',
  geoparquet: 'parquet',
  arrow: 'arrow',
  feather: 'arrow',
  ipc: 'arrow'
};
const CONTENT_TYPE_FORMATS: readonly [RegExp, RemoteSourceFormat][] = [
  [/geo\+json|json/i, 'geojson'],
  [/csv|tab-separated/i, 'csv'],
  [/parquet/i, 'parquet'],
  [/arrow|feather/i, 'arrow']
];

function startsWith(bytes: Uint8Array, text: string): boolean {
  for (let index = 0; index < text.length; index++)
    if (bytes[index] !== text.charCodeAt(index)) return false;
  return true;
}

/** Magic bytes first, then file extension, then content type, then the first text character. */
export function sniffRemoteSourceFormat(
  name: string,
  contentType: string | null,
  head: Uint8Array
): RemoteSourceFormat {
  if (startsWith(head, 'PAR1')) return 'parquet';
  if (startsWith(head, 'ARROW1') || (head[0] === 0xff && head[1] === 0xff && head[2] === 0xff))
    return 'arrow';
  const extension = name.split(/[?#]/)[0].split('.').pop()?.toLowerCase() ?? '';
  const byExtension = EXTENSION_FORMATS[extension];
  if (byExtension && extension !== 'txt') return byExtension;
  const byContentType = CONTENT_TYPE_FORMATS.find(([pattern]) => pattern.test(contentType ?? ''));
  if (byContentType) return byContentType[1];
  const text = new TextDecoder().decode(head.subarray(0, 256)).trimStart();
  return text.startsWith('{') || text.startsWith('[') ? 'geojson' : 'csv';
}

/** Streams a response into one buffer, enforcing the size cap and reporting progress. */
export async function fetchRemoteBytes(
  url: string,
  options: RemoteLoadOptions = {}
): Promise<{bytes: Uint8Array; contentType: string | null}> {
  const maximumBytes = options.maximumBytes ?? REMOTE_SOURCE_MAXIMUM_BYTES;
  const response = await (options.fetchFunction ?? fetch)(url, {signal: options.signal});
  if (!response.ok) throw new Error(`Download failed: HTTP ${response.status} for ${url}`);
  const declared = Number(response.headers.get('content-length'));
  const totalBytes = Number.isFinite(declared) && declared > 0 ? declared : null;
  if (totalBytes !== null && totalBytes > maximumBytes)
    throw new Error(`Remote file is ${totalBytes} bytes, above the ${maximumBytes} byte limit.`);
  const contentType = response.headers.get('content-type');
  if (!response.body) {
    const bytes = new Uint8Array(await response.arrayBuffer());
    if (bytes.byteLength > maximumBytes) throw new Error('Remote file exceeds the size limit.');
    options.onProgress?.({loadedBytes: bytes.byteLength, totalBytes: bytes.byteLength});
    return {bytes, contentType};
  }
  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  let loadedBytes = 0;
  try {
    for (;;) {
      const {done, value} = await reader.read();
      if (done) break;
      loadedBytes += value.byteLength;
      if (loadedBytes > maximumBytes) throw new Error('Remote file exceeds the size limit.');
      chunks.push(value);
      options.onProgress?.({loadedBytes, totalBytes});
    }
  } catch (failure) {
    await reader.cancel().catch(() => undefined);
    throw failure;
  }
  const bytes = new Uint8Array(loadedBytes);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return {bytes, contentType};
}

function isMissingText(value: string | undefined): boolean {
  return value === undefined || value === '';
}

/** Column type inference from text: Bool, Int32, Float64, otherwise Utf8; empty cells are null. */
function makeColumnFromText(values: readonly (string | undefined)[]): arrow.Vector {
  let isBoolean = true;
  let isInteger = true;
  let isNumber = true;
  let nonMissing = 0;
  for (const value of values) {
    if (isMissingText(value)) continue;
    nonMissing++;
    const text = value!.trim();
    if (isBoolean && text !== 'true' && text !== 'false') isBoolean = false;
    if (isNumber) {
      const number = Number(text);
      if (text === '' || !Number.isFinite(number)) isNumber = false;
      else if (
        isInteger &&
        !(/^-?\d+$/.test(text) && number >= -(2 ** 31) && number <= 2 ** 31 - 1)
      )
        isInteger = false;
    }
  }
  if (nonMissing === 0)
    return arrow.vectorFromArray(
      values.map(() => null),
      new arrow.Utf8()
    );
  if (isBoolean)
    return arrow.vectorFromArray(
      values.map(value => (isMissingText(value) ? null : value!.trim() === 'true')),
      new arrow.Bool()
    );
  if (isNumber)
    return arrow.vectorFromArray(
      values.map(value => (isMissingText(value) ? null : Number(value))),
      isInteger ? new arrow.Int32() : new arrow.Float64()
    );
  return arrow.vectorFromArray(
    values.map(value => (isMissingText(value) ? null : value!)),
    new arrow.Utf8()
  );
}

function makeUniqueName(used: Set<string>, base: string): string {
  const root = base || 'column';
  let name = root;
  for (let suffix = 2; used.has(name); suffix++) name = `${root}_${suffix}`;
  used.add(name);
  return name;
}

export async function decodeCsvToArrowTable(bytes: Uint8Array): Promise<arrow.Table> {
  return makeArrowTableFromCsvRows(decodeCsvRows(bytes));
}

function decodeCsvRows(bytes: Uint8Array): string[][] {
  return parseCsvRows(new TextDecoder().decode(bytes));
}

/** Shared by the whole-buffer and the incremental (resumable) CSV paths: header row plus data rows. */
export function makeArrowTableFromCsvRows(rows: readonly string[][]): arrow.Table {
  return makeInferredCsvTable(rows.slice(1), getCsvColumnNames(rows));
}

function getCsvColumnNames(rows: readonly string[][]): string[] {
  if (!rows.length) throw new Error('CSV has no header row');
  const used = new Set<string>();
  return rows[0].map((name, index) => makeUniqueName(used, name.trim() || `column_${index}`));
}

function makeInferredCsvTable(rows: readonly string[][], names: readonly string[]): arrow.Table {
  const columns: Record<string, arrow.Vector> = {};
  names.forEach((name, columnIndex) => {
    columns[name] = makeColumnFromText(rows.map(row => row[columnIndex]));
  });
  return new arrow.Table(columns);
}

/** Keep field lexemes available until the user chooses which column supplies polygon identity. */
export function makeCsvSourceCandidate(rows: readonly string[][], label: string): SourceCandidate {
  const names = getCsvColumnNames(rows);
  const dataRows = rows.slice(1);
  return {
    ...makeSourceCandidateFromTable(makeInferredCsvTable(dataRows, names), label, 'csv'),
    readCsvTextColumn(name) {
      const columnIndex = names.indexOf(name);
      if (columnIndex < 0) return null;
      return arrow.vectorFromArray(
        dataRows.map(row => (isMissingText(row[columnIndex]) ? null : row[columnIndex])),
        new arrow.Utf8()
      );
    }
  };
}

type JsonRecord = Record<string, unknown>;

function isJsonRecord(value: unknown): value is JsonRecord {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function makeColumnFromJsonValues(values: readonly unknown[]): arrow.Vector {
  let isBoolean = true;
  let isNumber = true;
  let nonMissing = 0;
  for (const value of values) {
    if (value === null || value === undefined) continue;
    nonMissing++;
    if (typeof value !== 'boolean') isBoolean = false;
    if (typeof value !== 'number' || !Number.isFinite(value)) isNumber = false;
  }
  const missing = (value: unknown) => value === null || value === undefined;
  if (nonMissing && isBoolean)
    return arrow.vectorFromArray(
      values.map(value => (missing(value) ? null : (value as boolean))),
      new arrow.Bool()
    );
  if (nonMissing && isNumber)
    return arrow.vectorFromArray(
      values.map(value => (missing(value) ? null : (value as number))),
      new arrow.Float64()
    );
  return arrow.vectorFromArray(
    values.map(value =>
      missing(value) ? null : typeof value === 'object' ? JSON.stringify(value) : String(value)
    ),
    new arrow.Utf8()
  );
}

/**
 * FeatureCollection, Feature, bare geometry or an array of plain records. Features produce a
 * `geometry` GeoJSON text column plus one column per property key (nested values become JSON).
 */
export function decodeGeoJsonToArrowTable(bytes: Uint8Array): arrow.Table {
  const parsed: unknown = JSON.parse(new TextDecoder().decode(bytes));
  let features: JsonRecord[];
  let hasGeometry = true;
  if (Array.isArray(parsed)) {
    hasGeometry = false;
    features = parsed.filter(isJsonRecord).map(record => ({properties: record}));
  } else if (isJsonRecord(parsed) && parsed['type'] === 'FeatureCollection')
    features = (parsed['features'] as unknown[]).filter(isJsonRecord);
  else if (isJsonRecord(parsed) && parsed['type'] === 'Feature') features = [parsed];
  else if (isJsonRecord(parsed) && typeof parsed['type'] === 'string')
    features = [{type: 'Feature', geometry: parsed, properties: {}}];
  else throw new Error('JSON is not GeoJSON or an array of records');
  const used = new Set<string>();
  const geometryName = hasGeometry ? makeUniqueName(used, 'geometry') : '';
  const propertyKeys: string[] = [];
  const keyNames = new Map<string, string>();
  for (const feature of features) {
    const properties = isJsonRecord(feature['properties']) ? feature['properties'] : {};
    for (const key of Object.keys(properties))
      if (!keyNames.has(key)) {
        keyNames.set(key, makeUniqueName(used, key));
        propertyKeys.push(key);
      }
  }
  const columns: Record<string, arrow.Vector> = {};
  if (hasGeometry)
    columns[geometryName] = arrow.vectorFromArray(
      features.map(feature => (feature['geometry'] ? JSON.stringify(feature['geometry']) : null)),
      new arrow.Utf8()
    );
  for (const key of propertyKeys)
    columns[keyNames.get(key)!] = makeColumnFromJsonValues(
      features.map(feature =>
        isJsonRecord(feature['properties']) ? feature['properties'][key] : undefined
      )
    );
  return new arrow.Table(columns);
}

export async function decodeParquetToArrowTable(
  bytes: Uint8Array,
  footerGeo?: string,
  signal?: AbortSignal
): Promise<arrow.Table> {
  signal?.throwIfAborted();
  const {ParquetLoader} = await import('@loaders.gl/tables/parquet/bundled');
  const buffer =
    bytes.buffer instanceof ArrayBuffer && bytes.byteLength === bytes.buffer.byteLength
      ? bytes.buffer
      : new Uint8Array(bytes).buffer;
  const table: arrow.Table | {shape: 'object-row-table'} = await ParquetLoader.parse(buffer, {
    signal,
    parquet: {shape: 'arrow', preserveBinary: true}
  }).catch((error: unknown) => {
    signal?.throwIfAborted();
    throw error;
  });
  signal?.throwIfAborted();
  if ('shape' in table) throw new Error('ParquetLoader did not return an Arrow table');
  const restored = restoreParquetArrowTypes(table);
  return footerGeo === undefined ? restored : withGeoParquetFooter(restored, footerGeo);
}

/** Restores compatible temporal hints and validated interleaved GeoArrow coordinates. */
function restoreParquetArrowTypes(table: arrow.Table): arrow.Table {
  const encodedSchema = table.schema.metadata.get('ARROW:schema');
  if (!encodedSchema) return table;
  let embeddedSchema: arrow.Schema;
  try {
    const bytes = Uint8Array.from(atob(encodedSchema), character => character.charCodeAt(0));
    embeddedSchema = arrow.RecordBatchReader.from(bytes).open().schema;
  } catch {
    // The embedded type hints are optional. A malformed hint leaves the decoded schema usable.
    return table;
  }
  if (!embeddedSchema) return table;

  const hints = new Map(embeddedSchema.fields.map(field => [field.name, field.type]));
  const geometryChunks = new Map<number, arrow.Data[]>();
  const fields = table.schema.fields.map((field, columnIndex) => {
    const hint = hints.get(field.name);
    if (!hint) return field;
    if (isCompatibleParquetTemporalType(field.type, hint)) return field.clone({type: hint});
    const encoding = field.metadata.get('ARROW:extension:name');
    if (!isNativeGeoArrowEncoding(encoding) || !Object.hasOwn(ENCODING_LAYOUTS, encoding)) {
      return field;
    }
    const {listDepth} = ENCODING_LAYOUTS[encoding];
    if (!isCompatibleInterleavedGeometryType(field.type, hint, listDepth)) return field;
    const chunks: arrow.Data[] = [];
    for (const batch of table.batches) {
      const chunk = restoreParquetGeometryChunk(batch.data.children[columnIndex], hint, listDepth);
      if (!chunk) return field;
      chunks.push(chunk);
    }
    geometryChunks.set(columnIndex, chunks);
    return field.clone({type: hint});
  });
  if (fields.every((field, index) => field === table.schema.fields[index])) return table;

  const schema = new arrow.Schema(
    fields,
    table.schema.metadata,
    table.schema.dictionaries,
    table.schema.metadataVersion
  );
  const struct = new arrow.Struct(fields);
  const batches = table.batches.map((batch, batchIndex) => {
    const children = batch.data.children.map(
      (child, index) =>
        geometryChunks.get(index)?.[batchIndex] ??
        (child.type === fields[index].type ? child : child.clone(fields[index].type))
    );
    return new arrow.RecordBatch(
      schema,
      arrow.makeData({type: struct, length: batch.numRows, children})
    );
  });
  return new arrow.Table(schema, batches);
}

function isCompatibleInterleavedGeometryType(
  source: arrow.DataType,
  hint: arrow.DataType,
  listDepth: number
): boolean {
  if (!arrow.DataType.isList(source)) return false;
  if (listDepth > 0) {
    return (
      arrow.DataType.isList(hint) &&
      isCompatibleInterleavedGeometryType(source.valueType, hint.valueType, listDepth - 1)
    );
  }
  return (
    arrow.DataType.isFixedSizeList(hint) &&
    (hint.listSize === 2 || hint.listSize === 3) &&
    arrow.DataType.isFloat(hint.valueType) &&
    (hint.valueType.precision === arrow.Precision.SINGLE ||
      hint.valueType.precision === arrow.Precision.DOUBLE) &&
    source.valueType.ArrayType === hint.valueType.ArrayType
  );
}

function restoreParquetGeometryChunk(
  source: arrow.Data,
  hint: arrow.DataType,
  listDepth: number
): arrow.Data | undefined {
  if (source.offset !== 0 || source.valueOffsets.length < source.length + 1) return undefined;
  const sourceChild = source.children[0];
  const validity = {
    length: source.length,
    nullCount: source.nullCount,
    nullBitmap: source.nullBitmap
  };
  if (listDepth > 0 && arrow.DataType.isList(hint)) {
    const child = restoreParquetGeometryChunk(sourceChild, hint.valueType, listDepth - 1);
    return (
      child &&
      arrow.makeData({
        type: hint,
        ...validity,
        valueOffsets: source.valueOffsets,
        child
      })
    );
  }
  if (!arrow.DataType.isFixedSizeList(hint) || sourceChild.offset !== 0) return undefined;
  const {listSize, valueType} = hint;
  const values = sourceChild.values;
  if (!(values instanceof Float32Array || values instanceof Float64Array)) return undefined;
  const packed =
    values instanceof Float32Array
      ? new Float32Array(source.length * listSize)
      : new Float64Array(source.length * listSize);
  for (let row = 0; row < source.length; row++) {
    if (!source.getValid(row)) continue;
    const start = source.valueOffsets[row];
    const end = source.valueOffsets[row + 1];
    if (start < 0 || end > sourceChild.length || end - start !== listSize) return undefined;
    for (let ordinate = start; ordinate < end; ordinate++) {
      if (!sourceChild.getValid(ordinate)) return undefined;
      packed[row * listSize + ordinate - start] = values[ordinate];
    }
  }
  return arrow.makeData({
    type: hint,
    ...validity,
    child: arrow.makeData({type: valueType, data: packed})
  });
}

function isCompatibleParquetTemporalType(type: arrow.DataType, hint: arrow.DataType): boolean {
  if (arrow.DataType.isTimestamp(type) && arrow.DataType.isTimestamp(hint)) {
    return type.unit === hint.unit && Boolean(hint.timezone) && type.timezone !== hint.timezone;
  }
  return (
    arrow.DataType.isInt(type) &&
    type.isSigned &&
    type.ArrayType === hint.ArrayType &&
    (arrow.DataType.isDuration(hint) ||
      arrow.DataType.isTime(hint) ||
      arrow.DataType.isTimestamp(hint) ||
      (arrow.DataType.isDate(hint) && hint.unit === arrow.DateUnit.MILLISECOND))
  );
}

function withGeoParquetFooter(table: arrow.Table, geo: string): arrow.Table {
  if (table.schema.metadata.get('geo') === geo) return table;
  const metadata = new Map(table.schema.metadata);
  metadata.set('geo', geo);
  return new arrow.Table(new arrow.Schema(table.schema.fields, metadata), table.batches);
}

export async function openKeplerParquetSource(file: Blob) {
  const {ParquetSource} = await import('@loaders.gl/tables/parquet/bundled');
  return new ParquetSource(file, {core: {worker: false}, parquet: {preserveBinary: true}});
}

/** GeoParquet "geo" file metadata names the WKB geometry columns. */
function readGeoParquetColumns(table: arrow.Table): string[] {
  const text = table.schema.metadata.get('geo');
  if (!text) return [];
  try {
    const geo = JSON.parse(text) as {columns?: Record<string, {encoding?: string}>};
    return Object.entries(geo.columns ?? {})
      .filter(([, column]) => !column.encoding || column.encoding === 'WKB')
      .map(([name]) => name);
  } catch {
    return [];
  }
}

function useDerivedWkbRoles(
  table: arrow.Table,
  wkbColumns: ReadonlySet<string>,
  mapColumns: ReadonlySet<string>
): arrow.Table {
  let changed = false;
  const fields = table.schema.fields.map(field => {
    if (!wkbColumns.has(field.name)) return field;
    const encoding = field.metadata.get('ARROW:extension:name');
    const derive = mapColumns.has(field.name);
    if (derive ? encoding !== 'geoarrow.wkb' : encoding !== undefined) return field;
    // Both decoders expose the same roles. Keep table-only WKB as binary and derive map
    // geometry only from columns with an admitted CRS. The original table stays untouched.
    const metadata = new Map(field.metadata);
    if (derive) metadata.delete('ARROW:extension:name');
    else metadata.set('ARROW:extension:name', 'geoarrow.wkb');
    changed = true;
    return field.clone({metadata});
  });
  return changed
    ? new arrow.Table(new arrow.Schema(fields, table.schema.metadata), table.batches)
    : table;
}

export async function decodeRemoteBytesToArrowTable(
  bytes: Uint8Array,
  format: RemoteSourceFormat
): Promise<arrow.Table> {
  switch (format) {
    case 'csv':
      return decodeCsvToArrowTable(bytes);
    case 'geojson':
      return decodeGeoJsonToArrowTable(bytes);
    case 'parquet':
      return decodeParquetToArrowTable(bytes);
    case 'arrow':
      return arrow.tableFromIPC(bytes);
  }
}

const LATITUDE_NAME = /^(lat|latitude|y|lat_deg)$/i;
const LONGITUDE_NAME = /^(lon|lng|long|longitude|x|lon_deg)$/i;

function suggestCoordinates(table: arrow.Table): CoordinateRoles | undefined {
  const numeric = table.schema.fields.filter(
    field => arrow.DataType.isFloat(field.type) || arrow.DataType.isInt(field.type)
  );
  const latitude = numeric.find(field => LATITUDE_NAME.test(field.name));
  const longitude = numeric.find(field => LONGITUDE_NAME.test(field.name));
  return latitude && longitude ? {longitude: longitude.name, latitude: latitude.name} : undefined;
}

/** Decodes any supported bytes, routes unsupported Arrow types, and suggests map roles. */
export async function makeSourceCandidateFromBytes(
  bytes: Uint8Array,
  label: string,
  contentType: string | null = null,
  options: SourceTypeRoutingOptions = {}
): Promise<SourceCandidate> {
  const format = sniffRemoteSourceFormat(label, contentType, bytes);
  if (format === 'csv') return makeCsvSourceCandidate(decodeCsvRows(bytes), label);
  if (format === 'parquet') {
    const decoded = await decodeParquetToArrowTable(bytes, undefined, options.signal);
    options.signal?.throwIfAborted();
    return makeSourceCandidateFromTable(decoded, label, format, options, bytes);
  }
  return makeSourceCandidateFromTable(
    await decodeRemoteBytesToArrowTable(bytes, format),
    label,
    format,
    options
  );
}

/** Routing and role suggestions for an already decoded table (shared with the resumable CSV path). */
export function makeSourceCandidateFromTable(
  decoded: arrow.Table,
  label: string,
  format: RemoteSourceFormat,
  options: SourceTypeRoutingOptions = {},
  parquetBytes?: Uint8Array
): SourceCandidate {
  // Explicit IPC preparation can retain Int64/Uint64 and let the analytics adapter enforce the
  // chosen Float32 error budget. The default import still keeps every digit as a category label.
  const parquetColumns = readKeplerGeoParquetColumns(
    format === 'parquet' ? decoded.schema.metadata.get('geo') : undefined
  );
  const wkbColumns = new Set(readGeoParquetColumns(decoded));
  const mapColumns = new Set(
    [...wkbColumns].filter(name => format !== 'parquet' || parquetColumns.get(name)?.mapProjection)
  );
  const routingSource =
    format === 'parquet' ? useDerivedWkbRoles(decoded, wkbColumns, mapColumns) : decoded;
  const routed =
    format === 'arrow' && options.preserveArrowTypes
      ? {table: decoded, routes: []}
      : routeArrowTable(routingSource, {wkbGeometryColumns: [...mapColumns]});
  const {table, blockedGeometryColumns, pointGeometryColumns} = prepareKeplerGeoParquetMapRoles(
    routed,
    parquetColumns
  );
  const geometryName =
    format === 'geojson'
      ? table.schema.fields.find(field => field.name === 'geometry')?.name
      : routed.routes.find(
          route =>
            route.kind === 'derived-geometry' &&
            route.isDerived &&
            !blockedGeometryColumns.has(route.name)
        )?.name;
  const coordinates = geometryName || parquetColumns.size ? undefined : suggestCoordinates(table);
  return {
    table,
    originalTable: decoded,
    label,
    isCurrent: () => true,
    ...(parquetColumns.size
      ? {
          parquetSource: {
            bytes: pointGeometryColumns.size ? parquetBytes : undefined,
            pointGeometryColumns,
            blockedGeometryColumns
          }
        }
      : {}),
    ...(geometryName ? {suggestedGeometryColumn: geometryName} : {}),
    ...(coordinates ? {suggestedCoordinates: coordinates} : {})
  };
}

export function getLabelFromUrl(url: string): string {
  try {
    const path = new URL(url, 'http://localhost').pathname;
    return decodeURIComponent(path.split('/').filter(Boolean).pop() ?? url);
  } catch {
    return url;
  }
}

/** Downloads a URL and decodes it into a source candidate; nothing touches the GPU. */
export async function loadRemoteSource(
  url: string,
  options: RemoteLoadOptions = {}
): Promise<SourceCandidate> {
  const {bytes, contentType} = await fetchRemoteBytes(url, options);
  return makeSourceCandidateFromBytes(bytes, getLabelFromUrl(url), contentType, {
    signal: options.signal
  });
}

/** Local file counterpart used by the file input; same decoders and routing as URLs. */
export async function loadLocalSource(
  file: File,
  options: SourceTypeRoutingOptions = {}
): Promise<SourceCandidate> {
  return makeSourceCandidateFromBytes(
    new Uint8Array(await file.arrayBuffer()),
    file.name,
    file.type || null,
    options
  );
}
