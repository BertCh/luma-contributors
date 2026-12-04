// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {encode} from '@loaders.gl/core/api';
import {convertGeoArrowVector} from '@loaders.gl/core/geoarrow';
import {
  getGeoMetadata,
  setGeoMetadata,
  type DataType,
  type GeoColumnMetadata,
  type GeoMetadata
} from '@loaders.gl/core/schema';
import {serializeArrowType, updateArrowTableSchema} from '@loaders.gl/core/schema-utils';
import {getGeoArrowFieldInfo} from '@math.gl/core/arrow';
import {normalizeCRSIdentifier} from '@math.gl/geospatial/crs';
import {Binary, Field, RecordBatch, Schema, Struct, Table, makeData} from 'apache-arrow';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUComputationRecord} from '../../computation-record/computation-record-types';
import {isPROJJSONCRS} from './projjson-crs.js';

const ID = 'exportGeoArrowResult';
const EXTENSION_NAME = 'ARROW:extension:name';
const EXTENSION_METADATA = 'ARROW:extension:metadata';
const DEFAULT_GEOPARQUET_CRS = 'OGC:CRS84';
// loaders.gl 5.0.3 converts Arrow rows through logical JS accessors before shredding.
const LOSSY_PARQUET_TEMPORAL_ATTRIBUTES = new Set<DataType>([
  'date-day',
  'date-millisecond',
  'timestamp-second',
  'timestamp-millisecond',
  'timestamp-microsecond',
  'timestamp-nanosecond',
  'time-second'
]);
const GEOMETRY_TYPES = {
  'geoarrow.point': 'Point',
  'geoarrow.linestring': 'LineString',
  'geoarrow.polygon': 'Polygon',
  'geoarrow.multipoint': 'MultiPoint',
  'geoarrow.multilinestring': 'MultiLineString',
  'geoarrow.multipolygon': 'MultiPolygon'
} as const;

/** File-level JSON metadata shared by the Arrow schema and the Parquet footer. */
export const VECTOR_EXPORT_PROVENANCE_METADATA_KEY = 'luma-contributors:vector-provenance';

export type VectorExportProvenance = Readonly<{
  /** Identities of the inputs in caller order. Per-feature lineage stays in the input columns. */
  sourceDatasetIds: readonly string[];
  computationRecord: Readonly<Pick<GPUComputationRecord, 'id' | 'runId' | 'executionId'>>;
}>;

export type GeoArrowResultExportOptions = VectorExportProvenance & {
  format: 'arrow' | 'geoparquet';
  /** Equivalent inline PROJJSON for a string CRS. Required for GeoParquet unless it is CRS84. */
  geoParquetCRS?: Readonly<Record<string, unknown>>;
};

/**
 * Encodes one materialized GeoArrow result. Arrow IPC retains the native layout. GeoParquet 1.1
 * uses WKB for portability. The caller owns the result table and the returned file bytes.
 * Export preserves row order, lineage columns and supplied schema status. It does not reproject.
 */
export async function exportGeoArrowResult(
  table: Table,
  options: GeoArrowResultExportOptions
): Promise<ArrayBuffer> {
  const {format, sourceDatasetIds, computationRecord, geoParquetCRS} = options;
  validateRequirement(
    ID,
    format === 'arrow' || format === 'geoparquet',
    'format must be arrow or geoparquet'
  );
  const capturedSourceIds = Array.isArray(sourceDatasetIds) ? Array.from(sourceDatasetIds) : [];
  validateRequirement(
    ID,
    capturedSourceIds.length > 0 && capturedSourceIds.every(isIdentity),
    'sourceDatasetIds must contain one or more nonempty string identities'
  );
  const {id, runId, executionId} = computationRecord ?? {};
  validateRequirement(ID, isIdentity(id), 'computationRecord.id must be a nonempty string');
  validateRequirement(ID, isIdentity(runId), 'computationRecord.runId must be a nonempty string');
  validateRequirement(
    ID,
    executionId === undefined || isIdentity(executionId),
    'computationRecord.executionId must be omitted or a nonempty string'
  );

  const {fields} = table.schema;
  const fieldNames = fields.map(field => field.name);
  validateRequirement(
    ID,
    fieldNames.every(name => name.length > 0) && new Set(fieldNames).size === fieldNames.length,
    'table fields must have unique nonempty names'
  );
  const geometryFields = fields.filter(field =>
    field.metadata.get(EXTENSION_NAME)?.startsWith('geoarrow.')
  );
  validateRequirement(
    ID,
    geometryFields.length === 1,
    'table must have exactly one GeoArrow geometry field'
  );
  const [geometryField] = geometryFields;
  const encoding = geometryField.metadata.get(EXTENSION_NAME) as keyof typeof GEOMETRY_TYPES;
  validateRequirement(
    ID,
    Object.hasOwn(GEOMETRY_TYPES, encoding),
    'table geometry field must use a native GeoArrow point, line or polygon encoding'
  );
  const name = geometryField.name;
  const geometryIndex = fields.indexOf(geometryField);
  const geometryMetadata = {...readGeometryField(geometryField)};
  const footer = readFooter(table.schema, name);
  const previousColumn = footer?.columns[name];
  const crs = resolveExportCRS(geometryMetadata['crs'], previousColumn, geoParquetCRS, format);
  const edges = 'edges' in geometryMetadata ? geometryMetadata['edges'] : previousColumn?.edges;
  const epoch = 'epoch' in geometryMetadata ? geometryMetadata['epoch'] : previousColumn?.epoch;
  validateRequirement(
    ID,
    edges === undefined || edges === 'planar' || edges === 'spherical',
    'table geometry edges must be omitted, planar or spherical'
  );
  validateRequirement(
    ID,
    epoch === undefined || (typeof epoch === 'number' && Number.isFinite(epoch)),
    'table geometry epoch must be omitted or a finite decimal year'
  );
  // GeoArrow signals unknown CRS and planar edges by omitting their keys.
  if (crs === null) {
    delete geometryMetadata['crs'];
    delete geometryMetadata['crs_type'];
  } else {
    geometryMetadata['crs'] = crs;
    if (typeof crs === 'object') geometryMetadata['crs_type'] = 'projjson';
    if (crs === DEFAULT_GEOPARQUET_CRS) geometryMetadata['crs_type'] = 'authority_code';
  }
  if (edges === 'spherical') geometryMetadata['edges'] = edges;
  else delete geometryMetadata['edges'];
  if (epoch !== undefined) geometryMetadata['epoch'] = epoch;

  const provenance: VectorExportProvenance = {
    sourceDatasetIds: capturedSourceIds,
    computationRecord: {id, runId, executionId}
  };
  const metadata = new Map(table.schema.metadata);
  metadata.set(VECTOR_EXPORT_PROVENANCE_METADATA_KEY, JSON.stringify(provenance));
  const fieldMetadata = new Map(geometryField.metadata);

  if (format === 'arrow') {
    if (footer && previousColumn) {
      // Match the field's selected CRS while preserving the rest of the retained document.
      // A string CRS other than CRS84 lives in the field since GeoParquet cannot represent it.
      setGeoMetadata(metadata, {
        ...footer,
        columns: {[name]: {...previousColumn, crs: getFooterCRS(crs)}}
      });
    }
    if (fieldMetadata.has(EXTENSION_METADATA) || Object.keys(geometryMetadata).length > 0) {
      fieldMetadata.set(EXTENSION_METADATA, JSON.stringify(geometryMetadata));
    }
    const nativeFields = fields.slice();
    nativeFields[geometryIndex] = geometryField.clone({metadata: fieldMetadata});
    const schema = new Schema(
      nativeFields,
      metadata,
      table.schema.dictionaries,
      table.schema.metadataVersion
    );
    // Arrow 17 cannot assemble the synthetic empty nested List batch from updateArrowTableSchema.
    const result =
      table.batches.length === 0 ? new Table(schema) : updateArrowTableSchema(table, schema);
    const {ArrowWriter} = await import('./arrow-result-writer.js');
    return encode(result, ArrowWriter, {arrow: {container: 'file'}});
  }

  // ParquetWriter uses ordinary JS objects keyed by the field names.
  validateRequirement(
    ID,
    !fieldNames.includes('__proto__'),
    'table fields must exclude __proto__ for geoparquet'
  );
  for (const field of fields) {
    if (field !== geometryField)
      validateParquetAttribute(field.name, serializeArrowType(field.type));
  }
  const geometryTypes = [GEOMETRY_TYPES[encoding]];
  setGeoMetadata(metadata, {
    version: '1.1.0',
    primary_column: name,
    columns: {
      [name]: {
        encoding: 'WKB',
        geometry_types: geometryTypes,
        crs: getFooterCRS(crs),
        edges,
        epoch
      }
    }
  });
  // The footer and embedded Arrow schema describe the actual stored representation.
  const binaryType = new Binary();
  fieldMetadata.set(EXTENSION_NAME, 'geoarrow.wkb');
  fieldMetadata.set(
    EXTENSION_METADATA,
    JSON.stringify({
      ...geometryMetadata,
      encoding: 'geoarrow.wkb',
      geometry_types: geometryTypes
    })
  );
  const binaryFields = fields.slice();
  binaryFields[geometryIndex] = new Field(name, binaryType, geometryField.nullable, fieldMetadata);
  const binarySchema = new Schema(
    binaryFields,
    metadata,
    table.schema.dictionaries,
    table.schema.metadataVersion
  );
  const batchType = new Struct(binaryFields);
  const binaryBatches = table.batches.map(batch => {
    const geometry = batch.getChildAt(geometryIndex)!;
    const children = batch.data.children.slice();
    children[geometryIndex] = convertGeoArrowVector(geometry, encoding, 'geoarrow.wkb', {
      dimension: 'xy',
      fallback: 'error'
    }).data[0];
    return new RecordBatch(
      binarySchema,
      makeData({type: batchType, length: batch.numRows, children})
    );
  });
  const result = new Table(binarySchema, binaryBatches);
  const {ParquetWriter} = await import('./parquet-result-writer.js');
  return encode(result, ParquetWriter);
}

function isIdentity(value: unknown): value is string {
  return typeof value === 'string' && value.trim().length > 0;
}

function isObject(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function readGeometryField(field: Field): Readonly<Record<string, unknown>> {
  const requirement = `table geometry field "${field.name}" must have a native GeoArrow XY layout and JSON object extension metadata`;
  let info: ReturnType<typeof getGeoArrowFieldInfo> | undefined;
  try {
    info = getGeoArrowFieldInfo(field);
  } catch (error) {
    validateRequirement(
      ID,
      false,
      `${requirement} (${error instanceof Error ? error.message : String(error)})`
    );
  }
  validateRequirement(ID, info?.dimension === 'xy', requirement);
  return info.metadata;
}

function readFooter(schema: Schema, name: string): GeoMetadata | undefined {
  if (!schema.metadata.has('geo')) return undefined;
  const footer = getGeoMetadata(schema.metadata);
  validateRequirement(
    ID,
    footer?.primary_column === name &&
      isObject(footer.columns) &&
      Object.keys(footer.columns).length === 1 &&
      Object.hasOwn(footer.columns, name) &&
      isObject(footer.columns[name]),
    `table geo metadata must describe exactly one primary geometry field "${name}"`
  );
  return footer;
}

function getFooterCRS(crs: Record<string, unknown> | string | null): GeoColumnMetadata['crs'] {
  if (crs === DEFAULT_GEOPARQUET_CRS) return undefined;
  return typeof crs === 'string' ? null : crs;
}

function validateParquetAttribute(path: string, type: DataType): void {
  if (typeof type === 'string') {
    validateRequirement(
      ID,
      !LOSSY_PARQUET_TEMPORAL_ATTRIBUTES.has(type),
      `table field "${path}" uses ${type}. GeoParquet requires a lossless attribute type with loaders.gl 5.0.3`
    );
    return;
  }
  validateRequirement(
    ID,
    type.type !== 'list' &&
      type.type !== 'large-list' &&
      type.type !== 'fixed-size-list' &&
      type.type !== 'decimal' &&
      type.type !== 'map',
    `table field "${path}" uses ${type.type}. GeoParquet requires a lossless attribute type with loaders.gl 5.0.3`
  );
  if (type.type === 'dictionary') validateParquetAttribute(path, type.dictionary);
  if ('children' in type) {
    for (const child of type.children)
      validateParquetAttribute(`${path}.${child.name}`, child.type);
  }
}

function validateInlineCRS(value: unknown, prop: string): asserts value is Record<string, unknown> {
  validateRequirement(
    ID,
    isObject(value) && isPROJJSONCRS(value),
    `${prop} must be a valid PROJJSON CRS object`
  );
}

function resolveExportCRS(
  fieldCRS: unknown,
  previousColumn: GeoColumnMetadata | undefined,
  suppliedCRS: GeoArrowResultExportOptions['geoParquetCRS'],
  format: GeoArrowResultExportOptions['format']
): Record<string, unknown> | string | null {
  const inheritedCRS = previousColumn?.crs;
  if (inheritedCRS !== undefined && inheritedCRS !== null)
    validateInlineCRS(inheritedCRS, 'table geo crs');
  let inlineOverride: Record<string, unknown> | undefined;
  if (suppliedCRS !== undefined) {
    // Validate the JSON snapshot that will be written, including caller-defined serialization.
    let serialized: unknown;
    try {
      const json = JSON.stringify(suppliedCRS);
      if (json !== undefined) serialized = JSON.parse(json);
    } catch {
      // Cycles and non-JSON input fail the same CRS validation below.
    }
    validateInlineCRS(serialized, 'geoParquetCRS');
    inlineOverride = serialized;
  }
  if (fieldCRS === undefined) {
    return previousColumn && inheritedCRS === undefined
      ? DEFAULT_GEOPARQUET_CRS
      : (inheritedCRS ?? null);
  }
  if (fieldCRS === null) return null;
  if (isObject(fieldCRS)) {
    validateInlineCRS(fieldCRS, 'table geometry crs');
    return fieldCRS;
  }
  validateRequirement(
    ID,
    isIdentity(fieldCRS),
    'table geometry crs must be null, a PROJJSON object or a nonempty string'
  );
  const authorityCode = normalizeCRSIdentifier(fieldCRS);
  if (authorityCode === DEFAULT_GEOPARQUET_CRS) return DEFAULT_GEOPARQUET_CRS;
  const inlineCRS = inlineOverride ?? inheritedCRS;
  if (!inlineCRS && format === 'arrow') return fieldCRS;
  validateRequirement(
    ID,
    inlineCRS !== undefined && inlineCRS !== null,
    'geoParquetCRS must provide equivalent inline PROJJSON for a geometry field with a non-CRS84 string crs'
  );
  const identity = inlineCRS['id'];
  if (
    isObject(identity) &&
    typeof identity['authority'] === 'string' &&
    (typeof identity['code'] === 'number' || typeof identity['code'] === 'string') &&
    /^[^\s:]+:[^\s:]+$/.test(authorityCode)
  ) {
    validateRequirement(
      ID,
      normalizeCRSIdentifier(`${identity['authority']}:${identity['code']}`) === authorityCode,
      'geoParquetCRS authority code must match the geometry field crs'
    );
  }
  return inlineCRS;
}
