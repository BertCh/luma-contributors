// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';

const NATIVE_ENCODINGS = [
  'point',
  'linestring',
  'polygon',
  'multipoint',
  'multilinestring',
  'multipolygon'
] as const;

const WKB_KIND_BY_TYPE = new Map<string, 'points' | 'lines' | 'polygons'>([
  ['Point', 'points'],
  ['MultiPoint', 'points'],
  ['LineString', 'lines'],
  ['MultiLineString', 'lines'],
  ['Polygon', 'polygons'],
  ['MultiPolygon', 'polygons']
]);

export type GeoParquetGeometryMetadata = Readonly<{
  version: string;
  columnName: string;
  encoding: 'WKB' | (typeof NATIVE_ENCODINGS)[number];
  geometryTypes: readonly string[];
  /** 'OGC:CRS84' for omitted CRS, null for unknown, or the supplied PROJJSON. */
  crs: 'OGC:CRS84' | Readonly<Record<string, unknown>> | null;
  edges: 'planar' | 'spherical';
  epoch?: number;
}>;

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function freezeMetadata<Value>(value: Value): Value {
  if (value !== null && typeof value === 'object') {
    for (const child of Object.values(value)) freezeMetadata(child);
    Object.freeze(value);
  }
  return value;
}

/** Selects one geometry column from the GeoParquet 1.x file footer's 'geo' JSON string. */
export function readGeoParquetGeometryMetadata(
  geo: string,
  geometryColumn?: string,
  id = 'GPUGeoParquetTable'
): GeoParquetGeometryMetadata {
  let document: unknown;
  try {
    validateRequirement(id, typeof geo === 'string', 'geo must be a JSON object string');
    document = JSON.parse(geo);
  } catch {
    validateRequirement(id, false, 'geo must be a JSON object string');
  }
  validateRequirement(id, isRecord(document), 'geo must be a JSON object string');
  const {version, primary_column: primaryColumn, columns} = document;
  validateRequirement(
    id,
    typeof version === 'string' && /^1\.\d+\.\d+$/.test(version),
    'geo.version must be a GeoParquet 1.x release'
  );
  validateRequirement(
    id,
    typeof primaryColumn === 'string' &&
      primaryColumn.length > 0 &&
      isRecord(columns) &&
      Object.hasOwn(columns, primaryColumn),
    'geo.primary_column must name an entry in geo.columns'
  );
  const columnName = geometryColumn === undefined ? primaryColumn : geometryColumn;
  validateRequirement(
    id,
    typeof columnName === 'string' && columnName.length > 0 && Object.hasOwn(columns, columnName),
    'geometryColumn must name an entry in geo.columns'
  );
  const column = columns[columnName];
  validateRequirement(id, isRecord(column), 'geo.columns entry must be an object');
  const {encoding, geometry_types: geometryTypes, crs, edges, epoch} = column;
  const nativeEncoding = NATIVE_ENCODINGS.find(candidate => candidate === encoding);
  validateRequirement(
    id,
    encoding === 'WKB' || nativeEncoding !== undefined,
    'geo.columns encoding must be WKB or one of the six native GeoArrow encodings'
  );
  validateRequirement(
    id,
    Array.isArray(geometryTypes) && geometryTypes.every(value => typeof value === 'string'),
    'geo.columns geometry_types must be an array of strings'
  );
  validateRequirement(
    id,
    crs === undefined || crs === null || isRecord(crs),
    'geo.columns crs must be omitted, null, or a PROJJSON object'
  );
  validateRequirement(
    id,
    edges === undefined || edges === 'planar' || edges === 'spherical',
    'geo.columns edges must be planar or spherical'
  );
  validateRequirement(
    id,
    epoch === undefined || (typeof epoch === 'number' && Number.isFinite(epoch)),
    'geo.columns epoch must be a finite decimal year'
  );
  return Object.freeze({
    version,
    columnName,
    encoding: encoding === 'WKB' ? encoding : nativeEncoding!,
    geometryTypes: Object.freeze([...geometryTypes] as string[]),
    crs: crs === undefined ? 'OGC:CRS84' : freezeMetadata(crs),
    edges: edges ?? 'planar',
    epoch
  });
}

export function validateGeoParquetGeometryKind(
  id: string,
  metadata: GeoParquetGeometryMetadata,
  kind: 'points' | 'lines' | 'polygons'
): void {
  const encoding = metadata.encoding;
  if (encoding !== 'WKB') {
    const nativeKind = getNativeGeometryKind(encoding);
    validateRequirement(id, kind === nativeKind, `output.geometry.kind must be ${nativeKind}`);
  }
  validateRequirement(
    id,
    metadata.geometryTypes.every(geometryType => WKB_KIND_BY_TYPE.get(geometryType) === kind),
    `geo.columns geometry_types must declare only XY types in output.geometry.kind (${kind})`
  );
}

function getNativeGeometryKind(encoding: (typeof NATIVE_ENCODINGS)[number]) {
  return encoding === 'point' || encoding === 'multipoint'
    ? 'points'
    : encoding === 'linestring' || encoding === 'multilinestring'
      ? 'lines'
      : 'polygons';
}

/** @internal Resolves the output shape of a file before constructing any row-group graphs. */
export function resolveGeoParquetGeometryKind(
  id: string,
  metadata: GeoParquetGeometryMetadata,
  geometryKind?: 'points' | 'lines' | 'polygons'
): 'points' | 'lines' | 'polygons' {
  const kind =
    geometryKind ??
    (metadata.encoding === 'WKB'
      ? WKB_KIND_BY_TYPE.get(metadata.geometryTypes[0])
      : getNativeGeometryKind(metadata.encoding));
  validateRequirement(
    id,
    kind === 'points' || kind === 'lines' || kind === 'polygons',
    'geometryKind must be points, lines or polygons; supply it when WKB geometry_types is empty'
  );
  validateGeoParquetGeometryKind(id, metadata, kind);
  return kind;
}
