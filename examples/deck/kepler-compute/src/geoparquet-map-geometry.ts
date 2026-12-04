// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  readGeoParquetGeometryMetadata,
  type GeoParquetGeometryMetadata
} from '@luma-contributors/analysis/geospatial-analysis';
import * as arrow from 'apache-arrow';
import {transformMercatorToLngLat} from './raster-reprojection';
import type {RoutedArrowTable} from './source-type-routes';

type MapProjection = 'OGC:CRS84' | 'EPSG:3857';
type GeoParquetColumn = {
  metadata?: GeoParquetGeometryMetadata;
  mapProjection?: MapProjection;
};

function getMapProjection(crs: GeoParquetGeometryMetadata['crs']): MapProjection | undefined {
  if (crs === 'OGC:CRS84') return crs;
  const identifier = crs?.['id'];
  if (!identifier || typeof identifier !== 'object') return undefined;
  const {authority, code} = identifier as {authority?: unknown; code?: unknown};
  if (typeof authority !== 'string') return undefined;
  const normalizedAuthority = authority.toUpperCase();
  if (normalizedAuthority === 'OGC' && code === 'CRS84') return 'OGC:CRS84';
  if (normalizedAuthority !== 'EPSG') return undefined;
  if (code === 4326 || code === '4326') return 'OGC:CRS84';
  if (code === 3857 || code === '3857') return 'EPSG:3857';
  return undefined;
}

/** Keeps unsupported declarations in the map so their raw fields can be withheld from display. */
export function readKeplerGeoParquetColumns(
  geo: string | undefined
): ReadonlyMap<string, GeoParquetColumn> {
  const result = new Map<string, GeoParquetColumn>();
  if (geo === undefined) return result;
  let columns: unknown;
  try {
    columns = (JSON.parse(geo) as {columns?: unknown} | null)?.columns;
  } catch {
    return result;
  }
  if (!columns || typeof columns !== 'object' || Array.isArray(columns)) return result;
  for (const name of Object.keys(columns)) {
    try {
      const metadata = readGeoParquetGeometryMetadata(geo, name);
      result.set(name, {metadata, mapProjection: getMapProjection(metadata.crs)});
    } catch {
      result.set(name, {});
    }
  }
  return result;
}

function transformCoordinates(coordinates: unknown): unknown {
  if (!Array.isArray(coordinates)) throw new Error('Expected a GeoParquet coordinate array');
  if (typeof coordinates[0] === 'number') {
    const [easting, northing, ...otherOrdinates] = coordinates;
    if (!Number.isFinite(easting) || typeof northing !== 'number' || !Number.isFinite(northing)) {
      throw new Error('Expected finite GeoParquet XY coordinates');
    }
    const [longitude, latitude] = transformMercatorToLngLat(easting, northing);
    if (Math.abs(longitude) > 180 || Math.abs(latitude) > 90) {
      throw new Error('GeoParquet position is outside longitude and latitude bounds');
    }
    return [longitude, latitude, ...otherOrdinates];
  }
  return coordinates.map(transformCoordinates);
}

type WkbGeometry = {type: string; coordinates?: unknown; geometries?: WkbGeometry[]};

function projectGeometry(geometry: WkbGeometry): WkbGeometry {
  if (geometry.type === 'GeometryCollection' && geometry.geometries) {
    return {type: geometry.type, geometries: geometry.geometries.map(projectGeometry)};
  }
  return {type: geometry.type, coordinates: transformCoordinates(geometry.coordinates)};
}

function projectRow(value: unknown): string | null {
  if (typeof value !== 'string') return null;
  try {
    return JSON.stringify(projectGeometry(JSON.parse(value) as WkbGeometry));
  } catch {
    return null;
  }
}

/** Prepares map-only copies from the CPU WKB decode, with the original geometry and footer retained. */
export function prepareKeplerGeoParquetMapRoles(
  routed: RoutedArrowTable,
  columns: ReadonlyMap<string, GeoParquetColumn>
) {
  const pointGeometryColumns = new Map<string, string>();
  const blockedGeometryColumns = new Set<string>();
  const {table} = routed;
  if (!columns.size) return {table, pointGeometryColumns, blockedGeometryColumns};
  const derivedProjections = new Map<string, MapProjection>();
  const routesByName = new Map(routed.routes.map(route => [route.name, route]));
  for (const [name, {metadata, mapProjection}] of columns) {
    const derivedColumn = routesByName.get(name)?.derivedColumn;
    if (metadata?.encoding === 'WKB' || mapProjection !== 'OGC:CRS84') {
      blockedGeometryColumns.add(name);
    }
    if (!derivedColumn) continue;
    if (
      !mapProjection ||
      metadata?.encoding !== 'WKB' ||
      routesByName.get(derivedColumn)?.conversion !== 'wkb-geojson'
    ) {
      blockedGeometryColumns.add(derivedColumn);
      continue;
    }
    derivedProjections.set(derivedColumn, mapProjection);
    if (metadata.geometryTypes.length === 1 && metadata.geometryTypes[0] === 'Point') {
      pointGeometryColumns.set(derivedColumn, name);
    }
  }
  if (!derivedProjections.size) return {table, pointGeometryColumns, blockedGeometryColumns};

  const fields = table.schema.fields.map(field => {
    if (!derivedProjections.has(field.name)) return field;
    const metadata = new Map(field.metadata);
    metadata.set('ARROW:extension:metadata', JSON.stringify({crs: 'OGC:CRS84'}));
    return field.clone({metadata});
  });
  const schema = new arrow.Schema(fields, table.schema.metadata);
  const batches = table.batches.map(batch => {
    const children = fields.map((field, index) => {
      const values = batch.getChildAt(index)!;
      return derivedProjections.get(field.name) === 'EPSG:3857'
        ? arrow.vectorFromArray(Array.from(values, projectRow), new arrow.Utf8()).data[0]
        : values.data[0];
    });
    return new arrow.RecordBatch(
      schema,
      arrow.makeData({
        type: new arrow.Struct(fields),
        length: batch.numRows,
        children
      })
    );
  });
  return {table: new arrow.Table(schema, batches), pointGeometryColumns, blockedGeometryColumns};
}
