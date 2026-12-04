// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {CatalogRasterInput} from './catalog-raster-input';
import {JSONLoader} from '@loaders.gl/core';
import {GeoJSONLoaderWithParser as GeoJSONLoader} from '@loaders.gl/tables/geojson/parser';
import {toRadians} from '@math.gl/core/matrix';
import {EARTH_RADIUS_METERS, getGreatCircleDistanceMeters} from './catalog-geodesy';

/** Coordinate systems a catalog binding can interpret explicitly; nothing is inferred. */
export type CatalogCoordinateSystem = 'EPSG:4326' | 'planar';

export type CatalogPosition = readonly [number, number];

export type CatalogGeometry = {type: string; coordinates?: unknown} | null;

export type CatalogFeature = {
  id?: string | number | null;
  geometry: CatalogGeometry;
  properties?: Record<string, unknown> | null;
};

export type CatalogFeatureCollection = {type: 'FeatureCollection'; features: CatalogFeature[]};

export type CatalogDiagnostic = {
  code: string;
  severity: 'info' | 'warning' | 'error';
  count: number;
  message: string;
};

export type CatalogColumnType = 'string' | 'float64' | 'int32' | 'boolean';

export type CatalogOutputTable = {
  id: string;
  label: string;
  rowCount: number;
  columns: Record<string, readonly (string | number | boolean | null)[]>;
  columnTypes: Record<string, CatalogColumnType>;
  /** Column holding GeoJSON geometry text; the native Sources workflow publishes it as geometry. */
  geometryColumn?: string;
  /** Coordinate system of derived geometry, when the producing operation knows it. */
  coordinateSystem?: CatalogCoordinateSystem;
  /** Computational raster; scalar columns and optional polygons are its display/provenance view. */
  raster?: CatalogRasterInput;
};

export {EARTH_RADIUS_METERS};

/** Accepts a FeatureCollection, a single Feature or a bare geometry. */
export function parseCatalogFeatureCollection(text: string): CatalogFeatureCollection {
  // The synchronous loader returns a root array verbatim in table mode. Enclose the
  // document as one element so single features and bare geometries survive extraction.
  const table = GeoJSONLoader.parseTextSync(`[${text}]`, {geojson: {shape: 'geojson-table'}});
  if (!('features' in table) || table.features.length !== 1) {
    // GeoJSONLoader returns an empty table for syntax errors. Recover the original
    // error against the unwrapped text, including for comma-separated roots.
    JSONLoader.parseTextSync(text);
    throw new Error('Invalid GeoJSON');
  }
  const value = table.features[0] as Partial<CatalogFeature> & {
    type?: string;
    features?: CatalogFeature[];
  };
  if (value.type === 'FeatureCollection' && Array.isArray(value.features))
    return {type: 'FeatureCollection', features: value.features};
  if (value.type === 'Feature')
    return {type: 'FeatureCollection', features: [value as CatalogFeature]};
  if (typeof value.type !== 'string') throw new Error('Invalid GeoJSON');
  return {
    type: 'FeatureCollection',
    features: [{geometry: value as CatalogGeometry, properties: {}}]
  };
}

export function getFeatureIdentity(feature: CatalogFeature): string | null {
  return feature.id === undefined || feature.id === null ? null : String(feature.id);
}

function isPosition(value: unknown): value is CatalogPosition {
  return (
    Array.isArray(value) &&
    value.length >= 2 &&
    typeof value[0] === 'number' &&
    typeof value[1] === 'number'
  );
}

/** Rejects malformed raw XY before a reader can silently remove a vertex. */
export function validateCatalogGeometryPositions(
  geometry: CatalogGeometry,
  id = 'geometry-input'
): void {
  if (!geometry) return;
  const depths: Record<string, number> = {
    Point: 0,
    MultiPoint: 1,
    LineString: 1,
    MultiLineString: 2,
    Polygon: 2,
    MultiPolygon: 3
  };
  const depth = depths[geometry.type];
  if (depth === undefined) return;
  const visit = (value: unknown, remaining: number): void => {
    if (!Array.isArray(value) || (remaining === 0 && !isPosition(value)))
      throw new Error(
        `${id}: input coordinates require numeric XY positions before projection and float32 conversion`
      );
    if (remaining > 0) for (const child of value) visit(child, remaining - 1);
  };
  visit(geometry.coordinates, depth);
}

export function getLineParts(geometry: CatalogGeometry): CatalogPosition[][] {
  if (!geometry) return [];
  if (geometry.type === 'LineString')
    return [(geometry.coordinates as unknown[]).filter(isPosition)];
  if (geometry.type === 'MultiLineString')
    return (geometry.coordinates as unknown[][]).map(part => part.filter(isPosition));
  return [];
}

/** Polygon parts, each an array of rings (shell first). */
export function getPolygonParts(geometry: CatalogGeometry): CatalogPosition[][][] {
  if (!geometry) return [];
  if (geometry.type === 'Polygon')
    return [(geometry.coordinates as unknown[][]).map(ring => ring.filter(isPosition))];
  if (geometry.type === 'MultiPolygon')
    return (geometry.coordinates as unknown[][][]).map(polygon =>
      polygon.map(ring => ring.filter(isPosition))
    );
  return [];
}

export function getPointPositions(geometry: CatalogGeometry): CatalogPosition[] {
  if (!geometry) return [];
  if (geometry.type === 'Point')
    return isPosition(geometry.coordinates) ? [geometry.coordinates] : [];
  if (geometry.type === 'MultiPoint') return (geometry.coordinates as unknown[]).filter(isPosition);
  return [];
}

export function countFeatureVertices(feature: CatalogFeature): number {
  const geometry = feature.geometry;
  if (!geometry) return 0;
  const lines = getLineParts(geometry).reduce((count, part) => count + part.length, 0);
  const polygons = getPolygonParts(geometry).reduce(
    (count, polygon) => count + polygon.reduce((sum, ring) => sum + ring.length, 0),
    0
  );
  return lines + polygons + getPointPositions(geometry).length;
}

export function countCollectionVertices(collection: CatalogFeatureCollection): number {
  return collection.features.reduce((count, feature) => count + countFeatureVertices(feature), 0);
}

/** Haversine for EPSG:4326 (meters); Euclidean coordinate units for planar. */
export function measureDistance(
  first: CatalogPosition,
  second: CatalogPosition,
  coordinateSystem: CatalogCoordinateSystem
): number {
  if (coordinateSystem === 'planar') return Math.hypot(second[0] - first[0], second[1] - first[1]);
  return getGreatCircleDistanceMeters(first[0], first[1], second[0], second[1]);
}

export function measurePathLength(
  coordinates: readonly CatalogPosition[],
  coordinateSystem: CatalogCoordinateSystem
): number {
  let length = 0;
  for (let index = 1; index < coordinates.length; index++)
    length += measureDistance(coordinates[index - 1], coordinates[index], coordinateSystem);
  return length;
}

/** Signed area; planar shoelace or spherical (Chamberlain-Duquette) in square meters. */
export function measureRingSignedArea(
  ring: readonly CatalogPosition[],
  coordinateSystem: CatalogCoordinateSystem
): number {
  if (!ring.length) return 0;
  const [referenceX, referenceY] = ring[0];
  let sum = 0;
  let previousLongitude = referenceX;
  let previousOffset = 0;
  const referenceSine = Math.sin(toRadians(referenceY));
  for (let index = 0; index < ring.length; index++) {
    const [x1, y1] = ring[index];
    const [x2, y2] = ring[(index + 1) % ring.length];
    if (coordinateSystem === 'planar') {
      sum += (x1 - referenceX) * (y2 - referenceY) - (x2 - referenceX) * (y1 - referenceY);
    } else {
      // Follow the short arc at the date line, accumulating offsets from the first vertex.
      const difference = x2 - previousLongitude;
      const nextOffset = previousOffset + difference - 360 * Math.round(difference / 360);
      sum +=
        toRadians(nextOffset - previousOffset) *
        (Math.sin(toRadians(y1)) - referenceSine + Math.sin(toRadians(y2)) - referenceSine);
      previousLongitude = x2;
      previousOffset = nextOffset;
    }
  }
  if (coordinateSystem === 'planar') return sum / 2;
  // A ring winding around a pole ends one revolution from the unwrapped reference longitude.
  sum += toRadians(previousOffset) * (2 + 2 * referenceSine);
  const sphereArea = 4 * Math.PI * EARTH_RADIUS_METERS ** 2;
  const area = (sum * EARTH_RADIUS_METERS ** 2) / 2;
  return area > sphereArea / 2
    ? area - sphereArea
    : area < -sphereArea / 2
      ? area + sphereArea
      : area;
}

export function makeCatalogGeometryText(type: string, coordinates: unknown): string {
  return JSON.stringify({type, coordinates});
}

/** Deterministic 32-bit FNV-1a content hash used to bind serialized invocations to inputs. */
export function hashCatalogText(text: string): string {
  let hash = 0x811c9dc5;
  for (let index = 0; index < text.length; index++) {
    hash ^= text.charCodeAt(index);
    hash = Math.imul(hash, 0x01000193) >>> 0;
  }
  return hash.toString(16).padStart(8, '0');
}

export function addCatalogDiagnostic(
  diagnostics: CatalogDiagnostic[],
  code: string,
  severity: CatalogDiagnostic['severity'],
  message: string,
  count = 1
): void {
  const existing = diagnostics.find(diagnostic => diagnostic.code === code);
  if (existing) existing.count += count;
  else diagnostics.push({code, severity, count, message});
}

/** Builds an output table and infers nothing: callers declare every column type. */
export function makeCatalogTable(
  id: string,
  label: string,
  columnTypes: Record<string, CatalogColumnType>,
  geometryColumn?: string
): CatalogOutputTable & {columns: Record<string, (string | number | boolean | null)[]>} {
  const columns: Record<string, (string | number | boolean | null)[]> = {};
  for (const name of Object.keys(columnTypes)) columns[name] = [];
  return {id, label, rowCount: 0, columns, columnTypes, geometryColumn};
}

export function appendCatalogRow(
  table: CatalogOutputTable,
  row: Record<string, string | number | boolean | null>
): void {
  for (const name of Object.keys(table.columnTypes))
    (table.columns[name] as (string | number | boolean | null)[]).push(row[name] ?? null);
  table.rowCount++;
}

/** Reject projected coordinates declared as longitude/latitude before geometry work starts. */
export function validateCatalogCoordinateSystem(
  bindingId: string,
  coordinateSystem: unknown,
  inputs: Readonly<Record<string, CatalogFeatureCollection>>
): void {
  if (coordinateSystem !== 'EPSG:4326') return;
  for (const collection of Object.values(inputs)) {
    for (const feature of collection.features) {
      const positions = [
        ...getPointPositions(feature.geometry),
        ...getLineParts(feature.geometry).flat(),
        ...getPolygonParts(feature.geometry).flat(2)
      ];
      if (
        positions.some(
          ([longitude, latitude]) =>
            !Number.isFinite(longitude) ||
            !Number.isFinite(latitude) ||
            Math.abs(longitude) > 180 ||
            Math.abs(latitude) > 90
        )
      ) {
        throw new Error(
          `${bindingId}: coordinateSystem EPSG:4326 requires longitude in [-180, 180] and latitude in [-90, 90]; use coordinateSystem=planar for projected coordinates.`
        );
      }
    }
  }
}

/** The CPU and GPU ear-clipping engines share the same per-part vertex budget. */
export function validatePolygonTriangulationCapacity(polygons: CatalogFeatureCollection): void {
  for (const feature of polygons.features) {
    for (const polygon of getPolygonParts(feature.geometry)) {
      const count = polygon.reduce(
        (total, ring) =>
          total +
          ring.length -
          (ring.length > 1 &&
          ring[0][0] === ring[ring.length - 1][0] &&
          ring[0][1] === ring[ring.length - 1][1]
            ? 1
            : 0),
        0
      );
      if (count > 1500)
        throw new Error(
          'polygon-triangulation: polygons part vertex count exceeds the 1,500 vertex limit; simplify or split the polygon part.'
        );
    }
  }
}

/** Visits every position in feature, part, ring and vertex order without argument spreading. */
export function* iterateCatalogPositions(
  collections: readonly CatalogFeatureCollection[]
): IterableIterator<CatalogPosition> {
  for (const collection of collections)
    for (const feature of collection.features) {
      yield* getPointPositions(feature.geometry);
      for (const part of getLineParts(feature.geometry)) yield* part;
      for (const polygon of getPolygonParts(feature.geometry))
        for (const ring of polygon) yield* ring;
    }
}

/** Source-coordinate diagnostic shared by validity engines: raw XY must fit finite float32. */
export function getCatalogFloat32CoordinateDiagnostic(
  geometry: CatalogGeometry
): 'non-finite-coordinate' | undefined {
  validateCatalogGeometryPositions(geometry);
  for (const [x, y] of iterateCatalogPositions([
    {type: 'FeatureCollection', features: [{geometry}]}
  ]))
    if (!Number.isFinite(Math.fround(x)) || !Number.isFinite(Math.fround(y)))
      return 'non-finite-coordinate';
  return undefined;
}
