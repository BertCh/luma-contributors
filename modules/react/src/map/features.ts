// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CSVLoader, CSVWriter} from '@loaders.gl/tables/csv/bundled';
import {booleanPointInPolygon} from '@turf/boolean-point-in-polygon';
import {coordEach} from '@turf/meta';
import type * as GeoJSON from 'geojson';
import KDBush from 'kdbush';
import {
  type Bounds,
  crossesAntimeridian,
  EARTH_CIRCUMFERENCE_METERS,
  greatCircleDistance,
  measureArea,
  measureDistance
} from './projection';

export type MapFeature = GeoJSON.Feature<
  | GeoJSON.Point
  | GeoJSON.LineString
  | GeoJSON.Polygon
  | GeoJSON.MultiPoint
  | GeoJSON.MultiPolygon
  | GeoJSON.MultiLineString,
  Record<string, unknown>
>;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isPosition(value: unknown): value is GeoJSON.Position {
  return (
    Array.isArray(value) &&
    value.length >= 2 &&
    value.every(Number.isFinite) &&
    Math.abs(value[0]) <= 180 &&
    Math.abs(value[1]) <= 90
  );
}

function isLine(value: unknown): value is GeoJSON.Position[] {
  return Array.isArray(value) && value.length >= 2 && value.every(isPosition);
}

function isRing(value: unknown): boolean {
  if (!isLine(value) || value.length < 4) return false;
  const first = value[0];
  const last = value[value.length - 1];
  return first.length === last.length && first.every((number, index) => number === last[index]);
}

function isPolygon(value: unknown): boolean {
  return Array.isArray(value) && value.length > 0 && value.every(isRing);
}

function isGeometry(value: unknown): value is MapFeature['geometry'] {
  if (!isRecord(value)) return false;
  const {type, coordinates} = value;
  if (!Array.isArray(coordinates) || !coordinates.length) return false;
  switch (type) {
    case 'Point':
      return isPosition(coordinates);
    case 'MultiPoint':
      return coordinates.every(isPosition);
    case 'LineString':
      return isLine(coordinates);
    case 'MultiLineString':
      return coordinates.every(isLine);
    case 'Polygon':
      return isPolygon(coordinates);
    case 'MultiPolygon':
      return coordinates.every(isPolygon);
    default:
      return false;
  }
}

function validateFeature(value: unknown, index: number): MapFeature {
  if (!isRecord(value) || value['type'] !== 'Feature') {
    throw new Error(`Expected a GeoJSON Feature at position ${index + 1}.`);
  }
  const {geometry, properties, id} = value;
  if (!isGeometry(geometry)) {
    throw new Error(
      `Invalid geometry in feature ${index + 1}. Check longitude/latitude coordinates, line lengths and closed polygon rings.`
    );
  }
  if (properties != null && !isRecord(properties)) {
    throw new Error(`Invalid properties in feature ${index + 1}.`);
  }
  if (id !== undefined && typeof id !== 'string' && typeof id !== 'number') {
    throw new Error(`Invalid id in feature ${index + 1}.`);
  }
  if (
    typeof id === 'number' &&
    (!Number.isFinite(id) || (Number.isInteger(id) && !Number.isSafeInteger(id)))
  ) {
    throw new Error(`Invalid numeric id in feature ${index + 1}. Use a string identifier.`);
  }
  if (properties) validatePropertyNumbers(properties, index);
  // Discard cached bounds without mutating materialized inputs.
  const {bbox: _bounds, ...uncachedGeometry} = geometry;
  const feature: MapFeature = {
    type: 'Feature',
    geometry: uncachedGeometry,
    properties: properties ?? {}
  };
  if (id !== undefined) feature.id = id;
  return feature;
}

function validatePropertyNumbers(properties: Record<string, unknown>, index: number) {
  const pending: object[] = [properties];
  const visited = new WeakSet<object>();
  while (pending.length) {
    const object = pending.pop()!;
    if (visited.has(object)) continue;
    visited.add(object);
    for (const value of Object.values(object)) {
      if (typeof value === 'number' && !Number.isFinite(value)) {
        throw new Error(`Nonfinite property number in feature ${index + 1}.`);
      }
      if (value !== null && typeof value === 'object') pending.push(value);
    }
  }
}

/** Validate decoded GeoJSON features, optionally collecting per-record errors. */
export function validateMapFeatures(
  features: readonly unknown[],
  reject?: (message: string) => void
): MapFeature[] {
  if (!reject) return features.map(validateFeature);
  const accepted: MapFeature[] = [];
  for (const [index, feature] of features.entries()) {
    try {
      accepted.push(validateFeature(feature, index));
    } catch (error) {
      reject(error instanceof Error ? error.message : 'Invalid GeoJSON feature.');
    }
  }
  return accepted;
}

const LONGITUDE = /^(lon|lng|longitude)$/i;
const LATITUDE = /^(lat|latitude)$/i;
const DECIMAL = /^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i;
const MAXIMUM_CSV_CELLS = 4_000_000;
const MAXIMUM_POINT_JOIN_CANDIDATES = 5_000_000;

/** Guard CSV structure while the loader discards quote diagnostics. */
export function validateDelimitedText(text: string, delimiter: string) {
  const structural = /["\r\n]/g;
  let recordEnding: string | undefined;
  for (let token = structural.exec(text); token; token = structural.exec(text)) {
    const opening = token.index;
    if (token[0] !== '"') {
      const ending = text.startsWith('\r\n', opening) ? '\r\n' : token[0];
      if (recordEnding && ending !== recordEnding) {
        throw new Error(
          'Mixed record endings in CSV data. Use the same line ending for every row.'
        );
      }
      recordEnding = ending;
      structural.lastIndex = opening + ending.length;
      continue;
    }
    const previous = text[opening - 1];
    const afterDelimiter =
      opening >= delimiter.length && text.startsWith(delimiter, opening - delimiter.length);
    if (
      opening !== 0 &&
      !(opening === 1 && previous === '\uFEFF') &&
      previous !== '\r' &&
      previous !== '\n' &&
      !afterDelimiter
    ) {
      throw new Error('Unexpected quote in CSV data.');
    }
    let closing = text.indexOf('"', opening + 1);
    while (closing !== -1 && text[closing + 1] === '"') {
      closing = text.indexOf('"', closing + 2);
    }
    if (closing === -1) throw new Error('Unmatched quote in CSV data.');
    const after = closing + 1;
    if (
      after !== text.length &&
      text[after] !== '\r' &&
      text[after] !== '\n' &&
      !text.startsWith(delimiter, after)
    ) {
      throw new Error(
        'Invalid closing quote in CSV data. Follow it immediately with a delimiter or line ending.'
      );
    }
    structural.lastIndex = after;
  }
}

/** Preserve the source rows until a user has chosen the coordinate columns. */
export function parsePointTable(text: string, delimiter: string) {
  validateDelimitedText(text, delimiter);
  const {data} = CSVLoader.parseTextSync(text, {
    csv: {
      shape: 'array-row-table',
      header: false,
      dynamicTyping: false,
      skipEmptyLines: true,
      delimitersToGuess: [delimiter]
    }
  }) as {data: string[][]};
  const columns = data[0]?.map(column => column.trim()) ?? [];
  if (new Set(columns).size !== columns.length || columns.some(column => !column)) {
    throw new Error('CSV column names must be nonempty and unambiguous.');
  }
  const longitudes = columns.filter(column => LONGITUDE.test(column));
  const latitudes = columns.filter(column => LATITUDE.test(column));
  return {
    columns,
    data,
    longitude: longitudes.length === 1 ? longitudes[0] : '',
    latitude: latitudes.length === 1 ? latitudes[0] : ''
  };
}

/** Only the interactive preview opts in to collecting rejected records. */
export function pointTableFeatures(
  table: ReturnType<typeof parsePointTable>,
  reject?: (message: string) => void
): MapFeature[] {
  const {columns, data} = table;
  const longitude = columns.indexOf(table.longitude);
  const latitude = columns.indexOf(table.latitude);
  if (longitude < 0 || latitude < 0 || longitude === latitude) {
    throw new Error('Choose separate longitude and latitude columns in decimal degrees.');
  }
  const attributes = columns
    .map((name, index) => ({name, index}))
    .filter(column => column.index !== longitude && column.index !== latitude);
  const features: MapFeature[] = [];
  for (let index = 1; index < data.length; index++) {
    const row = data[index];
    const coordinates = [readNumericAttribute(row[longitude]), readNumericAttribute(row[latitude])];
    if (row.length !== columns.length || !isPosition(coordinates)) {
      const message =
        row.length !== columns.length
          ? `Unexpected number of columns in CSV row ${index + 1}. Expected ${columns.length}, found ${row.length}.`
          : !row[longitude].trim() || !row[latitude].trim()
            ? `Missing longitude or latitude in CSV row ${index + 1}.`
            : `Invalid longitude or latitude in CSV row ${index + 1}. Use −180…180° and −90…90°.`;
      if (!reject) throw new Error(message);
      reject(message);
      continue;
    }
    features.push({
      type: 'Feature',
      geometry: {type: 'Point', coordinates},
      properties: Object.fromEntries(attributes.map(column => [column.name, row[column.index]]))
    });
  }
  return features;
}

export function parseGeoJsonFeatures(
  input: string,
  reject?: (message: string) => void
): MapFeature[] {
  const value: unknown = JSON.parse(input);
  if (isRecord(value) && value['type'] === 'FeatureCollection') {
    const features = value['features'];
    if (!Array.isArray(features)) throw new Error('Expected a GeoJSON features array.');
    return validateMapFeatures(features, reject);
  }
  return [validateFeature(value, 0)];
}

/** Read lon/lat GeoJSON or CSV. Keep CSV attributes as strings, including leading zeros. */
export function parseMapFeatures(text: string): MapFeature[] {
  const input = text.trimStart();
  if (!input) throw new Error('Expected GeoJSON or CSV data.');
  if (input.startsWith('{')) return parseGeoJsonFeatures(input);
  return pointTableFeatures(parsePointTable(input, ','));
}

/** West, south, east, north from the actual vertices, disregarding cached bounds. */
export function getFeatureBounds(
  features: readonly MapFeature[]
): [number, number, number, number] {
  let west = Infinity;
  let south = Infinity;
  let east = -Infinity;
  let north = -Infinity;
  function includePosition([longitude, latitude]: GeoJSON.Position): void {
    west = Math.min(west, longitude);
    south = Math.min(south, latitude);
    east = Math.max(east, longitude);
    north = Math.max(north, latitude);
  }
  for (const feature of features) coordEach(feature, includePosition);
  if (west === Infinity) throw new Error('Cannot compute bounds without coordinates.');
  return [west, south, east, north];
}

/** Midpoint of the bounding box, which can lie outside a concave polygon. */
export function getFeatureCenter(feature: MapFeature): [number, number] {
  const [west, south, east, north] = getFeatureBounds([feature]);
  return [(west + east) / 2, (south + north) / 2];
}

/** Spherical horizontal measurements. Polygon length includes all hole boundaries. */
export function measureFeature({geometry}: MapFeature): {
  lengthMeters: number | null;
  areaSquareMeters: number | null;
} {
  switch (geometry.type) {
    case 'Point':
    case 'MultiPoint':
      return {lengthMeters: null, areaSquareMeters: null};
    case 'LineString':
      return {lengthMeters: measureDistance(geometry.coordinates), areaSquareMeters: null};
    case 'MultiLineString':
      return {
        lengthMeters: geometry.coordinates.reduce((sum, line) => sum + measureDistance(line), 0),
        areaSquareMeters: null
      };
    case 'Polygon':
    case 'MultiPolygon': {
      const polygons = geometry.type === 'Polygon' ? [geometry.coordinates] : geometry.coordinates;
      let lengthMeters = 0;
      let areaSquareMeters = 0;
      for (const polygon of polygons) {
        for (const [index, ring] of polygon.entries()) {
          lengthMeters += measureDistance(ring);
          areaSquareMeters += (index === 0 ? 1 : -1) * measureArea(ring);
        }
      }
      return {lengthMeters, areaSquareMeters};
    }
  }
}

const MAXIMUM_ATTRIBUTE_TEXT = 2048;

/** Bounded display text for attribute labels, search and text rules. */
export function formatAttributeValue(value: unknown): string {
  let remaining = 128;
  function snapshot(candidate: unknown, depth: number): unknown {
    remaining--;
    if (typeof candidate === 'string') return clip(candidate);
    if (typeof candidate === 'bigint') return clip(String(candidate));
    if (typeof candidate === 'function' || typeof candidate === 'symbol') return undefined;
    if (candidate === null || typeof candidate !== 'object') return candidate;
    if (depth === 6 || remaining <= 0) return '…';
    if (Array.isArray(candidate)) {
      const entries: unknown[] = [];
      for (let index = 0; index < candidate.length && remaining > 0; index++) {
        entries.push(snapshot(Object.getOwnPropertyDescriptor(candidate, index)?.value, depth + 1));
      }
      if (entries.length < candidate.length) entries.push('…');
      return entries;
    }
    const result: Record<string, unknown> = Object.create(null);
    for (const key in candidate) {
      const entry = Object.getOwnPropertyDescriptor(candidate, key);
      if (!entry) continue;
      if (remaining <= 0) {
        result['…'] = '…';
        break;
      }
      result[clip(key)] = snapshot(entry.value, depth + 1);
    }
    return result;
  }
  function clip(text: string) {
    return text.length > MAXIMUM_ATTRIBUTE_TEXT
      ? text.slice(0, MAXIMUM_ATTRIBUTE_TEXT - 1) + '…'
      : text;
  }
  try {
    if (value == null) return '';
    if (typeof value !== 'object') {
      return typeof value === 'function' ? '[Function]' : clip(String(value));
    }
    return clip(JSON.stringify(snapshot(value, 0)));
  } catch {
    return '[Unreadable attribute]';
  }
}

/** Search literal strings in full and use bounded text for structured values. */
export function matchesAttributeQuery(value: unknown, lowercaseQuery: string): boolean {
  if (value == null) return false;
  const text = typeof value === 'string' ? value : formatAttributeValue(value);
  return text.toLowerCase().includes(lowercaseQuery);
}

function spreadsheetSafeCell(value: string) {
  return /^[\u0000-\u001f\u007f]|^[\s\u0000-\u001f\u007f]*[=+@＝＋－＠-]/u.test(value)
    ? "'" + value
    : value;
}

/**
 * CSV represents each feature by its center. The raw CSV mode preserves literal cell text.
 * Use GeoJSON to retain full geometry.
 */
export function exportMapFeatures(
  features: readonly MapFeature[],
  format: 'csv' | 'geojson',
  csvMode: 'spreadsheet-safe' | 'raw' = 'spreadsheet-safe'
): string {
  if (format === 'geojson') return JSON.stringify({type: 'FeatureCollection', features});
  const keys = new Set<string>();
  for (const feature of features) {
    for (const key of Object.keys(feature.properties)) keys.add(key);
  }
  // The writer materializes every cell, including empty cells and the header.
  if ((features.length + 1) * (keys.size + 2) > MAXIMUM_CSV_CELLS) {
    throw new RangeError(
      'CSV export exceeds the 4,000,000 cell limit. Filter to fewer rows or export GeoJSON.'
    );
  }
  const attributes = [...keys];
  const names = ['lon', 'lat'];
  const used = new Set(names);
  for (const key of attributes) {
    let name = key.trim();
    if (!name || LONGITUDE.test(name) || LATITUDE.test(name)) name = `property.${name}`;
    if (csvMode === 'spreadsheet-safe') name = spreadsheetSafeCell(name);
    while (used.has(name)) name = `property.${name}`;
    used.add(name);
    names.push(name);
  }
  const fields = names.map(name => ({name, type: 'utf8' as const, nullable: true}));
  const data = features.map(feature => [
    ...getFeatureCenter(feature),
    ...attributes.map(key => {
      const value = Object.hasOwn(feature.properties, key) ? feature.properties[key] : null;
      return csvMode === 'spreadsheet-safe' && typeof value === 'string'
        ? spreadsheetSafeCell(value)
        : value;
    })
  ]);
  return CSVWriter.encodeTextSync(
    {shape: 'array-row-table', schema: {fields, metadata: {}}, data},
    undefined
  );
}

function pointPositions({geometry}: MapFeature): GeoJSON.Position[] {
  if (geometry.type === 'Point') return [geometry.coordinates];
  if (geometry.type === 'MultiPoint') return geometry.coordinates;
  throw new Error('Expected Point or MultiPoint features.');
}

/** Count positions within an inclusive great-circle radius for each Point or MultiPoint origin. */
export function countWithinDistance(
  origins: readonly MapFeature[],
  points: readonly MapFeature[],
  meters: number
): MapFeature[] {
  if (!Number.isFinite(meters) || meters <= 0) {
    throw new RangeError('Enter a positive radius in meters.');
  }
  const positions = points.flatMap(pointPositions);
  const index = new KDBush(positions.length);
  for (const position of positions) index.add(...projectPosition(position));
  index.finish();
  const chord = 2 * Math.sin(Math.PI * Math.min(0.5, meters / EARTH_CIRCUMFERENCE_METERS));
  const candidates: number[] = [];
  return origins.map(origin => {
    let count = 0;
    const locations = pointPositions(origin);
    const counted = locations.length > 1 ? new Set<number>() : null;
    for (const position of locations) {
      // The planar projection of a chord can only shorten it. Allow for rounding
      // in this broad phase, then apply the inclusive float64 distance limit.
      const size = index.withinInto(...projectPosition(position), chord + 1e-14, candidates);
      for (let candidate = 0; candidate < size; candidate++) {
        const target = candidates[candidate];
        if (!counted?.has(target) && greatCircleDistance(position, positions[target]) <= meters) {
          count++;
          counted?.add(target);
        }
      }
    }
    return {...origin, properties: {...origin.properties, count}};
  });

  function projectPosition([longitude, latitude]: GeoJSON.Position): [number, number] {
    const radians = Math.PI / 180;
    const horizontalRadius = Math.cos(latitude * radians);
    return [
      horizontalRadius * Math.cos(longitude * radians),
      horizontalRadius * Math.sin(longitude * radians)
    ];
  }
}

/** Count individual positions, including boundaries, independently for each area. */
export function joinPointCounts(
  areas: readonly MapFeature[],
  points: readonly MapFeature[]
): MapFeature[] {
  return joinPoints(areas, points);
}

/** Summarize a numeric point attribute per polygon, weighting each position equally. */
export function joinPointStatistics(
  areas: readonly MapFeature[],
  points: readonly MapFeature[],
  field: string
): MapFeature[] {
  if (!field.trim()) throw new Error('Choose a numeric point field.');
  return joinPoints(areas, points, field);
}

export function readNumericAttribute(value: unknown): number {
  if (typeof value === 'number') return Number.isFinite(value) ? value : NaN;
  if (typeof value !== 'string' || !DECIMAL.test(value.trim())) return NaN;
  const numeric = Number(value);
  return Number.isFinite(numeric) && (!Number.isInteger(numeric) || Number.isSafeInteger(numeric))
    ? numeric
    : NaN;
}

function joinPoints(
  areas: readonly MapFeature[],
  points: readonly MapFeature[],
  field?: string
): MapFeature[] {
  const positions: GeoJSON.Position[] = [];
  const values: number[] = [];
  for (const point of points) {
    const value = field === undefined ? NaN : readNumericAttribute(point.properties[field]);
    for (const position of pointPositions(point)) {
      positions.push(position);
      if (field !== undefined) values.push(value);
    }
  }
  const index = new KDBush(positions.length);
  for (const [longitude, latitude] of positions) index.add(longitude, latitude);
  index.finish();
  let remainingCandidates = MAXIMUM_POINT_JOIN_CANDIDATES;
  return areas.map((area, indexInAreas) => {
    const {geometry} = area;
    if (geometry.type !== 'Polygon' && geometry.type !== 'MultiPolygon') {
      throw new Error('Expected Polygon or MultiPolygon areas.');
    }
    const polygons = geometry.type === 'Polygon' ? [geometry.coordinates] : geometry.coordinates;
    if (polygons.some(polygon => polygon.some(crossesAntimeridian))) {
      throw new Error(
        `Area ${indexInAreas + 1} crosses the antimeridian. Split it before a planar join.`
      );
    }
    if (field === undefined) {
      const conflicting = ['validCount', 'sum', 'mean', 'min', 'max'].find(name =>
        Object.hasOwn(area.properties, name)
      );
      if (conflicting)
        throw new Error(
          `Area ${indexInAreas + 1} already has a "${conflicting}" summary field. Rename or remove it before a count-only join.`
        );
    }
    // Callers may also provide unparsed GeoJSON with stale or 3D bounds.
    const polygon = geometry.bbox ? {...geometry, bbox: undefined} : geometry;
    let count = 0;
    let validCount = 0;
    let sum = 0;
    let correction = 0;
    let minimum = Infinity;
    let maximum = -Infinity;
    const nearby = index.range(...getFeatureBounds([area]));
    remainingCandidates -= nearby.length;
    if (remainingCandidates < 0) {
      throw new RangeError(
        'More than five million potential point matches. Filter the areas or reduce the point layer.'
      );
    }
    for (const candidate of nearby) {
      if (!booleanPointInPolygon(positions[candidate], polygon)) continue;
      count++;
      if (field === undefined) continue;
      const value = values[candidate];
      if (!Number.isFinite(value)) continue;
      validCount++;
      // Keep small signed observations when the index visits large values first.
      const next = sum + value;
      correction += Math.abs(sum) >= Math.abs(value) ? sum - next + value : value - next + sum;
      sum = next;
      minimum = Math.min(minimum, value);
      maximum = Math.max(maximum, value);
    }
    const properties = {...area.properties, count};
    if (field !== undefined) {
      sum += correction;
      if (!Number.isFinite(sum))
        throw new RangeError(`Point sum for "${field}" exceeds numeric range.`);
      Object.assign(properties, {
        validCount,
        sum: validCount ? sum : null,
        mean: validCount ? sum / validCount : null,
        min: validCount ? minimum : null,
        max: validCount ? maximum : null
      });
    }
    return {...area, properties};
  });
}

/** Locate a cell from a point or address a rectangular cell by its row-major index. */
export function assignGridCell(
  position: readonly number[] | number,
  [west, south, east, north]: Bounds,
  width: number | ((south: number, north: number) => number),
  height: number,
  rowOrder: 'north' | 'south' = 'north'
) {
  const startsNorth = rowOrder === 'north';
  const rowStart = startsNorth ? north : south;
  const rowEnd = startsNorth ? south : north;
  let row: number;
  let column: number;
  if (typeof position === 'number') {
    if (typeof width !== 'number') throw new Error('A cell index requires a rectangular grid.');
    row = Math.floor(position / width);
    column = position % width;
  } else {
    row = locateGridAxis(position[1], rowStart, rowEnd, height);
    column = 0;
  }
  const first = gridEdge(rowStart, rowEnd, height, row);
  const last = gridEdge(rowStart, rowEnd, height, row + 1);
  const bottom = startsNorth ? last : first;
  const top = startsNorth ? first : last;
  const columns = typeof width === 'number' ? width : width(bottom, top);
  if (typeof position !== 'number') column = locateGridAxis(position[0], west, east, columns);
  const bounds: Bounds = [
    gridEdge(west, east, columns, column),
    bottom,
    gridEdge(west, east, columns, column + 1),
    top
  ];
  return {row, column, columns, bounds};
}

function gridEdge(start: number, end: number, count: number, index: number) {
  if (index === count) return end;
  return start + (end - start) * (index / count);
}

function locateGridAxis(position: number, start: number, end: number, count: number) {
  const direction = end >= start ? 1 : -1;
  const atOrAfter = (index: number) =>
    direction * position >= direction * gridEdge(start, end, count, index);
  const estimate = Math.min(
    count - 1,
    Math.max(0, Math.floor(((position - start) / (end - start)) * count))
  );
  // An exact interior edge is owned by the cell starting at that edge. The outer
  // edge belongs to the final cell. Compare with the vertices that callers emit.
  let first = 0;
  let last = count - 1;
  if (estimate > 0 && !atOrAfter(estimate)) last = estimate - 1;
  else if (estimate < last && atOrAfter(estimate + 1)) first = estimate + 1;
  else return estimate;
  while (first < last) {
    const middle = first + Math.ceil((last - first) / 2);
    if (atOrAfter(middle)) first = middle;
    else last = middle - 1;
  }
  return first;
}

/** Occupied cells only. Fit whole columns around each latitude band at its midpoint. */
export function aggregateGrid(points: readonly MapFeature[], cellMeters: number): MapFeature[] {
  if (!Number.isFinite(cellMeters) || cellMeters <= 0) {
    throw new Error('Cell size must be a positive finite number of meters.');
  }
  const rows = Math.max(1, Math.round(EARTH_CIRCUMFERENCE_METERS / (2 * cellMeters)));
  if (!Number.isSafeInteger(2 * rows)) throw new Error('Cell size is too small.');
  const cells = new Map<string, GeoJSON.Feature<GeoJSON.Polygon, {count: number}>>();
  for (const point of points) {
    for (const position of pointPositions(point)) addPosition(position);
  }
  return Array.from(cells.values());

  function countColumns(south: number, north: number) {
    const scale = Math.cos(((south + north) * Math.PI) / 360);
    return Math.max(1, Math.round((EARTH_CIRCUMFERENCE_METERS * scale) / cellMeters));
  }

  function addPosition(position: GeoJSON.Position) {
    const {
      row,
      column,
      columns,
      bounds: [west, south, east, north]
    } = assignGridCell(position, [-180, -90, 180, 90], countColumns, rows, 'south');
    const key = `${row},${column}`;
    const existing = cells.get(key);
    if (existing) {
      existing.properties.count++;
      return;
    }
    // Split very wide edges so short-arc measurements follow the intended band.
    const segments = columns > 2 ? 1 : 4 / columns;
    const base = Array.from({length: segments + 1}, (_, index) =>
      index === segments ? east : west + ((east - west) * index) / segments
    );
    const ring = [
      ...base.map(longitude => [longitude, south]),
      ...base.reverse().map(longitude => [longitude, north]),
      [west, south]
    ];
    cells.set(key, {
      type: 'Feature',
      geometry: {type: 'Polygon', coordinates: [ring]},
      properties: {count: 1}
    });
  }
}
