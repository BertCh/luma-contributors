// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {compareWithThreshold} from '../../threshold';
import type {Buffer} from '@luma.gl/core/api';
import {packMapPolygons} from '../../../map/polygons';
import type {Coordinate} from '../../../map/projection';
import {collectObservations, type PointGrid} from '../points-grid';
import {getGrid, type RasterGrid} from '../raster-grid';
import {getColumn} from '../statistics-input';
import type {ToolInput, ToolValues} from '../types';

type OriginalPositions = Map<string, readonly number[]>;
type PackPosition = (
  row: number,
  original: readonly number[],
  packed: Coordinate,
  previous?: readonly number[]
) => void;
type PackPointOptions = {planar?: boolean; onPosition?: PackPosition};

// Inputs in the same frame may share this map to catch collisions across layers.
function createPositionPacker(origin: Coordinate, originals: OriginalPositions = new Map()) {
  return (position: readonly number[]): [number, number] => {
    const longitude = Math.fround(position[0] - origin[0]);
    const latitude = Math.fround(position[1] - origin[1]);
    if (!Number.isFinite(longitude) || !Number.isFinite(latitude))
      throw new Error('Coordinates exceed the float32 range.');
    const key = longitude + ',' + latitude;
    const previous = originals.get(key);
    if (previous && (previous[0] !== position[0] || previous[1] !== position[1]))
      throw new Error('Distinct positions coincide at float32 precision. Choose a smaller extent.');
    originals.set(key, position);
    return [longitude, latitude];
  };
}

/** Positions are local longitude/latitude pairs. Multipart observations repeat the source row. */
export function packPointPositions(
  input: ToolInput,
  localOrigin?: Coordinate,
  originals?: OriginalPositions,
  options: PackPointOptions = {}
) {
  const {layer, rows: sourceRows} = input;
  const observations = options.planar
    ? sourceRows.flatMap(row => {
        const {geometry} = layer.features[row];
        if (geometry.type !== 'Point' && geometry.type !== 'MultiPoint')
          throw new Error('Choose only points or multipoints.');
        const points = geometry.type === 'Point' ? [geometry.coordinates] : geometry.coordinates;
        return points.map(point => {
          if (!(Math.abs(point[0]) <= 180 && Math.abs(point[1]) <= 90))
            throw new Error('Choose points within ±180° longitude and ±90° latitude.');
          return {point, row};
        });
      })
    : collectObservations(layer, sourceRows).observations;
  if (!observations.length) throw new Error('No usable observations in ' + layer.name + '.');
  if (observations.length > 100000) throw new Error('Filter to 100,000 usable locations or fewer.');
  const first = observations[0].point;
  const origin: Coordinate = localOrigin ?? [first[0], first[1]];
  const pack = createPositionPacker(origin, originals);
  const positions = new Float32Array(observations.length * 2);
  const rows = new Uint32Array(observations.length);
  for (const [index, {point, row}] of observations.entries()) {
    const packed = pack(point);
    positions.set(packed, index * 2);
    options.onPosition?.(row, point, packed);
    rows[index] = row;
  }
  return {positions, rows, origin};
}

/** Dense values aligned to the selected rows. A set mask bit identifies a missing value. */
export function packNumericColumn(input: ToolInput, field: ToolValues[string]) {
  const column = getColumn(input, field);
  const values = new Float32Array(input.rows.length);
  const missing = new Uint32Array(input.rows.length);
  for (const [index, row] of input.rows.entries()) {
    const value = column[row];
    if (Number.isNaN(value) || value === undefined) {
      missing[index] = 1;
      continue;
    }
    const rounded = Math.fround(value);
    if (!Number.isFinite(rounded))
      throw new Error('Field ' + field + ' exceeds the float32 range at row ' + (row + 1) + '.');
    values[index] = rounded;
  }
  return {values, missing};
}

/** Reuse the map's ring, polygon and feature offsets with locally translated vertices. */
export function packPolygonRings(
  input: ToolInput,
  localOrigin?: Coordinate,
  originals?: OriginalPositions,
  onPosition?: PackPosition
) {
  const first = input.layer.features[input.rows[0]]?.geometry;
  const firstPosition =
    first?.type === 'Polygon'
      ? first.coordinates[0]?.[0]
      : first?.type === 'MultiPolygon'
        ? first.coordinates[0]?.[0]?.[0]
        : undefined;
  const origin: Coordinate = localOrigin ?? [firstPosition?.[0] ?? 0, firstPosition?.[1] ?? 0];
  const pack = createPositionPacker(origin, originals);
  const features = input.rows.map(row => {
    const feature = input.layer.features[row];
    const {geometry} = feature;
    function packRing(ring: number[][]) {
      return ring.map((position, index) => {
        const packed = pack(position);
        onPosition?.(row, position, packed, ring[index - 1]);
        return packed;
      });
    }
    if (geometry.type === 'Polygon') {
      return {
        ...feature,
        geometry: {
          ...geometry,
          coordinates: geometry.coordinates.map(packRing)
        }
      };
    }
    if (geometry.type === 'MultiPolygon') {
      return {
        ...feature,
        geometry: {
          ...geometry,
          coordinates: geometry.coordinates.map(polygon => polygon.map(packRing))
        }
      };
    }
    throw new Error('Choose only polygon or multipolygon features.');
  });
  return {...packMapPolygons(features), origin};
}

/** Offsets are in vertices and line parts, with terminal entries for both. */
export function packLineVertices(
  input: ToolInput,
  localOrigin?: Coordinate,
  originals?: OriginalPositions,
  onPosition?: PackPosition
) {
  const first = input.layer.features[input.rows[0]]?.geometry;
  const firstPosition =
    first?.type === 'LineString'
      ? first.coordinates[0]
      : first?.type === 'MultiLineString'
        ? first.coordinates[0]?.[0]
        : undefined;
  const origin: Coordinate = localOrigin ?? [firstPosition?.[0] ?? 0, firstPosition?.[1] ?? 0];
  const pack = createPositionPacker(origin, originals);
  const vertices: number[] = [];
  const lineOffsets = [0];
  const featureOffsets = [0];
  for (const row of input.rows) {
    const {geometry} = input.layer.features[row];
    if (geometry.type !== 'LineString' && geometry.type !== 'MultiLineString')
      throw new Error('Choose only line or multiline features.');
    const lines = geometry.type === 'LineString' ? [geometry.coordinates] : geometry.coordinates;
    for (const line of lines) {
      for (const [index, vertex] of line.entries()) {
        const packed = pack(vertex);
        vertices.push(...packed);
        onPosition?.(row, vertex, packed, line[index - 1]);
      }
      lineOffsets.push(vertices.length / 2);
    }
    featureOffsets.push(lineOffsets.length - 1);
  }
  return {
    vertices: new Float32Array(vertices),
    lineOffsets: new Uint32Array(lineOffsets),
    featureOffsets: new Uint32Array(featureOffsets),
    origin
  };
}

/** North-west origin and positive spacing in degrees. Raster cell-to-row indices retain their masks. */
export function packRegularGrid(input: ToolInput): RasterGrid;
export function packRegularGrid(
  grid: PointGrid
): Pick<RasterGrid, 'origin' | 'spacing' | 'width' | 'height'>;
export function packRegularGrid(gridOrInput: PointGrid | ToolInput) {
  if (!('bounds' in gridOrInput)) return getGrid(gridOrInput);
  const {
    bounds: [west, south, east, north],
    width,
    height
  } = gridOrInput;
  return {
    origin: [west, north] as Coordinate,
    spacing: [(east - west) / width, (north - south) / height] as Coordinate,
    width,
    height
  };
}

type ReadableBuffer = Pick<Buffer, 'readAsync'>;

async function readWords(buffer: ReadableBuffer, signal: AbortSignal, count?: number) {
  signal.throwIfAborted();
  if (count === 0) return new Uint8Array();
  let bytes: Uint8Array;
  try {
    bytes = await buffer.readAsync(0, count === undefined ? undefined : count * 4);
  } finally {
    signal.throwIfAborted();
  }
  if (bytes.byteLength % 4 || (count !== undefined && bytes.byteLength !== count * 4))
    throw new Error('Unexpected GPU readback length.');
  return bytes.byteOffset % 4 ? new Uint8Array(bytes) : bytes;
}

export async function readFloat32Buffer(
  buffer: ReadableBuffer,
  signal: AbortSignal,
  count?: number
) {
  const bytes = await readWords(buffer, signal, count);
  return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
}

export async function readUint32Buffer(
  buffer: ReadableBuffer,
  signal: AbortSignal,
  count?: number
) {
  const bytes = await readWords(buffer, signal, count);
  return new Uint32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
}

/** Use with contributors that define zero as success. */
export function checkStatusWord(
  status: number | ArrayLike<number>,
  operation = 'WebGPU operation'
) {
  const word = typeof status === 'number' ? status : status[0];
  if (word !== 0) throw new Error(operation + ' failed with status ' + (word ?? 'missing') + '.');
}

export function isAtMostFloat32(value: number, limit: number) {
  return compareWithThreshold(value, '<=', limit);
}
