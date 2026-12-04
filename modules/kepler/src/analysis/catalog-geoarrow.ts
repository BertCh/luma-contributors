// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '@luma-contributors/analysis/analysis-core';
import {
  prepareGeoArrowGeometryPort,
  type GeoArrowHostGeometryPort
} from '@luma-contributors/analysis/geospatial-analysis';
import {
  GeoArrowBuilder,
  inferGeoArrowCoordinateLayoutFromArrowType,
  inferGeoArrowDimensionFromArrowType,
  makeArrowVectorFromGeoArrowColumn,
  type GeoArrowColumn,
  type GeoArrowGeometryValue
} from '@math.gl/core/arrow';
import {Field, Schema, Table} from 'apache-arrow';
import type {CatalogPosition} from './catalog-geojson';

type CatalogGeoArrowEncoding =
  | 'geoarrow.multipoint'
  | 'geoarrow.multilinestring'
  | 'geoarrow.multipolygon';

/** Encodes one row family of GeoJSON-like coordinates into a Float32 interleaved XY GeoArrow column. */
export function makeGeoArrowColumnFromCatalogGeometries(
  geometries: readonly GeoArrowGeometryValue[],
  encoding: CatalogGeoArrowEncoding
): GeoArrowColumn {
  return GeoArrowBuilder.build(geometries, {
    encoding,
    dimension: 'xy',
    coordinateLayout: 'interleaved',
    coordinateType: 'float32',
    offsetType: 'int32'
  });
}

/** Bridges legacy descriptor columns to the shared table-to-port adapter. */
function prepareColumn(
  column: GeoArrowColumn,
  encoding: CatalogGeoArrowEncoding
): GeoArrowHostGeometryPort {
  const id = `catalog-${encoding}`;
  validateRequirement(
    id,
    column.encoding === encoding,
    `encoding must be ${encoding}; received ${column.encoding}`
  );
  validateRequirement(
    id,
    column.dimension === 'xy',
    `dimension must be xy; received ${column.dimension}`
  );
  const metadataEdges = column.metadata?.['edges'];
  for (const edges of [column.edges, metadataEdges])
    validateRequirement(
      id,
      edges === undefined || edges === 'planar' || edges === 'spherical',
      `edges must be planar or spherical; received ${String(edges)}`
    );
  validateRequirement(
    id,
    column.edges === undefined || metadataEdges === undefined || column.edges === metadataEdges,
    `edges declarations conflict: received ${column.edges} and metadata.edges ${String(metadataEdges)}`
  );
  const edges = column.edges ?? metadataEdges;
  validateRequirement(
    id,
    edges !== 'spherical',
    'spherical edges require projection before preparing planar geometry'
  );
  // Arrow cannot build a vector without a physical chunk. There are no rows or vertices
  // to pack in this case, but every offset level still has its terminal zero.
  if (!column.chunks.length) {
    const empty = {positions: new Float32Array(0), featureOffsets: Uint32Array.of(0)};
    if (encoding === 'geoarrow.multipoint') return {kind: 'points', ...empty};
    if (encoding === 'geoarrow.multilinestring')
      return {kind: 'lines', ...empty, lineOffsets: Uint32Array.of(0)};
    return {
      kind: 'polygons',
      ...empty,
      polygonOffsets: Uint32Array.of(0),
      ringOffsets: Uint32Array.of(0)
    };
  }

  const vector = makeArrowVectorFromGeoArrowColumn(column);
  // Arrow derives the vector type from its first chunk. Validate each physical chunk
  // before the table supplies one field type for all batches.
  for (const [chunkIndex, chunk] of vector.data.entries()) {
    let dimension: string | undefined;
    try {
      dimension = inferGeoArrowDimensionFromArrowType(chunk.type);
    } catch (error) {
      const reason = error instanceof Error ? error.message : String(error);
      validateRequirement(
        id,
        false,
        `geometry chunk ${chunkIndex} must use physical XY coordinates: ${reason}`
      );
    }
    validateRequirement(
      id,
      dimension === 'xy',
      `geometry chunk ${chunkIndex} must use physical XY coordinates; received ${dimension}`
    );
    validateRequirement(
      id,
      column.coordinateLayout === undefined ||
        column.coordinateLayout === inferGeoArrowCoordinateLayoutFromArrowType(chunk.type),
      `coordinateLayout must match the Arrow physical type in geometry chunk ${chunkIndex}`
    );
  }
  const schema = new Schema([
    new Field('geometry', vector.type, true, new Map([['ARROW:extension:name', encoding]]))
  ]);
  const table = vector.length ? new Table(schema, {geometry: vector}) : new Table(schema);
  // The catalog has already resolved context and any projection. These readers use the
  // supplied XY frame as-is and retain the legacy default of refusing float64 rounding.
  const {geometry} = prepareGeoArrowGeometryPort(table, {
    geometryColumn: 'geometry',
    precision: 'reject-loss'
  });
  return geometry;
}

/** Packed arrays of a `geoarrow.multipolygon` column: feature, polygon and ring offsets. */
export function readGeoArrowMultiPolygon(column: GeoArrowColumn): {
  positions: Float32Array;
  featureOffsets: Uint32Array;
  polygonOffsets: Uint32Array;
  ringOffsets: Uint32Array;
} {
  const geometry = prepareColumn(column, 'geoarrow.multipolygon');
  if (geometry.kind !== 'polygons')
    throw new Error('MultiPolygon preparation requires feature, polygon and ring offsets');
  return {
    positions: geometry.positions,
    featureOffsets: geometry.featureOffsets,
    polygonOffsets: geometry.polygonOffsets,
    ringOffsets: geometry.ringOffsets
  };
}

/** Packed arrays of a `geoarrow.multilinestring` column: feature and line offsets. */
export function readGeoArrowMultiLineString(column: GeoArrowColumn): {
  positions: Float32Array;
  featureOffsets: Uint32Array;
  lineOffsets: Uint32Array;
} {
  const geometry = prepareColumn(column, 'geoarrow.multilinestring');
  if (geometry.kind !== 'lines' || !geometry.featureOffsets)
    throw new Error('MultiLineString preparation requires feature and line offsets');
  return {
    positions: geometry.positions,
    featureOffsets: geometry.featureOffsets,
    lineOffsets: geometry.lineOffsets
  };
}

/** Packed arrays of every chunk of a `geoarrow.multipoint` column in source row order. */
export function readGeoArrowMultiPoint(column: GeoArrowColumn): {
  positions: Float32Array;
  featureOffsets: Uint32Array;
} {
  const geometry = prepareColumn(column, 'geoarrow.multipoint');
  if (geometry.kind !== 'points' || !geometry.featureOffsets)
    throw new Error('MultiPoint preparation requires feature offsets');
  const {positions, featureOffsets} = geometry;
  if (!positions.includes(Number.NaN)) return {positions, featureOffsets};

  // GeoArrow ports retain empty point members as NaN pairs for round trips. The catalog
  // reader has historically omitted those members while keeping the parent feature rows.
  let vertex = 0;
  let keptCount = 0;
  for (let feature = 1; feature < featureOffsets.length; feature++) {
    const end = featureOffsets[feature];
    for (; vertex < end; vertex++) {
      const positionX = positions[vertex * 2];
      const positionY = positions[vertex * 2 + 1];
      if (Number.isNaN(positionX) && Number.isNaN(positionY)) continue;
      positions[keptCount * 2] = positionX;
      positions[keptCount * 2 + 1] = positionY;
      keptCount++;
    }
    featureOffsets[feature] = keptCount;
  }
  return {positions: positions.slice(0, keptCount * 2), featureOffsets};
}

/** Applies the optional projection and keeps the XY pair of a position. */
export function projectCatalogPosition(
  position: CatalogPosition,
  project?: (position: CatalogPosition) => [number, number]
): [number, number] {
  const [x, y] = project ? project(position) : position;
  if (!Number.isFinite(Math.fround(x)) || !Number.isFinite(Math.fround(y))) {
    throw new Error(
      'Geometry input coordinates must be finite after projection and float32 conversion; correct the source coordinates before retrying'
    );
  }
  return [x, y];
}
