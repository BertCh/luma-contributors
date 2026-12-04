// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as arrow from 'apache-arrow';
import {validateMaximumCount, validateRequirement} from '@luma-contributors/analysis/analysis-core';
import {GPU_VECTOR_MAXIMUM_PICKABLE_ROWS} from '../../../gpu-layers/layers/gpu-vector-layer-utils';
import {
  GROUPED_POLYGON_FEATURE_ID_METADATA,
  iterateGroupedPolygonIds
} from './grouped-polygon-identity';

const ID = 'grouped-polygons';
// A ring has at least three input vertices. Closing it can add one vertex, so XYZ uses
// at most four scalar slots per input row within the signed Arrow List offset range.
const MAXIMUM_VERTEX_ROWS = Math.floor(0x7fffffff / 4);
export const GROUPED_POLYGON_GEOMETRY_COLUMN = 'geometry';
export const GROUPED_POLYGON_FEATURE_ID_COLUMN = 'featureId';

/** Explicit Arrow field names. Each order is ascending, with gaps allowed. */
export type GroupedPolygonColumns = {
  featureId: string;
  /** Optional polygon order within a feature. Omit for a single polygon per feature. */
  partOrder?: string;
  /** Ring order within a part. The first ring is the shell, and the rest are holes. */
  ringOrder: string;
  /** Unique vertex order within each ring. */
  vertexOrder: string;
  longitude: string;
  latitude: string;
  /** Per-vertex altitude in metres. Omit to use zero throughout. */
  altitude?: string;
};

export type AssembledKeplerGroupedPolygons = {
  /** One row per feature, with a UTF-8 featureId and native XYZ GeoArrow MultiPolygon geometry. */
  table: arrow.Table;
  /** The first input vertex row of each output feature, including across Arrow batches. */
  sourceFeatureRows: Uint32Array;
};

type Position = [number, number, number];
type Vertex = {order: number; sourceRow: number; position: Position};
type Ring = Vertex[];
type Part = Map<number, Ring>;
type Feature = {sourceRow: number; parts: Map<number, Part>};

/**
 * Assemble a vertex table before publication. Feature rows follow first appearance, even when
 * parts or rings span physical batches. ID values become exact text (including Int64/Uint64).
 * Coordinates stay in source precision and are interpreted as longitude/latitude degrees and
 * altitude metres. Any malformed input rejects the table before publication.
 */
export function assembleKeplerGroupedPolygons(
  source: arrow.Table,
  columns: GroupedPolygonColumns
): AssembledKeplerGroupedPolygons {
  const rowCount = source.numRows;
  validateMaximumCount(ID, 'source vertex rows', rowCount, MAXIMUM_VERTEX_ROWS);
  const featureIds = getColumn(source, 'featureId', columns.featureId);
  const featureIdType = arrow.DataType.isDictionary(featureIds.type)
    ? featureIds.type.dictionary
    : featureIds.type;
  validateRequirement(
    ID,
    arrow.DataType.isUtf8(featureIdType) ||
      arrow.DataType.isLargeUtf8(featureIdType) ||
      arrow.DataType.isInt(featureIdType) ||
      arrow.DataType.isFloat(featureIdType),
    'featureId must use a text or numeric Arrow column, optionally dictionary encoded'
  );
  const partOrders =
    columns.partOrder === undefined
      ? undefined
      : getNumericColumn(source, 'partOrder', columns.partOrder);
  const ringOrders = getNumericColumn(source, 'ringOrder', columns.ringOrder);
  const vertexOrders = getNumericColumn(source, 'vertexOrder', columns.vertexOrder);
  const longitudes = getNumericColumn(source, 'longitude', columns.longitude);
  const latitudes = getNumericColumn(source, 'latitude', columns.latitude);
  const altitudes =
    columns.altitude === undefined
      ? undefined
      : getNumericColumn(source, 'altitude', columns.altitude);

  const features = new Map<string, Feature>();
  let sourceRow = 0;
  for (const featureId of iterateGroupedPolygonIds(featureIds)) {
    validateRequirement(
      ID,
      featureId !== null && featureId.length > 0,
      `featureId at row ${sourceRow} must be nonempty text or an exact integer ID`
    );
    const partOrder = partOrders ? readOrder(partOrders.get(sourceRow), 'partOrder', sourceRow) : 0;
    const ringOrder = readOrder(ringOrders.get(sourceRow), 'ringOrder', sourceRow);
    const vertexOrder = readOrder(vertexOrders.get(sourceRow), 'vertexOrder', sourceRow);
    const position: Position = [
      readCoordinate(longitudes.get(sourceRow), 'longitude', sourceRow),
      readCoordinate(latitudes.get(sourceRow), 'latitude', sourceRow),
      altitudes ? readCoordinate(altitudes.get(sourceRow), 'altitude', sourceRow) : 0
    ];
    let feature = features.get(featureId);
    if (!feature) {
      validateMaximumCount(
        ID,
        'feature count',
        features.size + 1,
        GPU_VECTOR_MAXIMUM_PICKABLE_ROWS
      );
      feature = {sourceRow, parts: new Map()};
      features.set(featureId, feature);
    }
    let part = feature.parts.get(partOrder);
    if (!part) {
      part = new Map();
      feature.parts.set(partOrder, part);
    }
    let ring = part.get(ringOrder);
    if (!ring) {
      ring = [];
      part.set(ringOrder, ring);
    }
    ring.push({order: vertexOrder, sourceRow, position});
    sourceRow++;
  }

  const coordinates = Array.from(features.values(), feature =>
    sortByOrder(feature.parts).map(part => sortByOrder(part).map(assembleRing))
  );
  const coordinateType = new arrow.FixedSizeList(
    3,
    new arrow.Field('xyz', new arrow.Float64(), false)
  );
  const ringType = new arrow.List(new arrow.Field('vertices', coordinateType, false));
  const partType = new arrow.List(new arrow.Field('rings', ringType, false));
  const geometryType = new arrow.List(new arrow.Field('polygons', partType, false));
  const idType = new arrow.Utf8();
  const schema = new arrow.Schema([
    new arrow.Field(GROUPED_POLYGON_FEATURE_ID_COLUMN, idType, false),
    new arrow.Field(
      GROUPED_POLYGON_GEOMETRY_COLUMN,
      geometryType,
      false,
      new Map([
        ['ARROW:extension:name', 'geoarrow.multipolygon'],
        [GROUPED_POLYGON_FEATURE_ID_METADATA, GROUPED_POLYGON_FEATURE_ID_COLUMN]
      ])
    )
  ]);
  const featureIdVector = arrow.vectorFromArray([...features.keys()], idType);
  const geometryVector = arrow.vectorFromArray(coordinates, geometryType);
  const batch = new arrow.RecordBatch(
    schema,
    arrow.makeData({
      type: new arrow.Struct(schema.fields),
      length: features.size,
      nullCount: 0,
      children: [featureIdVector.data[0], geometryVector.data[0]]
    })
  );
  return {
    table: new arrow.Table(batch),
    sourceFeatureRows: Uint32Array.from(features.values(), feature => feature.sourceRow)
  };
}

function getColumn(source: arrow.Table, role: keyof GroupedPolygonColumns, name: string) {
  const column = name ? source.getChild(name) : null;
  validateRequirement(
    ID,
    column !== null && source.schema.fields.filter(field => field.name === name).length === 1,
    `${role} must name one Arrow source column`
  );
  return column;
}

function getNumericColumn(
  source: arrow.Table,
  role: Exclude<keyof GroupedPolygonColumns, 'featureId'>,
  name: string
): arrow.Vector {
  const column = getColumn(source, role, name);
  const type = arrow.DataType.isDictionary(column.type) ? column.type.dictionary : column.type;
  validateRequirement(
    ID,
    arrow.DataType.isInt(type) || arrow.DataType.isFloat(type),
    `${role} must use an integer or floating-point Arrow column, optionally dictionary encoded`
  );
  return column;
}

function readNumber(value: unknown): number {
  if (typeof value === 'number') return value;
  if (typeof value === 'bigint') {
    const numericValue = Number(value);
    if (Number.isSafeInteger(numericValue)) return numericValue;
  }
  return NaN;
}

function readOrder(value: unknown, role: 'partOrder' | 'ringOrder' | 'vertexOrder', row: number) {
  const order = readNumber(value);
  validateRequirement(
    ID,
    Number.isSafeInteger(order) && order >= 0,
    `${role} at row ${row} must be a nonnegative safe integer`
  );
  return order;
}

function readCoordinate(
  value: unknown,
  role: 'longitude' | 'latitude' | 'altitude',
  row: number
): number {
  const coordinate = readNumber(value);
  validateRequirement(
    ID,
    Number.isFinite(Math.fround(coordinate)),
    `${role} at row ${row} must be a finite numeric coordinate in Float32 range`
  );
  return coordinate;
}

function sortByOrder<Value>(values: ReadonlyMap<number, Value>): Value[] {
  return [...values.entries()].sort(([left], [right]) => left - right).map(([, value]) => value);
}

function assembleRing(ring: Ring): Position[] {
  ring.sort((left, right) => left.order - right.order);
  const positions = ring.map(({order, sourceRow, position}, index) => {
    validateRequirement(
      ID,
      index === 0 || ring[index - 1].order !== order,
      `vertexOrder at row ${sourceRow} must be unique within its ring`
    );
    return position;
  });
  const first = positions[0];
  const second = positions.find(position => !sameHorizontalPosition(first, position));
  validateRequirement(
    ID,
    second !== undefined &&
      positions.some(
        position =>
          !sameHorizontalPosition(first, position) && !sameHorizontalPosition(second, position)
      ),
    `ringOrder at row ${ring[0].sourceRow} must identify a ring with at least three distinct XY vertices`
  );
  const last = positions[positions.length - 1];
  if (!sameHorizontalPosition(first, last) || first[2] !== last[2]) positions.push(first);
  return positions;
}

function sameHorizontalPosition(left: Position, right: Position): boolean {
  return left[0] === right[0] && left[1] === right[1];
}
