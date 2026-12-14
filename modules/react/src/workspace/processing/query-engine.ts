// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {type AggregateFunction, type ArrowTableFunction} from '@math.gl/sql/arrow';
import {
  ABS,
  ROUND,
  SQRT,
  LN,
  LOG10,
  MOD,
  POWER,
  FLOOR,
  CEILING,
  SIN,
  COS,
  TRUNC
} from '@math.gl/sql/math-functions';
import {queryArrowSQL} from '@math.gl/sql/query';
import {Bool, Field, Float64, Table, Utf8, vectorFromArray, type Vector} from 'apache-arrow';
import {booleanPointInPolygon} from '@turf/boolean-point-in-polygon';
import KDBush from 'kdbush';
import {
  getFeatureBounds,
  getFeatureCenter,
  measureFeature,
  type MapFeature
} from '../../map/features';
import {measureDistance} from '../../map/projection';
import {boxRing, selectMapRows} from '../../map/selection';
import type {MapDataset} from '../session';

import {
  type ProjectedQueryRequest,
  type QueryRequest,
  projectQueryRequest,
  readQueryNumber,
  FIELD_THRESHOLD,
  MEMBERS,
  ROW
} from './query-schema';

function inputTable({rows, features, fields}: ProjectedQueryRequest) {
  const columns: Record<string, Vector> = Object.create(null);
  columns[ROW] = vectorFromArray(Array.from(rows), new Float64());
  for (const {key, name, type, allMissing} of fields) {
    const cells = features.map(({properties}) =>
      !allMissing && Object.hasOwn(properties, key) ? properties[key] : null
    );
    switch (type) {
      case 'Number':
        columns[name] = vectorFromArray(cells.map(readQueryNumber), new Float64());
        break;
      case 'Boolean':
        columns[name] = vectorFromArray(
          cells.map(value => (typeof value === 'boolean' ? value : null)),
          new Bool()
        );
        break;
      case 'Text':
        columns[name] = vectorFromArray(
          cells.map(value => {
            if (value == null || (typeof value === 'number' && !Number.isFinite(value)))
              return null;
            return typeof value === 'object' ? JSON.stringify(value) : String(value);
          }),
          new Utf8()
        );
        break;
    }
  }
  return new Table(columns);
}

// Keep group membership through HAVING, ordering and limits. Each original geometry in
// a retained group carries the same aggregate, while the table has one row per group.
const members: AggregateFunction = {
  kind: 'aggregate',
  name: 'LUMA_MEMBERS',
  argumentCount: 1,
  bind() {
    return {
      outputField: new Field(MEMBERS, new Utf8(), false),
      createAccumulator() {
        const indices: number[] = [];
        return {
          update([column], {length}) {
            for (let index = 0; index < length; index++) indices.push(column.get(index));
          },
          finalize() {
            return indices.join(',');
          }
        };
      }
    };
  }
};

/** Spatial functions use the geographic map's longitude/latitude conventions. */
function getZoneMembers({features, rows, zones}: ProjectedQueryRequest) {
  if (!zones) throw new Error('Choose a polygon layer for IN_ZONE.');
  const points = new KDBush(rows.length, 64, Float64Array);
  const positions = features.map(getFeatureCenter);
  for (const [longitude, latitude] of positions) points.add(longitude, latitude);
  points.finish();
  const matches = new Set<number>();
  for (const geometry of zones.geometries) {
    if (geometry.type !== 'Polygon' && geometry.type !== 'MultiPolygon')
      throw new Error('IN_ZONE requires a polygon layer.');
    const polygon = {type: geometry.type, coordinates: geometry.coordinates} as typeof geometry;
    const bounds = getFeatureBounds([{type: 'Feature', properties: {}, geometry: polygon}]);
    for (const index of points.range(...bounds)) {
      if (!matches.has(rows[index]) && booleanPointInPolygon(positions[index], polygon))
        matches.add(rows[index]);
    }
  }
  return matches;
}

function checkLocation(longitude: number, latitude: number) {
  if (Math.abs(longitude) > 180 || Math.abs(latitude) > 90)
    throw new Error('Use longitude from −180 to 180 and latitude from −90 to 90.');
}

function getSpatialFunctions(
  request: ProjectedQueryRequest,
  featuresByRow: ReadonlyMap<number, MapFeature>
) {
  let zoneMembers: Set<number> | undefined;
  const distance = (feature: MapFeature, longitude: number, latitude: number) => {
    checkLocation(longitude, latitude);
    return measureDistance([getFeatureCenter(feature), [longitude, latitude]]);
  };
  function declare(
    name: string,
    count: number,
    type: Float64 | Bool,
    compute: (feature: MapFeature, ...values: number[]) => number | boolean | null
  ): ArrowTableFunction {
    return {
      name,
      prototypes: [
        {
          arguments: Array.from(
            {length: count},
            (_, index) => new Field('value' + index, new Float64(), true)
          ),
          result: new Field(name.toLowerCase(), type, true),
          evaluate(columns, {length, activeRows}) {
            const results = Array.from({length}, (_, index) => {
              if (!activeRows[index]) return null;
              const values = columns.map(column => column.get(index));
              if (values.some(value => value === null)) return null;
              const [row, ...parameters] = values;
              const feature = featuresByRow.get(row);
              if (!feature) throw new Error('Use _row as the geometry input to ' + name + '.');
              return compute(feature, row, ...parameters);
            });
            return vectorFromArray(results, type);
          }
        }
      ]
    };
  }
  return [
    declare('LON', 1, new Float64(), feature => getFeatureCenter(feature)[0]),
    declare('LAT', 1, new Float64(), feature => getFeatureCenter(feature)[1]),
    declare('AREA_M2', 1, new Float64(), feature => measureFeature(feature).areaSquareMeters),
    declare('LENGTH_M', 1, new Float64(), feature => measureFeature(feature).lengthMeters),
    declare('DISTANCE_M', 3, new Float64(), (feature, row, longitude, latitude) =>
      distance(feature, longitude, latitude)
    ),
    declare('WITHIN_RADIUS', 4, new Bool(), (feature, row, longitude, latitude, meters) => {
      if (meters < 0) throw new Error('Use a nonnegative radius in meters.');
      return distance(feature, longitude, latitude) <= meters;
    }),
    declare('IN_ZONE', 1, new Bool(), (feature, row) => {
      zoneMembers ??= getZoneMembers(request);
      return zoneMembers.has(row);
    }),
    declare('INTERSECTS_BOX', 5, new Bool(), (feature, row, west, south, east, north) => {
      checkLocation(west, south);
      checkLocation(east, north);
      if (east <= west || north <= south)
        throw new Error(
          'Supply west, south, east and north in that order. Split boxes crossing 180°.'
        );
      return (
        selectMapRows(
          [feature],
          boxRing([west, south], [east, north]),
          value => [value[0], value[1]],
          'intersects'
        ).length > 0
      );
    })
  ];
}

function toCell(value: unknown) {
  if (typeof value === 'bigint' && Number.isSafeInteger(Number(value))) return Number(value);
  if (typeof value === 'number') return Number.isFinite(value) ? value : null;
  if (typeof value === 'boolean') return value;
  return value == null ? null : String(value);
}

function getThresholdFunction({rows, thresholds}: ProjectedQueryRequest): ArrowTableFunction {
  const rowOffsets = new Map(rows.map((row, offset) => [row, offset]));
  const float64 = new Float64();
  return {
    name: FIELD_THRESHOLD,
    prototypes: [
      {
        arguments: [
          new Field('row', float64, true),
          new Field('field', new Utf8(), true),
          new Field('threshold', float64, true)
        ],
        result: new Field('field_threshold', float64, true),
        evaluate([rowColumn, fieldColumn, limitColumn], {length, activeRows}) {
          const values = Array.from({length}, (_, index) => {
            if (!activeRows[index]) return null;
            const offset = rowOffsets.get(rowColumn.get(index));
            const field = fieldColumn.get(index);
            const limit = limitColumn.get(index);
            if (offset === undefined || field == null || limit == null) return null;
            return thresholds.get(field)?.get(limit)?.[offset] ?? null;
          });
          return vectorFromArray(values, float64);
        }
      }
    ]
  };
}

export function runQuery(request: QueryRequest): MapDataset {
  return runProjectedQuery(projectQueryRequest(request));
}

export function runProjectedQuery(request: ProjectedQueryRequest): MapDataset {
  const {sourceName, tableName, rows, query, zones, grouped, wildcard, sql} = request;
  const featuresByRow = new Map(rows.map((row, index) => [row, request.features[index]]));
  const result = queryArrowSQL(sql, new Map([[tableName, inputTable(request)]]), {
    functions: [
      members,
      ABS,
      ROUND,
      SQRT,
      LN,
      LOG10,
      MOD,
      POWER,
      FLOOR,
      CEILING,
      SIN,
      COS,
      TRUNC,
      ...(request.thresholds.size ? [getThresholdFunction(request)] : []),
      ...getSpatialFunctions(request, featuresByRow)
    ]
  });
  const ids = result.getChild(wildcard ? ROW : MEMBERS);
  if (!ids) throw new Error('The query must retain map row identities.');
  const features: MapFeature[] = [];
  const table: Record<string, string | number | null>[] = [];
  const columns = result.schema.fields.flatMap((field, index) =>
    field.name === MEMBERS ? [] : [{name: field.name, values: result.getChildAt(index)!}]
  );
  for (let index = 0; index < result.numRows; index++) {
    const id = ids.get(index);
    const indices = grouped ? (id === '' ? [] : String(id).split(',').map(Number)) : [Number(id)];
    const properties = wildcard
      ? {}
      : Object.fromEntries(columns.map(column => [column.name, toCell(column.values.get(index))]));
    // Workspace report cells support text, numbers and null. Map attributes also support booleans.
    if (grouped)
      table.push(
        Object.fromEntries(
          Object.entries(properties).map(([key, value]) => [
            key,
            typeof value === 'boolean' ? String(value) : value
          ])
        )
      );
    for (const row of indices) {
      const original = featuresByRow.get(row);
      if (!original) throw new Error('Unexpected geometry index in query output.');
      featuresByRow.delete(row);
      features.push(wildcard ? original : {...original, properties});
    }
  }
  if (!features.length) throw new Error('No matching geometries. Try widening the filter.');
  return {
    name: 'Query · ' + sourceName,
    source: sourceName + (zones ? ' · Zones from ' + zones.name : '') + ' · ' + query,
    features,
    ...(wildcard ? {} : {style: {palette: 'Ocean'}}),
    ...(grouped ? {table} : {}),
    summary: [
      {label: 'Engine', value: 'CPU'},
      {label: 'Input features', value: rows.length},
      {label: 'Output features', value: features.length},
      ...(grouped ? [{label: 'Groups', value: table.length}] : []),
      ...request.summary
    ]
  };
}
