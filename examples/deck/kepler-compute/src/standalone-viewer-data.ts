// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type * as arrow from 'apache-arrow';
import {
  getGroupedPolygonIdColumn,
  iterateGroupedPolygonIds,
  readGroupedPolygonId
} from './geometry-preparation/grouped-polygons/grouped-polygon-identity';
import type {ViewerColumnReaders} from './standalone-viewer-filters';
import {readGroupedPolygonFeature, type ViewerGroupedPolygon} from './standalone-viewer-polygon';

/** Cached column readers over one decoded Arrow table (CPU only, no GPU residency). */
export type ViewerDataset = ViewerColumnReaders & {
  datasetId: string;
  fieldNames: string[];
  readValue(fieldName: string, row: number): unknown;
  readGroupedPolygon(fieldName: string, row: number): ViewerGroupedPolygon | null;
};

export function createViewerDataset(datasetId: string, table: arrow.Table): ViewerDataset {
  const numbers = new Map<string, Float64Array | null>();
  const strings = new Map<string, (string | null)[] | null>();
  const groupedIdColumns = new Map<string, arrow.Vector>();
  const groupedPolygons = new Map<
    string,
    {
      geometry: arrow.Vector;
      featureIds: arrow.Vector;
      rows: Map<number, ViewerGroupedPolygon | null>;
    }
  >();
  for (const field of table.schema.fields) {
    const idColumn = getGroupedPolygonIdColumn(field);
    if (!idColumn) continue;
    const geometry = table.getChild(field.name);
    const featureIds = table.getChild(idColumn);
    if (geometry && featureIds) {
      groupedPolygons.set(field.name, {geometry, featureIds, rows: new Map()});
      groupedIdColumns.set(idColumn, featureIds);
    }
  }
  return {
    datasetId,
    rowCount: table.numRows,
    fieldNames: table.schema.fields.map(field => field.name),
    readNumbers(fieldName) {
      if (!numbers.has(fieldName)) {
        const vector = table.getChild(fieldName);
        if (!vector) numbers.set(fieldName, null);
        else {
          const values = new Float64Array(table.numRows);
          for (let row = 0; row < values.length; row++) {
            const value = vector.get(row) as unknown;
            // Arrow JS already normalises Timestamp and Date to epoch milliseconds.
            values[row] =
              value === null || value === undefined
                ? NaN
                : value instanceof Date
                  ? value.getTime()
                  : typeof value === 'boolean'
                    ? Number(value)
                    : Number(value);
          }
          numbers.set(fieldName, values);
        }
      }
      return numbers.get(fieldName)!;
    },
    readStrings(fieldName) {
      if (!strings.has(fieldName)) {
        const groupedId = groupedIdColumns.get(fieldName);
        const vector = groupedId ?? table.getChild(fieldName);
        if (groupedId) strings.set(fieldName, Array.from(iterateGroupedPolygonIds(groupedId)));
        else if (!vector) strings.set(fieldName, null);
        else {
          const values: (string | null)[] = new Array(table.numRows);
          for (let row = 0; row < values.length; row++) {
            const value: unknown = vector.get(row);
            values[row] = value === null || value === undefined ? null : String(value);
          }
          strings.set(fieldName, values);
        }
      }
      return strings.get(fieldName)!;
    },
    readValue(fieldName, row) {
      const groupedId = groupedIdColumns.get(fieldName);
      if (groupedId) return readGroupedPolygonId(groupedId, row);
      return table.getChild(fieldName)?.get(row);
    },
    readGroupedPolygon(fieldName, row) {
      const column = groupedPolygons.get(fieldName);
      if (!column) return null;
      if (!column.rows.has(row)) {
        column.rows.set(
          row,
          readGroupedPolygonFeature(column.geometry, column.featureIds, row)
        );
      }
      return column.rows.get(row) ?? null;
    }
  };
}
