// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '@luma-contributors/analysis/analysis-core';
import type {GPUComputationRecord} from '@luma-contributors/analysis/computation-record';
import {
  exportGeoArrowResult,
  type GeoArrowResultExportOptions
} from '@luma-contributors/analysis/geospatial-analysis';
import {
  materializeGPURasterMaskPolygonsGeoArrow,
  type GPURasterMaskPolygonsReadback,
  type GPURasterMaskPolygonsStatus
} from '@luma-contributors/analysis/raster-analysis';
import * as arrow from 'apache-arrow';
import {CHANGE_JOURNEY_ID} from './change-journey-input';

export const CHANGE_JOURNEY_ZONE_METADATA_KEY = 'luma-contributors:change-journey-zones';
export const CHANGE_JOURNEY_POLYGON_STATUS_FIELDS = [
  'count',
  'requiredCount',
  'ringCount',
  'requiredRingCount',
  'vertexCount',
  'requiredVertexCount',
  'overflow',
  'complete'
] as const satisfies readonly (keyof GPURasterMaskPolygonsStatus)[];

export type ChangeJourneyGeometryStatus = Record<
  (typeof CHANGE_JOURNEY_POLYGON_STATUS_FIELDS)[number],
  number
>;

export type ChangeJourneyZone = {
  id: string;
  cellCount: number;
  monitoredCellCount: number;
  changedCellCount: number;
  /** Area in square coordinate units, computed on the analysis grid. */
  changedArea: number;
};

export type ChangeJourneyObject = {
  /** Stable minimum occupied cell row plus one on this grid. */
  id: number;
  sourceFeatureRow: number;
  cellCount: number;
  area: number;
  firstBreakDate: string;
  lastBreakDate: string;
};

export type ChangeJourneyExportOptions = Pick<
  GeoArrowResultExportOptions,
  'format' | 'geoParquetCRS'
>;

export async function exportChangeJourney(
  geometry: GPURasterMaskPolygonsReadback & {
    polygonClassValue: Uint32Array;
    sourceFeatureRows: Uint32Array;
  },
  source: {
    labels: Uint32Array;
    cellSummary: Uint32Array;
    dates: readonly string[];
    cellArea: number;
    localOrigin: readonly [number, number];
    authority: string;
  },
  metadata: {
    zones: readonly ChangeJourneyZone[];
    status: ChangeJourneyGeometryStatus;
    monitoring: {unresolvedCount: number};
    sourceDatasetIds: readonly string[];
    record: GPUComputationRecord;
  },
  options: ChangeJourneyExportOptions
) {
  const {labels, cellSummary, dates, cellArea, localOrigin, authority} = source;
  const objectsById = new Map<number, {count: number; firstSlice: number; lastSlice: number}>();
  for (const [cell, label] of labels.entries()) {
    if (!label) continue;
    const slice = cellSummary[3 * cell];
    validateRequirement(
      CHANGE_JOURNEY_ID,
      slice < dates.length,
      'labelled cells must have an in-range break slice'
    );
    const entry = objectsById.get(label);
    if (entry) {
      entry.count++;
      entry.firstSlice = Math.min(entry.firstSlice, slice);
      entry.lastSlice = Math.max(entry.lastSlice, slice);
    } else {
      objectsById.set(label, {count: 1, firstSlice: slice, lastSlice: slice});
    }
  }
  const featureIds = geometry.polygonClassValue;
  validateRequirement(
    CHANGE_JOURNEY_ID,
    objectsById.size === geometry.count && new Set(featureIds).size === geometry.count,
    'complete polygons must cover every component exactly once'
  );
  const objects = Array.from(featureIds, (id, feature): ChangeJourneyObject => {
    const entry = objectsById.get(id);
    const sourceFeatureRow = geometry.sourceFeatureRows[feature];
    validateRequirement(
      CHANGE_JOURNEY_ID,
      entry !== undefined && sourceFeatureRow === id - 1,
      'each polygon class must resolve to its minimum-cell component label'
    );
    return {
      id,
      sourceFeatureRow,
      cellCount: entry.count,
      area: entry.count * cellArea,
      firstBreakDate: dates[entry.firstSlice],
      lastBreakDate: dates[entry.lastSlice]
    };
  });

  const original = materializeGPURasterMaskPolygonsGeoArrow(geometry, {localOrigin});
  const geometryField = original.schema.fields[0];
  const fieldMetadata = new Map(geometryField.metadata);
  fieldMetadata.set(
    'ARROW:extension:metadata',
    JSON.stringify({crs: authority, crs_type: 'authority_code'})
  );
  const attributes = [
    {name: 'objectId', vector: arrow.makeVector(Uint32Array.from(objects, object => object.id))},
    {
      name: 'sourceFeatureRow',
      vector: arrow.makeVector(Uint32Array.from(objects, object => object.sourceFeatureRow))
    },
    {
      name: 'cellCount',
      vector: arrow.makeVector(Uint32Array.from(objects, object => object.cellCount))
    },
    {name: 'area', vector: arrow.makeVector(Float64Array.from(objects, object => object.area))},
    {
      name: 'firstBreakDate',
      vector: arrow.vectorFromArray(
        objects.map(object => object.firstBreakDate),
        new arrow.Utf8()
      )
    },
    {
      name: 'lastBreakDate',
      vector: arrow.vectorFromArray(
        objects.map(object => object.lastBreakDate),
        new arrow.Utf8()
      )
    }
  ];
  const schema = new arrow.Schema(
    [
      geometryField.clone({metadata: fieldMetadata}),
      ...attributes.map(({name, vector}) => new arrow.Field(name, vector.type, false))
    ],
    new Map([
      [CHANGE_JOURNEY_ZONE_METADATA_KEY, JSON.stringify(metadata.zones)],
      ['luma-contributors:geometry-status', JSON.stringify(metadata.status)],
      ['luma-contributors:change-journey-monitoring-status', JSON.stringify(metadata.monitoring)]
    ])
  );
  const table =
    geometry.count === 0
      ? new arrow.Table(schema)
      : new arrow.Table(schema, [
          new arrow.RecordBatch(
            schema,
            arrow.makeData({
              type: new arrow.Struct(schema.fields),
              length: geometry.count,
              children: [
                original.batches[0].data.children[0],
                ...attributes.map(({vector}) => vector.data[0])
              ]
            })
          )
        ]);
  const file = await exportGeoArrowResult(table, {
    ...options,
    sourceDatasetIds: metadata.sourceDatasetIds,
    computationRecord: metadata.record
  });
  return {objects, table, file};
}
