// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {useMemo, useState} from 'react';
import type * as arrow from 'apache-arrow';
import {
  assembleKeplerGroupedPolygons,
  GROUPED_POLYGON_FEATURE_ID_COLUMN,
  GROUPED_POLYGON_GEOMETRY_COLUMN,
  type GroupedPolygonColumns
} from './geometry-preparation/grouped-polygons/index';
import {SourcePreviewPanel, type SourcePreviewPanelProps} from './source-preview-panel';

const POLYGON_ROLES = [
  ['featureId', 'Feature ID', 'Choose a column'],
  ['partOrder', 'Polygon part order', 'Single part'],
  ['ringOrder', 'Ring order', 'Choose a column'],
  ['vertexOrder', 'Vertex order', 'Choose a column'],
  ['longitude', 'Vertex longitude', 'Choose a column'],
  ['latitude', 'Vertex latitude', 'Choose a column'],
  ['altitude', 'Vertex altitude (metres)', 'Zero altitude']
] as const;

export function GroupedPolygonSourcePanel({
  source,
  readCsvTextColumn,
  label,
  onPublish
}: Pick<SourcePreviewPanelProps, 'source' | 'label' | 'onPublish'> & {
  readCsvTextColumn?(name: string): arrow.Vector<arrow.Utf8> | null;
}) {
  const [columns, setColumns] = useState<Partial<GroupedPolygonColumns>>({});
  const assembled = useMemo(() => {
    const {featureId, partOrder, ringOrder, vertexOrder, longitude, latitude, altitude} = columns;
    if (!featureId || !ringOrder || !vertexOrder || !longitude || !latitude) return undefined;
    try {
      const featureIds = readCsvTextColumn?.(featureId);
      const vertices = featureIds ? source.setChild(featureId, featureIds) : source;
      return assembleKeplerGroupedPolygons(vertices, {
        featureId,
        partOrder,
        ringOrder,
        vertexOrder,
        longitude,
        latitude,
        altitude
      });
    } catch (failure) {
      return {error: failure instanceof Error ? failure.message : String(failure)};
    }
  }, [source, columns, readCsvTextColumn]);
  return (
    <details>
      <summary>Assemble polygons from vertex rows</summary>
      <p>
        Rows with the same feature ID form one feature. The lowest ring order in each polygon part
        is its outer boundary. Higher ring orders are holes. Vertex order must be unique within
        each ring.
      </p>
      {POLYGON_ROLES.map(([role, title, fallback]) => (
        <label key={role}>
          {title}
          <select
            value={columns[role] ?? ''}
            onChange={event => setColumns({...columns, [role]: event.target.value || undefined})}
          >
            <option value="">{fallback}</option>
            {source.schema.fields.map(field => (
              <option key={field.name} value={field.name}>
                {field.name}
              </option>
            ))}
          </select>
        </label>
      ))}
      {assembled &&
        ('error' in assembled ? (
          <p role="alert">{assembled.error}</p>
        ) : assembled.table.numRows === 0 ? (
          <p role="status">The source has no polygon vertices.</p>
        ) : (
          <SourcePreviewPanel
            source={assembled.table}
            label={label}
            sourceOnlyColumns={[
              GROUPED_POLYGON_GEOMETRY_COLUMN,
              GROUPED_POLYGON_FEATURE_ID_COLUMN
            ]}
            onPublish={onPublish}
          />
        ))}
    </details>
  );
}
