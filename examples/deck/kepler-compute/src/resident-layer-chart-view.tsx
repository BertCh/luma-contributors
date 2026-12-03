// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import React, {useMemo} from 'react';
import {ChartRenderer} from '@kepler.gl/charts';
import type {LayerChartConfig} from '@kepler.gl/types';
import {
  readResidentLayerChart,
  type ResidentLayerChartDependencies,
  type ResidentLayerChartResult
} from './resident-layer-chart';
import type {ResidentTooltipReader} from './resident-tooltip';
import {useResidentPanelRequest} from './resident-panel-request';

/** Builds row-reading dependencies from the existing resident tooltip reader (bounded, revalidated). */
export function makeResidentLayerChartDependencies(
  datasetId: string,
  layerId: string,
  readTooltip: ResidentTooltipReader,
  findSiblingRows?: ResidentLayerChartDependencies['findSiblingRows']
): ResidentLayerChartDependencies {
  return {
    async readRows(rowIndexes, fieldNames) {
      const rows = new Map<number, Record<string, string | number | boolean | null>>();
      for (const row of rowIndexes) {
        const values = await readTooltip(datasetId, layerId, row, fieldNames);
        if (!values) return null;
        rows.set(row, values);
      }
      return rows;
    },
    findSiblingRows
  };
}

/** Native hover charts for a resident layer; the computation is the native one over bounded rows. */
export function ResidentLayerChart({
  chart,
  datasetId,
  hoveredRow,
  dependencies,
  revisionKey = '',
  getRevision = () => revisionKey,
  subscribe
}: {
  chart: LayerChartConfig;
  datasetId: string;
  hoveredRow: number;
  dependencies: ResidentLayerChartDependencies;
  revisionKey?: string;
  getRevision?: () => string;
  subscribe?: (listener: () => void) => () => void;
}): React.JSX.Element {
  const {response, viewAvailable} = useResidentPanelRequest<ResidentLayerChartResult | null>({
    source: dependencies,
    subscribe,
    getRevision,
    requestKey: JSON.stringify([datasetId, hoveredRow, chart]),
    read: () => readResidentLayerChart(datasetId, chart, hoveredRow, dependencies)
  });
  const result = viewAvailable && response?.error === undefined ? response?.value : null;
  return (
    <section aria-label={`Layer chart: ${chart.title}`} data-resident-layer-chart>
      <h4>{chart.title}</h4>
      {result === undefined ? (
        <p role="status">Reading hovered rows…</p>
      ) : result === null ? (
        <p role="status">The layer chart is stale; hover again.</p>
      ) : (
        <>
          <ChartRenderer data={result.view} />
          {result.notes.map(note => (
            <p key={note} role="status">
              {note}
            </p>
          ))}
        </>
      )}
    </section>
  );
}

/** All layer charts configured for the hovered resident layer, sharing one dependency object. */
export function ResidentLayerCharts({
  charts,
  datasetId,
  layerId,
  hoveredRow,
  readTooltip,
  revisionKey,
  getRevision,
  subscribe,
  findSiblingRows
}: {
  charts: readonly {type?: string; layerId?: string}[];
  datasetId: string;
  layerId: string;
  hoveredRow: number;
  readTooltip: ResidentTooltipReader;
  revisionKey?: string;
  getRevision?: () => string;
  subscribe?: (listener: () => void) => () => void;
  findSiblingRows?: ResidentLayerChartDependencies['findSiblingRows'];
}) {
  const layerCharts = charts.filter(
    chart => chart.type === 'layerChart' && chart.layerId === layerId
  ) as LayerChartConfig[];
  const dependencies = useMemo(
    () => makeResidentLayerChartDependencies(datasetId, layerId, readTooltip, findSiblingRows),
    [datasetId, layerId, readTooltip, findSiblingRows]
  );
  if (!layerCharts.length) return null;
  return (
    <>
      {layerCharts.map(chart => (
        <ResidentLayerChart
          key={chart.id}
          chart={chart}
          datasetId={datasetId}
          hoveredRow={hoveredRow}
          dependencies={dependencies}
          revisionKey={revisionKey}
          getRevision={getRevision}
          subscribe={subscribe}
        />
      ))}
    </>
  );
}
