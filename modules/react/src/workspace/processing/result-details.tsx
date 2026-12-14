// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

'use client';

import * as React from 'react';
import {summarizeDistribution, type DistributionSummary} from '../../statistics/descriptive';
import {MapIcon} from '../../map/toolbar';
import type {MapLayer, MapDataset} from '../session';
import {formatValue, getReportFields, getReportSummary} from './result-data';

export function download(name: string, data: string, type: string) {
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([data], {type}));
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

export function ResultStatistics({summary}: {summary: DistributionSummary}) {
  return (
    <dl className="result-statistics">
      <div>
        <dt>Valid</dt>
        <dd>{summary.count.toLocaleString()}</dd>
      </div>
      <div>
        <dt>Min</dt>
        <dd>{formatValue(summary.min)}</dd>
      </div>
      <div>
        <dt>Mean</dt>
        <dd>{formatValue(summary.mean)}</dd>
      </div>
      <div>
        <dt>Median</dt>
        <dd>{formatValue(summary.median)}</dd>
      </div>
      <div>
        <dt>Max</dt>
        <dd>{formatValue(summary.max)}</dd>
      </div>
    </dl>
  );
}

export function ResultDetails({dataset, layer}: {dataset: MapDataset; layer: MapLayer}) {
  const [pagination, setPagination] = React.useState({dataset, page: 0});
  const page = pagination.dataset === dataset ? pagination.page : 0;
  if (pagination.dataset !== dataset) setPagination({dataset, page: 0});
  const rows = dataset.table;
  const fields = getReportFields(rows);
  const measures = getReportSummary(dataset);
  const pageSize = 25;
  const summaries = React.useMemo(
    () => layer.columns.map(column => ({key: column.key, ...summarizeDistribution(column.values)})),
    [layer]
  );
  return (
    <div className="result-report">
      {dataset.source && <p>{dataset.source}</p>}
      {Boolean(measures?.length) && (
        <dl className="result-measures">
          {measures?.map(({label, value}, index) => (
            <div key={index}>
              <dt>{label}</dt>
              <dd>{typeof value === 'number' ? formatValue(value) : value}</dd>
            </div>
          ))}
        </dl>
      )}
      {rows && rows.length > 0 && (
        <>
          <div className="result-line">
            <strong>Analysis table · {rows.length.toLocaleString()}</strong>
            <button
              type="button"
              aria-label="Previous analysis rows"
              disabled={!page}
              onClick={() => setPagination({dataset, page: page - 1})}
            >
              ←
            </button>
            {page + 1} / {Math.ceil(rows.length / pageSize)}
            <button
              type="button"
              aria-label="Next analysis rows"
              disabled={(page + 1) * pageSize >= rows.length}
              onClick={() => setPagination({dataset, page: page + 1})}
            >
              →
            </button>
          </div>
          <div className="result-grid">
            <table aria-label="Analysis table">
              <thead>
                <tr>
                  {fields.map(key => (
                    <th key={key}>{key}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.slice(page * pageSize, (page + 1) * pageSize).map((row, index) => (
                  <tr key={index}>
                    {fields.map(key => (
                      <td key={key}>{Object.hasOwn(row, key) ? (row[key] ?? '—') : '—'}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
      {summaries.length > 0 && (
        <>
          <strong>Numeric fields</strong>
          <div className="result-grid">
            <table aria-label="Numeric field summaries">
              <thead>
                <tr>
                  <th>Field</th>
                  <th>Valid</th>
                  <th>Min</th>
                  <th>Mean</th>
                  <th>Median</th>
                  <th>Max</th>
                  <th>Std. dev.</th>
                </tr>
              </thead>
              <tbody>
                {summaries.map(item => (
                  <tr key={item.key}>
                    <th scope="row">{item.key}</th>
                    <td>{item.count}</td>
                    <td>{formatValue(item.min)}</td>
                    <td>{formatValue(item.mean)}</td>
                    <td>{formatValue(item.median)}</td>
                    <td>{formatValue(item.max)}</td>
                    <td>{formatValue(item.standardDeviation)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
      {!dataset.source && !measures?.length && !rows?.length && !summaries.length && (
        <p>
          {layer.count.toLocaleString()} features · {layer.keys.length} attribute fields
        </p>
      )}
      <button
        type="button"
        onClick={() =>
          download(
            dataset.name + '.summary.json',
            JSON.stringify(
              {
                name: dataset.name,
                source: dataset.source,
                summary: measures,
                table: rows,
                fields: summaries
              },
              null,
              2
            ),
            'application/json'
          )
        }
      >
        <MapIcon name="export" size={15} /> Download summary JSON
      </button>
    </div>
  );
}
