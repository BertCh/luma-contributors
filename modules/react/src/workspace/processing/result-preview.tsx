// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

'use client';

import * as React from 'react';
import {ResultLegend, ResultMap} from './result-map';
import {download, ResultDetails, ResultStatistics} from './result-details';
import {exportMapFeatures} from '../../map/features';
import {type MapStyle, getMapEncoding} from '../../map/layers';
import type {MapContext} from '../../map/render';
import {MapIcon} from '../../map/toolbar';

import {summarizeDistribution, type DistributionSummary} from '../../statistics/descriptive';
import {FeatureTable} from '../panels';
import {createLayer, filterRows, type MapDataset, type MapLayer} from '../session';
import {
  compareResultField,
  formatValue,
  createChangeLayer,
  getReportSummary,
  getSwipeEncoding,
  matchResultGeometry
} from './result-data';
import './result-preview.css';

type ResultPreviewProps = {
  dataset: MapDataset;
  baseline?: MapDataset;
  context?: MapContext;
  onPublish: (dataset: MapDataset) => void;
  onDiscuss?: (field: string, summary?: DistributionSummary) => void;
};

function ResultComparison({
  layer,
  baseline,
  style,
  context,
  onPublish
}: {
  layer: MapLayer;
  baseline: MapLayer;
  style: MapStyle;
  context?: MapContext;
  onPublish: (dataset: MapDataset) => void;
}) {
  const fields = React.useMemo(
    () =>
      layer.columns.filter(
        column => column.key !== '' && baseline.columns.some(item => item.key === column.key)
      ),
    [layer, baseline]
  );
  const [field, setField] = React.useState(
    fields.find(item => item.key === style.field)?.key ?? fields[0]?.key ?? ''
  );
  const [selected, setSelected] = React.useState<number | null>(null);
  const matches = React.useMemo(
    () => (fields.length ? matchResultGeometry(layer, baseline) : undefined),
    [fields, layer, baseline]
  );
  const measures = React.useMemo(() => {
    const left = new Map(getReportSummary(baseline)?.map(item => [item.label, item.value]));
    const right = new Map(getReportSummary(layer)?.map(item => [item.label, item.value]));
    return Array.from(new Set([...left.keys(), ...right.keys()]), label => ({
      label,
      baseline: left.get(label),
      current: right.get(label)
    }));
  }, [layer, baseline]);
  const comparison = React.useMemo(() => {
    const current = fields.find(item => item.key === field)?.values;
    const previous = baseline.columns.find(item => item.key === field)?.values;
    if (!current || !previous) return;
    const summary = compareResultField(current, previous, matches);
    const sharedStyle = {...style, field};
    return {
      ...summary,
      style: sharedStyle,
      encoding: summary.before && getSwipeEncoding(sharedStyle, current, summary.before)
    };
  }, [field, fields, baseline, matches, style]);
  return (
    <>
      <div className="result-caption result-scenarios">
        <span>
          Baseline · {baseline.name} ({baseline.count.toLocaleString()})
        </span>
        <span>
          Result · {layer.name} ({layer.count.toLocaleString()})
        </span>
      </div>
      {comparison ? (
        <>
          <label className="result-line">
            Shared field
            <select value={field} onChange={event => setField(event.currentTarget.value)}>
              {fields.map(column => (
                <option key={column.key}>{column.key}</option>
              ))}
            </select>
          </label>
          {comparison.encoding ? (
            <>
              <ResultMap
                layer={layer}
                style={comparison.style}
                context={context}
                before={comparison.before}
                encoding={comparison.encoding}
                selected={selected}
                onSelect={setSelected}
                activeClass={null}
              />
              <ResultLegend
                classes={comparison.encoding.classes}
                baselineCounts={comparison.encoding.baselineCounts}
                active={null}
              />
            </>
          ) : (
            <p>
              Geometry or feature IDs differ, or a match is ambiguous. Statistics use each full
              layer independently.
            </p>
          )}
          <div className="result-grid">
            <table aria-label="Scenario comparison">
              <thead>
                <tr>
                  <th>Scenario</th>
                  <th>Valid</th>
                  <th>Min</th>
                  <th>Mean</th>
                  <th>Median</th>
                  <th>Max</th>
                </tr>
              </thead>
              <tbody>
                {(
                  [
                    ['Baseline', comparison.baseline],
                    ['Result', comparison.current],
                    ['Paired Δ', comparison.change]
                  ] as const
                ).map(
                  ([label, summary]) =>
                    summary && (
                      <tr key={label}>
                        <th>{label}</th>
                        <td>{summary.count}</td>
                        <td>{formatValue(summary.min)}</td>
                        <td>{formatValue(summary.mean)}</td>
                        <td>{formatValue(summary.median)}</td>
                        <td>{formatValue(summary.max)}</td>
                      </tr>
                    )
                )}
              </tbody>
            </table>
          </div>
          {comparison.difference && (
            <div className="result-line">
              <span>Δ = result − baseline · matched by geometry and ID</span>
              <button
                type="button"
                disabled={!comparison.change?.count}
                onClick={() => {
                  if (comparison.difference)
                    onPublish(createChangeLayer(layer, baseline, field, comparison.difference));
                }}
              >
                Publish change
              </button>
            </div>
          )}
        </>
      ) : (
        <p>These layers have no numeric field in common. Choose runs with the same output field.</p>
      )}
      {measures.length > 0 && (
        <div className="result-grid result-comparison">
          <table aria-label="Run summaries">
            <thead>
              <tr>
                <th>Measure</th>
                <th>Baseline</th>
                <th>Result</th>
              </tr>
            </thead>
            <tbody>
              {measures.map(item => (
                <tr key={item.label}>
                  <th scope="row">{item.label}</th>
                  <td>{item.baseline ?? '—'}</td>
                  <td>{item.current ?? '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}

function ResultReview({dataset, baseline, onPublish, onDiscuss, context}: ResultPreviewProps) {
  const layer = React.useMemo(() => createLayer(dataset, 'preview'), [dataset]);
  const [name, setName] = React.useState(layer.name);
  const [style, setStyle] = React.useState(layer.style);
  const [tab, setTab] = React.useState(baseline?.features.length ? 'Compare' : 'Map');
  const [activeClass, setActiveClass] = React.useState<number | null>(null);
  const [selected, setSelected] = React.useState<number | null>(null);
  const [query, setQuery] = React.useState('');
  const [error, setError] = React.useState('');
  const {field} = style;
  const column = field ? layer.columns.find(item => item.key === field) : undefined;
  const summary = React.useMemo(() => column && summarizeDistribution(column.values), [column]);
  const encoding = React.useMemo(
    () =>
      style === layer.style
        ? layer.encoding
        : getMapEncoding(style, column?.values ?? Array<number>(layer.count).fill(0)),
    [layer, column, style]
  );
  const rows = React.useMemo(
    () => (tab === 'Table' ? filterRows(layer, {query}) : []),
    [tab, layer, query]
  );
  const previous = React.useMemo(
    () =>
      tab === 'Compare' && baseline?.features.length
        ? createLayer(baseline, 'baseline')
        : undefined,
    [tab, baseline]
  );
  function changeStyle(patch: Partial<MapStyle>) {
    setActiveClass(null);
    setStyle({...style, ...patch});
  }
  function save(format: 'csv' | 'geojson') {
    try {
      download(
        (name.trim() || layer.name) + '.' + format,
        exportMapFeatures(layer.features, format, 'spreadsheet-safe'),
        format === 'csv' ? 'text/csv;charset=utf-8' : 'application/geo+json'
      );
      setError('');
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : String(problem));
    }
  }
  return (
    <section className="result-preview" aria-label="Result preview">
      <div className="result-head">
        <div className="result-tabs" role="group" aria-label="Result views">
          {['Map', 'Table', 'Summary', ...(baseline?.features.length ? ['Compare'] : [])].map(
            view => (
              <button
                type="button"
                key={view}
                aria-pressed={view === tab}
                onClick={() => setTab(view)}
              >
                {view}
              </button>
            )
          )}
        </div>
        {onDiscuss && (
          <button type="button" onClick={() => onDiscuss(field, summary)}>
            <MapIcon name="chat" size={15} /> Discuss result
          </button>
        )}
        <span>
          {layer.count.toLocaleString()} {layer.count === 1 ? 'feature' : 'features'} · {layer.kind}
        </span>
      </div>
      <div className="result-body">
        {tab === 'Map' && (
          <>
            <div className="result-controls">
              <select
                aria-label="Result color field"
                value={field}
                onChange={event => changeStyle({field: event.currentTarget.value})}
              >
                <option value="">Solid color</option>
                {layer.columns
                  .filter(item => item.key !== '')
                  .map(item => (
                    <option key={item.key}>{item.key}</option>
                  ))}
              </select>
              {field && (
                <>
                  <select
                    aria-label="Result classification"
                    value={style.method}
                    onChange={event =>
                      changeStyle({method: event.currentTarget.value as MapStyle['method']})
                    }
                  >
                    <option value="equal">Equal interval</option>
                    <option value="natural">Natural breaks</option>
                    <option value="quantile">Quantile</option>
                    <option value="symmetric">Zero-centered</option>
                  </select>
                  <select
                    aria-label="Result palette"
                    value={style.palette}
                    onChange={event => changeStyle({palette: event.currentTarget.value})}
                  >
                    {['Ember', 'Viridis', 'Ocean', 'Diverging', 'Plum–teal'].map(palette => (
                      <option key={palette}>{palette}</option>
                    ))}
                  </select>
                  <select
                    aria-label="Result class count"
                    value={style.classes}
                    onChange={event => changeStyle({classes: Number(event.currentTarget.value)})}
                  >
                    {[2, 3, 4, 5, 6, 7, 8, 9].map(count => (
                      <option key={count} value={count}>
                        {count} classes
                      </option>
                    ))}
                  </select>
                </>
              )}
            </div>
            <ResultMap
              layer={layer}
              style={style}
              context={context}
              activeClass={activeClass}
              selected={selected}
              onSelect={setSelected}
              encoding={encoding}
            />
            {summary && (
              <>
                <ResultLegend
                  classes={encoding.classes}
                  active={activeClass}
                  onChange={index => {
                    setActiveClass(index);
                    setSelected(null);
                  }}
                />
                <ResultStatistics summary={summary} />
              </>
            )}
          </>
        )}
        {tab === 'Table' && (
          <>
            <input
              type="search"
              aria-label="Search result rows"
              placeholder="Search attributes"
              value={query}
              onChange={event => setQuery(event.currentTarget.value)}
            />
            <FeatureTable
              layer={layer}
              rows={rows}
              selected={selected}
              onHover={() => {}}
              onSelect={row => {
                setSelected(row);
                setActiveClass(null);
                setTab('Map');
              }}
            />
          </>
        )}
        {tab === 'Summary' && <ResultDetails dataset={dataset} layer={layer} />}
        {previous && (
          <ResultComparison
            layer={layer}
            baseline={previous}
            context={context}
            style={style}
            onPublish={onPublish}
          />
        )}
      </div>
      <div className="result-footer">
        {error && <p role="alert">{error}</p>}
        <div className="result-line">
          <span>Export all features</span>
          <button type="button" onClick={() => save('geojson')}>
            <MapIcon name="export" size={14} /> GeoJSON
          </button>
          <button type="button" onClick={() => save('csv')}>
            <MapIcon name="export" size={14} /> Spreadsheet-safe CSV
          </button>
        </div>
        <div className="result-line">
          <input
            aria-label="Result layer name"
            placeholder="Layer name"
            value={name}
            onChange={event => setName(event.currentTarget.value)}
          />
          <button
            type="button"
            className="result-publish"
            disabled={!name.trim()}
            onClick={() => onPublish({...dataset, name: name.trim(), style})}
          >
            <MapIcon name="layers" /> Publish layer
          </button>
        </div>
      </div>
    </section>
  );
}

export function ResultPreview(props: ResultPreviewProps) {
  if (!props.dataset.features.length) return <p role="status">This run returned no features.</p>;
  return <ResultReview {...props} />;
}
