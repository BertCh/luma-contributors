// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

'use client';

import * as React from 'react';
import type {GPUAnalysisOperator} from '@luma-contributors/analysis/catalog';
import {ContributorCharts} from '../charts/contributor-charts';
import {getContributorSeriesIssue, type ContributorSeries} from '../charts/contributor-data';
import type {ContributorChartOption} from '../charts/contributor-options';
import {
  CONTRIBUTOR_CHART_TYPES,
  getContributorChartPlan,
  type ContributorChartType
} from '../charts/contributor-plan';
import type {ContributorFrame} from './workbench';

function Snapshot({
  operator,
  read
}: {
  operator: GPUAnalysisOperator;
  read?: ContributorFrame['readChartSeries'];
}) {
  const [pending, setPending] = React.useState(false);
  const [error, setError] = React.useState<string>();
  const [snapshot, setSnapshot] = React.useState<readonly ContributorSeries[]>();
  async function capture() {
    if (!read) return;
    setPending(true);
    setError(undefined);
    try {
      const series = await read();
      const issue =
        getContributorSeriesIssue(operator, series) ??
        (series.length ? undefined : 'This scene exposes no numeric display layers.');
      setSnapshot(issue ? undefined : series);
      setError(issue);
    } catch (cause) {
      setSnapshot(undefined);
      setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      setPending(false);
    }
  }
  return (
    <>
      {read && (
        <button type="button" disabled={pending} onClick={capture}>
          {pending ? 'Reading…' : snapshot ? 'Refresh chart snapshot' : 'Capture chart snapshot'}
        </button>
      )}
      {error && <p role="alert">{error}</p>}
      {snapshot && (
        <>
          <small>Display snapshot · Refresh after changing the example.</small>
          <ContributorCharts operator={operator} series={snapshot} />
        </>
      )}
    </>
  );
}

function parseValues(input: FormData, name: string) {
  const lines = String(input.get(name) ?? '').split(/\r\n?|\n/);
  // A final line terminator ends the last row. Earlier blank lines are cells.
  if (lines.at(-1) === '') lines.pop();
  const tokens = lines.flatMap((line, row) =>
    line.split(/[,;\t]/).flatMap((cell, column) => {
      const value = cell.trim();
      if (!value)
        throw new Error(`Enter NaN for the empty cell at line ${row + 1}, column ${column + 1}.`);
      return value.split(/\s+/);
    })
  );
  if (!tokens.length) throw new Error('Enter numbers or NaN for missing rows.');
  return tokens.map(token => {
    if (/^nan$/i.test(token)) return NaN;
    const value = Number(token);
    if (!token || !Number.isFinite(value))
      throw new Error('Enter numbers or NaN for missing rows.');
    return value;
  });
}

const GROUPS = {
  suggestion: 'Suggested measure',
  field: 'Output fields',
  relationship: 'Compare aligned outputs',
  status: 'Status',
  kind: 'By output kind'
} as const;

function ColumnForm({operator}: {operator: GPUAnalysisOperator}) {
  const [catalog, setCatalog] = React.useState<typeof import('../charts/contributor-options')>();
  const [loading, setLoading] = React.useState(false);
  const [loadError, setLoadError] = React.useState<string>();
  const options = React.useMemo<ContributorChartOption[]>(
    () =>
      catalog?.getContributorChartOptions(operator) ?? [
        {source: 'suggestion', ...getContributorChartPlan(operator)}
      ],
    [catalog, operator]
  );
  const [selected, setSelected] = React.useState(0);
  const [choice, setChoice] = React.useState<ContributorChartType>();
  const [column, setColumn] = React.useState<ContributorSeries>();
  const [error, setError] = React.useState<string>();
  const plan = options[selected] ?? options[0];
  const view = choice ?? plan.view;
  const label = plan.source === 'relationship' ? plan.field : plan.measure;
  const horizontal = plan.source === 'relationship' ? plan.xField : 'X';
  function plot(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const input = new FormData(event.currentTarget);
    setError(undefined);
    try {
      const values = parseValues(input, 'values');
      const base = {
        values,
        validCount: values.length,
        label: String(input.get('label')).trim() || label,
        field: 'field' in plan ? plan.field : undefined
      };
      if (view === 'scatter') {
        const xValues = parseValues(input, 'horizontal');
        if (xValues.length !== values.length)
          throw new Error('Supply one X value per result row. Use NaN for missing values.');
        setColumn({
          ...base,
          view,
          xValues,
          xLabel: String(input.get('xLabel')).trim() || horizontal
        });
      } else if (view === 'matrix') {
        const columns = Number(input.get('columns'));
        if (!Number.isSafeInteger(columns) || columns < 1 || values.length % columns)
          throw new Error('Supply complete rows for this column count.');
        setColumn({...base, view, columns});
      } else setColumn({...base, view});
    } catch (cause) {
      setColumn(undefined);
      setError(cause instanceof Error ? cause.message : String(cause));
    }
  }
  return (
    <details
      onToggle={async event => {
        if (!event.currentTarget.open || catalog || loading) return;
        setLoading(true);
        setLoadError(undefined);
        try {
          setCatalog(await import('../charts/contributor-options'));
        } catch (cause) {
          setLoadError(cause instanceof Error ? cause.message : String(cause));
        } finally {
          setLoading(false);
        }
      }}
    >
      <summary>
        Plot a column · {CONTRIBUTOR_CHART_TYPES[view]} · {plan.measure}
      </summary>
      <form onSubmit={plot}>
        <label>
          Measure or comparison
          <select
            value={selected}
            onChange={event => {
              setSelected(Number(event.currentTarget.value));
              setChoice(undefined);
              setError(undefined);
              setColumn(undefined);
            }}
          >
            {Object.entries(GROUPS).map(([source, title]) => {
              const items = options.map((option, index) =>
                option.source === source ? (
                  <option key={index} value={index}>
                    {option.source === 'kind' ? option.kind + ' · ' : ''}
                    {option.measure} · {CONTRIBUTOR_CHART_TYPES[option.view]}
                  </option>
                ) : null
              );
              return items.some(Boolean) ? (
                <optgroup key={source} label={title}>
                  {items}
                </optgroup>
              ) : null;
            })}
          </select>
        </label>
        <label>
          Starting chart
          <select
            value={view}
            onChange={event => {
              setChoice(event.currentTarget.value as ContributorChartType);
              setError(undefined);
              setColumn(undefined);
            }}
          >
            {Object.entries(CONTRIBUTOR_CHART_TYPES).map(([key, title]) => (
              <option key={key} value={key}>
                {title}
              </option>
            ))}
          </select>
        </label>
        <small>
          Options include alternate modes. Supply one numeric component per row. Enter NaN in empty
          cells.
        </small>
        {loading && <small role="status">Loading output fields…</small>}
        {loadError && <p role="alert">Could not load output fields. {loadError}</p>}
        <input key={selected} name="label" aria-label="Measure" placeholder={label} />
        <textarea
          name="values"
          aria-label="Result values"
          required
          maxLength={100000}
          placeholder={
            view === 'matrix'
              ? 'Paste complete rows in row-major order.'
              : 'Paste ' + label + ' values separated by spaces, commas or new lines.'
          }
        />
        {view === 'matrix' && (
          <label>
            Columns per row
            <input type="number" min={1} max={4096} step={1} required name="columns" />
          </label>
        )}
        {view === 'scatter' && (
          <>
            <input
              key={'horizontal' + selected}
              name="xLabel"
              aria-label="X label"
              placeholder={horizontal}
            />
            <textarea
              name="horizontal"
              aria-label="X values"
              required
              maxLength={100000}
              placeholder={'Paste ' + horizontal + ' values in the same row order.'}
            />
          </>
        )}
        {(view === 'scatter' || view === 'matrix') && (
          <small>Up to 4,096 {view === 'scatter' ? 'aligned pairs' : 'cells'}.</small>
        )}
        <button type="submit">Plot values</button>
        {error && <p role="alert">{error}</p>}
      </form>
      {column && <ContributorCharts key={view} operator={operator} series={[column]} />}
    </details>
  );
}

/** A host can publish ready series, offer explicit readback, or let users paste a result column. */
export function ResultCharts({
  operator,
  series,
  frame
}: {
  operator: GPUAnalysisOperator;
  series?: readonly ContributorSeries[];
  frame?: ContributorFrame;
}) {
  return (
    <div className="catalog-charts">
      <h3>Result charts</h3>
      {series && <ContributorCharts operator={operator} series={series} />}
      {frame && (
        <Snapshot operator={operator} read={frame.ready ? frame.readChartSeries : undefined} />
      )}
      <ColumnForm operator={operator} />
    </div>
  );
}
