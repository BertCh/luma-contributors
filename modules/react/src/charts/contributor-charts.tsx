// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
/// <reference types="vite/client" />

'use client';

import * as React from 'react';
import {summarizeBoxPlot, type BoxPlotSummary} from '../statistics/descriptive';
import {getFraction, getSortedValues} from '../statistics/numeric';
import {BoxPlot} from './box-plot';
import {DistributionChart} from './distribution-chart';
import type {DistributionRange} from './distribution';
import {RelationshipPlot} from './relationship-plot';
import {formatRelationshipValue} from './relationship';
import {
  getCategoryShares,
  getContributorSeriesIssue,
  getLargestMagnitudes,
  type ContributorSeries
} from './contributor-data';
import {
  CONTRIBUTOR_VIEWS,
  getContributorColumnView,
  type ChartContributor
} from './contributor-plan';
import './contributor-charts.css';

function formatValue(value: number) {
  const rounded = Number(value.toPrecision(4));
  return Number.isFinite(rounded) && String(rounded).length <= 9
    ? String(rounded)
    : formatRelationshipValue(value, 4);
}

const COLORS = [
  '#3455dc',
  '#008579',
  '#aa4c17',
  '#754cb4',
  '#bd4668',
  '#387286',
  '#566896',
  '#76802d',
  '#737b89'
];

export type ContributorChartsProps = {
  operator: ChartContributor;
  series: readonly ContributorSeries[];
  className?: string;
  onRangeChange?: (series: ContributorSeries, range: DistributionRange | null) => void;
  onSelect?: (series: ContributorSeries, index: number | null) => void;
};

function Categories({series}: {series: ContributorSeries}) {
  const {values, categories} = series;
  const {rows, distinct, total} = React.useMemo(
    () => getCategoryShares({values, categories}),
    [values, categories]
  );
  if (!total) return <p>No finite values</p>;
  return (
    <>
      <small>
        {distinct} categories · {total} valid · {series.values.length - total} missing
      </small>
      <div className="contributor-strip" aria-hidden="true">
        {rows.map(({count}, index) => (
          <span key={index} style={{flex: count, background: COLORS[index]}} />
        ))}
      </div>
      {rows.map(({label, count}, index) => (
        <div className="contributor-share" key={index}>
          <span style={{background: COLORS[index]}} />
          <span>{label}</span>
          <strong>{count}</strong>
          <span>{((100 * count) / total).toFixed(1)}%</span>
        </div>
      ))}
    </>
  );
}

function Ranked({series}: {series: ContributorSeries}) {
  const rows = getLargestMagnitudes(series.values);
  const extent = Math.abs(rows[0].value) || 1;
  return (
    <>
      {rows.map(({index, value}) => (
        <div className="contributor-rank" key={index}>
          <span>{series.labels?.[index] ?? `Row ${index + 1}`}</span>
          <span aria-hidden="true">
            <span
              style={{
                width: `${50 * (Math.abs(value) / extent)}%`,
                left: `${50 + 50 * Math.min(0, value / extent)}%`,
                background: value < 0 ? '#b95621' : COLORS[0]
              }}
            />
          </span>
          <strong title={String(value)}>{formatValue(value)}</strong>
        </div>
      ))}
    </>
  );
}

// Preserve spikes within each bin. A missing row breaks the trace even in a reduced profile.
function profilePath(values: ArrayLike<number>, summary: BoxPlotSummary) {
  const stride = Math.ceil(values.length / 320);
  const path: string[] = [];
  let move = true;
  for (let start = 0; start < values.length; start += stride) {
    const end = Math.min(start + stride, values.length);
    let low = Infinity;
    let high = -Infinity;
    let gap = false;
    for (let index = start; index < end; index++) {
      if (Number.isFinite(values[index])) {
        low = Math.min(low, values[index]);
        high = Math.max(high, values[index]);
      } else gap = true;
    }
    if (low <= high) {
      const horizontal = 320 * getFraction((start + end - 1) / 2, 0, values.length - 1);
      const vertical = (value: number) => 100 - 100 * getFraction(value, summary.min, summary.max);
      path.push(`${move || gap ? 'M' : 'L'}${horizontal} ${vertical(low)}V${vertical(high)}`);
    }
    move = gap;
  }
  return path.join(' ');
}

function Trace({
  series,
  summary,
  cumulative
}: {
  series: ContributorSeries;
  summary: BoxPlotSummary;
  cumulative: boolean;
}) {
  const sorted = React.useMemo(
    () => (cumulative ? getSortedValues(series.values) : null),
    [series.values, cumulative]
  );
  const [cursor, setCursor] = React.useState(0);
  const values = sorted ?? series.values;
  const index = Math.min(cursor, values.length - 1);
  const horizontal = (row: number) =>
    320 *
    (sorted
      ? getFraction(values[row], summary.min, summary.max)
      : getFraction(row, 0, values.length - 1));
  const vertical = (row: number) =>
    100 -
    100 * (sorted ? (row + 1) / values.length : getFraction(values[row], summary.min, summary.max));
  const path = React.useMemo(() => {
    if (!sorted) return profilePath(series.values, summary);
    // Keep both endpoints, even when reducing the displayed steps of a long series.
    let line = 'M0 100';
    const steps = Math.min(sorted.length, 640);
    for (let step = 0; step < steps; step++) {
      const row = steps === 1 ? 0 : Math.round((step * (sorted.length - 1)) / (steps - 1));
      line += `H${horizontal(row)}V${vertical(row)}`;
    }
    return line + 'H320';
  }, [sorted, series.values, summary]);
  // The share at a tied value includes every observation equal to that value.
  let last = index;
  if (sorted) {
    let end = sorted.length;
    while (last + 1 < end) {
      const middle = Math.floor((last + end) / 2);
      if (sorted[middle] === sorted[index]) last = middle;
      else end = middle;
    }
  }
  const label = sorted
    ? `Rank ${index + 1} of ${values.length}`
    : (series.labels?.[index] ?? `Row ${index + 1}`);
  const finite = Number.isFinite(values[index]);
  const share = sorted ? ` · ${((100 * (last + 1)) / sorted.length).toFixed(1)}% at or below` : '';
  const readout = `${label} · ${finite ? formatValue(values[index]) : 'Missing'}${share}`;
  return (
    <>
      <div className="contributor-axis">
        <span>{sorted ? '100%' : formatValue(summary.max)}</span>
        <span>
          {sorted
            ? 'Share at or below value'
            : values.length > 320
              ? 'Range per sample bin'
              : 'Sample order'}
        </span>
      </div>
      <svg
        viewBox="-3 -3 326 106"
        role="img"
        aria-label={series.label}
        width="100%"
        style={{maxHeight: 190}}
      >
        <path d="M0 0H320M0 50H320M0 100H320" stroke="#dce1e6" strokeDasharray="3 3" fill="none" />
        <path
          d={path}
          stroke={COLORS[0]}
          strokeWidth="1.7"
          strokeLinecap="round"
          strokeLinejoin="round"
          fill="none"
        />
        <path d={`M${horizontal(index)} 0V100`} stroke="#008579" strokeDasharray="3 2" />
        {finite && <circle cx={horizontal(index)} cy={vertical(last)} r="3" fill="#008579" />}
      </svg>
      <div className="contributor-axis">
        <span>{sorted ? formatValue(summary.min) : formatValue(summary.min) + ' min'}</span>
        <span>{sorted ? formatValue(summary.max) : values.length + ' rows'}</span>
      </div>
      <input
        type="range"
        min={0}
        max={values.length - 1}
        value={index}
        aria-label={sorted ? 'Inspect rank' : 'Inspect row'}
        aria-valuetext={readout}
        onChange={event => setCursor(event.currentTarget.valueAsNumber)}
      />
      <output>{readout}</output>
    </>
  );
}

const MatrixCells = React.memo(function MatrixCells({
  values,
  columns,
  extent
}: {
  values: ArrayLike<number>;
  columns: number;
  extent: number;
}) {
  return Array.from({length: values.length}, (_, index) => {
    const value = values[index];
    const finite = Number.isFinite(value);
    return (
      <rect
        key={index}
        data-matrix-cell={index}
        x={index % columns}
        y={Math.floor(index / columns)}
        width="1"
        height="1"
        fill={finite ? (value < 0 ? '#b95621' : COLORS[0]) : '#929bad'}
        fillOpacity={finite ? Math.abs(value) / extent : 1}
        stroke="#e4e8ed"
        strokeWidth="0.6"
        vectorEffect="non-scaling-stroke"
      />
    );
  });
});

function getMatrixCellIndex(target: EventTarget) {
  const index = target instanceof SVGRectElement ? target.getAttribute('data-matrix-cell') : null;
  return index === null ? undefined : Number(index);
}

function Matrix({series, summary}: {series: ContributorSeries; summary: BoxPlotSummary}) {
  const {columns, values} = series;
  const [hovered, setHovered] = React.useState<number>();
  const [selected, setSelected] = React.useState<number>();
  if (
    columns === undefined ||
    !Number.isSafeInteger(columns) ||
    columns < 1 ||
    values.length % columns
  ) {
    return <p role="alert">A matrix needs complete rows and a positive integer column count.</p>;
  }
  const rows = values.length / columns;
  if (values.length > 4096)
    return <p>Supply a matrix of up to 4,096 cells or choose a distribution.</p>;
  const selection = Math.min(selected ?? 0, values.length - 1);
  const cursor = Math.min(hovered ?? selection, values.length - 1);
  const extent = Math.max(Math.abs(summary.min), Math.abs(summary.max)) || 1;
  const describeCell = (index: number) => {
    const value = values[index];
    return `Row ${Math.floor(index / columns) + 1}, column ${(index % columns) + 1} · ${Number.isFinite(value) ? formatValue(value) : 'Missing'}`;
  };
  function selectCell(index: number) {
    setHovered(undefined);
    setSelected(index);
  }
  const selectedReadout = describeCell(selection);
  return (
    <>
      <div className="contributor-axis">
        <span>
          {rows} × {columns}
        </span>
        <span>Orange − · White 0 · Blue + · Gray missing</span>
      </div>
      <svg
        width="100%"
        height="180"
        role="img"
        aria-label={series.label}
        viewBox={`0 0 ${columns} ${rows}`}
        preserveAspectRatio="none"
      >
        <g
          onPointerOver={event => setHovered(getMatrixCellIndex(event.target))}
          onPointerLeave={() => setHovered(undefined)}
          onClick={event => {
            const index = getMatrixCellIndex(event.target);
            if (index !== undefined) selectCell(index);
          }}
        >
          <MatrixCells values={values} columns={columns} extent={extent} />
        </g>
        <rect
          aria-hidden="true"
          pointerEvents="none"
          x={cursor % columns}
          y={Math.floor(cursor / columns)}
          width="1"
          height="1"
          fill="none"
          stroke="#16253a"
          strokeWidth="3"
          vectorEffect="non-scaling-stroke"
        />
      </svg>
      <input
        type="range"
        min={0}
        max={values.length - 1}
        value={selection}
        aria-label="Inspect cell"
        aria-valuetext={selectedReadout}
        onChange={event => selectCell(event.currentTarget.valueAsNumber)}
      />
      <span className="contributor-matrix-readout" aria-hidden="true">
        {cursor === selection ? selectedReadout : describeCell(cursor)}
      </span>
      <output className="contributor-matrix-status">
        {selected === undefined ? '' : selectedReadout}
      </output>
    </>
  );
}

type ChartProps = Pick<ContributorChartsProps, 'onRangeChange' | 'onSelect'> & {
  series: ContributorSeries;
  view: NonNullable<ContributorSeries['view']>;
  horizontal?: ContributorSeries;
};

function NumericChart({series, view, onRangeChange}: ChartProps) {
  const {values, label} = series;
  const summary = React.useMemo(() => summarizeBoxPlot(values), [values]);
  const [selection, setSelection] = React.useState<{
    values: ArrayLike<number>;
    range: DistributionRange | null;
  }>();
  const range = selection?.values === values ? selection.range : null;
  const changeRange = (next: DistributionRange | null) => {
    setSelection({values, range: next});
    onRangeChange?.(series, next);
  };
  if (!summary.count) return <p>No finite values</p>;
  if (values.length === 1 && view !== 'matrix')
    return <strong style={{fontSize: 24}}>{formatValue(values[0])}</strong>;
  return (
    <>
      <div className="contributor-moments">
        {Object.entries({
          Mean: summary.mean,
          Median: summary.median,
          'Std. dev.': summary.standardDeviation,
          Min: summary.min,
          Max: summary.max
        }).map(([name, value]) => (
          <div key={name}>
            <small>{name}</small>
            <strong title={String(value)}>{formatValue(value)}</strong>
          </div>
        ))}
      </div>
      <small>
        {summary.count} valid · {summary.missingCount} missing
      </small>
      {view === 'rank' && <Ranked series={series} />}
      {view === 'matrix' && <Matrix series={series} summary={summary} />}
      {(view === 'profile' || view === 'cumulative') && (
        <Trace series={series} summary={summary} cumulative={view === 'cumulative'} />
      )}
      {view === 'box' && (
        <BoxPlot
          formatTick={formatValue}
          summary={summary}
          label={label}
          range={range}
          onRangeChange={changeRange}
        />
      )}
      {view === 'histogram' && (
        <DistributionChart
          values={values}
          label={label}
          bins={Math.min(24, Math.ceil(Math.sqrt(summary.count)))}
          range={range}
          onRangeChange={changeRange}
          colors={[COLORS[0]]}
          breaks={[]}
        />
      )}
      {range && (view === 'histogram' || view === 'box') && (
        <button type="button" onClick={() => changeRange(null)}>
          Clear range · {formatValue(range[0])} – {formatValue(range[1])}
        </button>
      )}
    </>
  );
}

function Chart({series, view, horizontal, onSelect, onRangeChange}: ChartProps) {
  // Keep row interactions within the same data revision, even when descriptors are inline.
  const {values, columns, rowGroup} = series;
  const xValues = view === 'scatter' ? (horizontal?.values ?? series.xValues) : undefined;
  const [data, setData] = React.useState({values, xValues, columns, rowGroup, revision: 0});
  const [selected, setSelected] = React.useState<number | null>(null);
  if (
    data.values !== values ||
    data.xValues !== xValues ||
    !Object.is(data.columns, columns) ||
    data.rowGroup !== rowGroup
  ) {
    setData({values, xValues, columns, rowGroup, revision: data.revision + 1});
    setSelected(null);
  }
  if (view === 'categories') return <Categories series={series} />;
  if (view === 'scatter') {
    const xLabel = horizontal?.label ?? (series.view === 'scatter' ? series.xLabel : '');
    if (!xValues || xValues.length !== series.values.length)
      return <p role="alert">Supply one X value per result row. Use NaN for missing values.</p>;
    if (series.values.length > 4096)
      return <p>Supply up to 4,096 pairs or choose a distribution.</p>;
    return (
      <RelationshipPlot
        key={data.revision}
        xValues={xValues}
        yValues={series.values}
        xLabel={xLabel}
        yLabel={series.label}
        labels={series.labels}
        showStatistics
        colors={Array(series.values.length).fill(COLORS[0])}
        selected={selected}
        onSelect={index => {
          setSelected(index);
          onSelect?.(series, index);
        }}
      />
    );
  }
  return (
    <NumericChart key={data.revision} series={series} view={view} onRangeChange={onRangeChange} />
  );
}

type SeriesIdentity = {key: string; id?: string; names: string};

function getSeriesIdentities(series: readonly ContributorSeries[]): SeriesIdentity[] {
  const keys = new Array<string | undefined>(series.length);
  for (const property of ['id', 'field', 'label'] as const) {
    const candidates = series.map((column, index) =>
      keys[index] === undefined ? column[property] : undefined
    );
    const counts = new Map<string, number>();
    for (const candidate of candidates) {
      if (candidate !== undefined) counts.set(candidate, (counts.get(candidate) ?? 0) + 1);
    }
    for (const [index, candidate] of candidates.entries()) {
      if (candidate !== undefined && counts.get(candidate) === 1) {
        keys[index] = property + ':' + candidate;
      }
    }
  }
  return series.map(({id, field, label}, index) => ({
    key: keys[index] ?? 'position:' + index,
    id,
    names: JSON.stringify([field, label])
  }));
}

function findSeriesIndex(identities: readonly SeriesIdentity[], previous?: SeriesIdentity) {
  if (!previous) return undefined;
  const keyed = identities.findIndex(({key}) => key === previous.key);
  if (keyed >= 0 && previous.key.startsWith('id:')) return keyed;
  // A newly added series can make a formerly unique field or label ambiguous.
  const matching = identities.flatMap(({id, names}, index) =>
    id === previous.id && names === previous.names ? [index] : []
  );
  if (matching.length === 1) return matching[0];
  if (keyed < 0 || identities[keyed].id !== previous.id) return undefined;
  return !previous.key.startsWith('position:') || matching.includes(keyed) ? keyed : undefined;
}

function isSameSeriesIdentity(first?: SeriesIdentity, second?: SeriesIdentity) {
  return first?.key === second?.key && first?.names === second?.names && first?.id === second?.id;
}

function getSeriesRenderKey(identity?: SeriesIdentity) {
  if (!identity) return undefined;
  return identity.key.startsWith('id:') || identity.key.startsWith('position:')
    ? identity.key
    : identity.names;
}

type PickerChoice = {
  output: SeriesIdentity;
  rowGroup: ContributorSeries['rowGroup'];
  view?: ContributorSeries['view'];
  horizontal?: SeriesIdentity;
};

function ChartPicker({operator, series, className, ...callbacks}: ContributorChartsProps) {
  const identities = getSeriesIdentities(series);
  const [choice, setChoice] = React.useState<PickerChoice>();
  const rememberedIndex = findSeriesIndex(identities, choice?.output);
  const activeIndex = rememberedIndex ?? 0;
  const current = series[activeIndex];
  if (!current) {
    if (choice) setChoice(undefined);
    return <p>No result series</p>;
  }
  const totalCount = current.validCount ?? current.totalCount;
  const output = identities[activeIndex];
  const activeChoice =
    choice && rememberedIndex !== undefined && choice.rowGroup === current.rowGroup
      ? choice
      : {output, rowGroup: current.rowGroup};
  const initial =
    current.view ??
    (current.categories
      ? 'categories'
      : current.columns !== undefined
        ? 'matrix'
        : getContributorColumnView(operator, current.field));
  const aligned =
    current.rowGroup !== undefined
      ? series.flatMap((candidate, row) =>
          row !== activeIndex &&
          candidate.rowGroup === current.rowGroup &&
          candidate.values.length === current.values.length
            ? [row]
            : []
        )
      : [];
  const canCompare = initial === 'scatter' || aligned.length > 0;
  const rememberedHorizontal = findSeriesIndex(identities, activeChoice.horizontal);
  const chosenHorizontal =
    rememberedHorizontal !== undefined && aligned.includes(rememberedHorizontal)
      ? rememberedHorizontal
      : undefined;
  const lostComparison = activeChoice.horizontal !== undefined && chosenHorizontal === undefined;
  const chosenView =
    lostComparison && activeChoice.view === 'scatter' ? undefined : activeChoice.view;
  const view =
    chosenView &&
    (chosenView === initial ||
      Object.hasOwn(CONTRIBUTOR_VIEWS, chosenView) ||
      (chosenView === 'matrix' && current.columns !== undefined) ||
      (chosenView === 'scatter' && canCompare))
      ? chosenView
      : initial;
  const horizontal = chosenHorizontal ?? (initial === 'scatter' ? undefined : aligned[0]);
  const retainedHorizontal = identities[(view === 'scatter' ? horizontal : chosenHorizontal) ?? -1];
  const retainedView = chosenView === view ? chosenView : undefined;
  if (
    activeChoice !== choice ||
    !isSameSeriesIdentity(activeChoice.output, output) ||
    activeChoice.view !== retainedView ||
    !isSameSeriesIdentity(activeChoice.horizontal, retainedHorizontal)
  ) {
    setChoice({
      ...activeChoice,
      output,
      view: retainedView,
      horizontal: retainedHorizontal
    });
  }
  return (
    <section
      className={`luma-contributor-charts ${className ?? ''}`}
      aria-label={`${operator.exportName} results`}
    >
      <div className="contributor-chart-header">
        {series.length > 1 ? (
          <select
            aria-label="Output series"
            value={activeIndex}
            onChange={event => {
              const index = Number(event.currentTarget.value);
              setChoice({output: identities[index], rowGroup: series[index].rowGroup});
            }}
          >
            {series.map(({label}, row) => (
              <option key={identities[row].key} value={row}>
                {label}
              </option>
            ))}
          </select>
        ) : (
          <strong>{current.label}</strong>
        )}
        {current.unit && <small>{current.unit}</small>}
        {current.values.length > 1 && (
          <select
            aria-label="Chart type"
            value={view}
            onChange={event =>
              setChoice({
                ...activeChoice,
                view: event.currentTarget.value as ContributorSeries['view']
              })
            }
          >
            {current.columns !== undefined && <option value="matrix">Matrix</option>}
            {canCompare && <option value="scatter">Relationship</option>}
            {Object.entries(CONTRIBUTOR_VIEWS).map(([key, label]) => (
              <option key={key} value={key}>
                {label}
              </option>
            ))}
          </select>
        )}
      </div>
      {view === 'scatter' && aligned.length > 0 && (
        <label className="contributor-axis">
          X axis
          <select
            aria-label="X axis"
            value={horizontal ?? ''}
            onChange={event => {
              const value = event.currentTarget.value;
              setChoice({
                ...activeChoice,
                horizontal: value === '' ? undefined : identities[Number(value)]
              });
            }}
          >
            {current.view === 'scatter' && <option value="">{current.xLabel}</option>}
            {aligned.map(row => (
              <option key={identities[row].key} value={row}>
                {series[row].label}
              </option>
            ))}
          </select>
        </label>
      )}
      {totalCount !== undefined && totalCount > current.values.length && (
        <strong>
          First {current.values.length} of {totalCount} rows
        </strong>
      )}
      <Chart
        key={JSON.stringify([
          getSeriesRenderKey(output),
          view === 'scatter' ? getSeriesRenderKey(identities[horizontal ?? -1]) : 'numeric'
        ])}
        horizontal={horizontal === undefined ? undefined : series[horizontal]}
        series={current}
        view={view}
        {...callbacks}
      />
    </section>
  );
}

export function ContributorCharts(props: ContributorChartsProps) {
  const issue = getContributorSeriesIssue(props.operator, props.series);
  if (issue) return <p role="alert">{issue}</p>;
  return <ChartPicker key={`${props.operator.package}:${props.operator.exportName}`} {...props} />;
}
