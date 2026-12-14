// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
/// <reference types="vite/client" />

'use client';

import * as React from 'react';
import {compareWithThreshold} from '../workspace/threshold';
import {BoxPlot} from '../charts/box-plot';
import {DistributionChart} from '../charts/distribution-chart';
import {
  getDistributionSelection,
  isSameDistributionSelection,
  type DistributionRange,
  type ResolveDistributionRange
} from '../charts/distribution';
import {RelationshipPlot} from '../charts/relationship-plot';
import {useInspection} from './use-inspection';
import {useRelationshipLag} from './relationship-lag';
import type {HostSpatialWeights} from '../statistics/spatial-lag';
import './inspection.css';

export type LinkedInspectorProps<Values extends ArrayLike<number> = readonly number[]> = {
  columns: readonly {key: string; values: Values}[];
  rows: readonly number[];
  /** Rows matching all filters except this inspector's range filter. */
  rowsWithoutRange?: readonly number[];
  field: string;
  colors: readonly string[];
  breaks: readonly number[];
  /** Preserve class cuts already calculated from observations. */
  breaksAreComputed?: boolean;
  range: DistributionRange | null;
  /** Resolve user bounds against the precision of the source column and original rows. */
  resolveRange?: ResolveDistributionRange;
  /** Null clears the range and supersedes any outstanding range request. */
  onRangeChange: (range: DistributionRange | null) => void;
  selected: number | null;
  onSelect: (row: number | null) => void;
  onHover: (row: number | null) => void;
  labels: readonly string[];
  /** Optional host topology for the full, unfiltered row space. */
  spatialWeights?: HostSpatialWeights;
};

const TABS = ['Distribution', 'Relationship', 'Quartiles'] as const;
const NUMBER = new Intl.NumberFormat('en-US', {maximumSignificantDigits: 6});
const VISUALLY_HIDDEN: React.CSSProperties = {
  position: 'absolute',
  width: 1,
  height: 1,
  overflow: 'hidden',
  clipPath: 'inset(50%)',
  whiteSpace: 'nowrap'
};

function format(value: number) {
  if (!Number.isFinite(value)) return '—';
  const magnitude = Math.abs(value);
  return magnitude >= 1e10 || (magnitude > 0 && magnitude < 1e-5)
    ? value.toExponential(5)
    : NUMBER.format(value);
}

function isSameRange(left: DistributionRange | null, right: DistributionRange | null) {
  return left?.[0] === right?.[0] && left?.[1] === right?.[1];
}

// RelationshipPlot reports array indices. Mask the horizontal axis only, so
// its finite-pair check keeps the original row IDs on both axes and callbacks.
function getVisibleRelationshipValues(values: ArrayLike<number>, rows: readonly number[]) {
  const horizontal = new Float64Array(values.length).fill(NaN);
  for (const row of rows) {
    const value = values[row];
    if (Number.isFinite(value)) horizontal[row] = value;
  }
  return horizontal;
}

type RelationshipStyle = Pick<
  LinkedInspectorProps,
  'rows' | 'colors' | 'breaks' | 'resolveRange' | 'breaksAreComputed'
>;

function getRelationshipFills(
  values: ArrayLike<number>,
  {rows, colors, breaks, breaksAreComputed}: RelationshipStyle
) {
  const fills = new Array<string>(values.length);
  for (const row of rows) {
    const value = values[row];
    if (!Number.isFinite(value)) continue;
    let index = 0;
    while (index < breaks.length) {
      const threshold = breaks[index];
      if (!(breaksAreComputed ? value >= threshold : compareWithThreshold(value, '>=', threshold)))
        break;
      index++;
    }
    fills[row] = colors[Math.min(index, colors.length - 1)] ?? '#3455dc';
  }
  return fills;
}

export function getRelationshipSeries(values: ArrayLike<number>, style: RelationshipStyle) {
  return {
    horizontal: getVisibleRelationshipValues(values, style.rows),
    fills: getRelationshipFills(values, style)
  };
}

const SPATIAL_LAG = Symbol('Spatial lag');
type Comparison = string | typeof SPATIAL_LAG | null;

function Relationship({
  values,
  inspector,
  second,
  setSecond
}: {
  values: ArrayLike<number>;
  inspector: LinkedInspectorProps<ArrayLike<number>>;
  second: Comparison;
  setSecond: (key: Comparison) => void;
}) {
  const {
    field,
    columns,
    rows,
    colors,
    breaks,
    breaksAreComputed,
    resolveRange,
    selected,
    onSelect,
    onHover,
    labels,
    spatialWeights
  } = inspector;
  const [hovered, setHovered] = React.useState<number | null>(null);
  const alternatives = columns.filter(column => column.key !== field);
  const column = alternatives.find(item => item.key === second) ?? alternatives[0];
  const horizontal = React.useMemo(
    () => getVisibleRelationshipValues(values, rows),
    [values, rows]
  );
  const compareLag = Boolean(spatialWeights && (second === SPATIAL_LAG || !column));
  const comparisonSource = compareLag ? spatialWeights : column?.values;
  const datasetKey = React.useMemo(() => ({values, comparisonSource}), [values, comparisonSource]);
  const lag = useRelationshipLag(values, horizontal, compareLag ? spatialWeights : undefined, rows);
  const completedLag = React.useMemo(
    () =>
      lag.values && {
        datasetKey,
        horizontal,
        vertical: lag.values,
        rows,
        engine: lag.engineDescription ?? lag.engine,
        diagnostic: lag.diagnostic
      },
    [datasetKey, horizontal, lag.values, rows, lag.engineDescription, lag.engine, lag.diagnostic]
  );
  const [previousLag, setPreviousLag] = React.useState(completedLag);
  React.useLayoutEffect(() => {
    setPreviousLag(
      previous => completedLag ?? (previous?.datasetKey === datasetKey ? previous : undefined)
    );
  }, [completedLag, datasetKey]);

  // Keep the same completed pair while a new visibility mask is in flight.
  // Combining the old lag with the new horizontal mask would show mismatched data.
  const displayedLag =
    completedLag ??
    (lag.pending && previousLag?.datasetKey === datasetKey ? previousLag : undefined);
  const plottedHorizontal = displayedLag?.horizontal ?? horizontal;
  const vertical = compareLag ? displayedLag?.vertical : column?.values;
  const plottedRows = displayedLag?.rows ?? rows;
  const fills = React.useMemo(
    () =>
      getRelationshipFills(values, {
        rows: plottedRows,
        colors,
        breaks,
        resolveRange,
        breaksAreComputed
      }),
    [values, plottedRows, colors, breaks, resolveRange, breaksAreComputed]
  );
  const active = hovered ?? selected;
  if (!compareLag && !column) return <p>Choose a dataset with two numeric fields to compare.</p>;
  function pointLabel(row: number | null) {
    return row !== null &&
      Number.isFinite(plottedHorizontal[row]) &&
      Number.isFinite(vertical?.[row])
      ? labels[row] || `Row ${row + 1}`
      : undefined;
  }
  return (
    <>
      <label>
        Compare with
        <select
          value={compareLag ? -1 : alternatives.indexOf(column)}
          onChange={event => {
            const index = Number(event.target.value);
            setSecond(index === -1 ? SPATIAL_LAG : alternatives[index].key);
          }}
        >
          {alternatives.map((item, index) => (
            <option key={item.key} value={index}>
              {item.key}
            </option>
          ))}
          {spatialWeights && <option value={-1}>Spatial lag (neighbor mean)</option>}
        </select>
      </label>
      {compareLag && (
        <p>
          Only visible neighbors with finite values and positive weights contribute.
          {displayedLag?.engine &&
            ' · ' + (displayedLag.diagnostic ? 'CPU fallback' : displayedLag.engine)}
        </p>
      )}
      {compareLag && lag.pending && <p role="status">Calculating neighbor means…</p>}
      {displayedLag?.diagnostic && <p role="status">{displayedLag.diagnostic.message}</p>}
      {vertical && (
        <RelationshipPlot
          key={compareLag ? 'lag' : `field-${column.key}`}
          xValues={plottedHorizontal}
          yValues={vertical}
          datasetKey={datasetKey}
          pending={compareLag && lag.pending}
          xLabel={field}
          yLabel={compareLag ? `Neighbor mean of ${field}` : column.key}
          labels={labels}
          showStatistics
          colors={fills}
          selected={selected}
          onSelect={onSelect}
          onHover={row => {
            setHovered(row);
            onHover(row);
          }}
        />
      )}
      <p>{pointLabel(active) ?? 'Hover or select a point to locate it on the map.'}</p>
      <span role="status" style={VISUALLY_HIDDEN}>
        {pointLabel(selected)}
      </span>
    </>
  );
}

export function LinkedInspector(props: LinkedInspectorProps<ArrayLike<number>>) {
  const {
    columns,
    field,
    rows,
    rowsWithoutRange,
    range,
    resolveRange,
    onRangeChange,
    colors,
    breaks,
    breaksAreComputed
  } = props;
  const [tab, setTab] = React.useState(0);
  const [second, setSecond] = React.useState<Comparison>(null);
  const [brushPopulation, setBrushPopulation] = React.useState<{
    field: string;
    source: ArrayLike<number>;
    rows: readonly number[];
    committed: DistributionRange | null;
    requested: DistributionRange | null;
  } | null>(null);
  const identifier = React.useId();
  const source = columns.find(column => column.key === field)?.values;
  const currentBrush =
    brushPopulation?.field === field &&
    brushPopulation.source === source &&
    (isSameRange(range, brushPopulation.committed) || isSameRange(range, brushPopulation.requested))
      ? brushPopulation
      : null;
  const committedRequest = currentBrush && isSameRange(range, currentBrush.requested);
  // Older hosts only supply filtered rows. Retain the population that produced
  // their brush until the controlled range catches up, including an asynchronous clear.
  const referenceRows =
    rowsWithoutRange ?? (!range && committedRequest ? rows : (currentBrush?.rows ?? rows));
  const referenceValues = React.useMemo(
    () => (source ? referenceRows.map(row => source[row]) : []),
    [source, referenceRows]
  );
  const resolveReferenceRange = React.useCallback(
    (bounds: DistributionRange) => getDistributionSelection(source, bounds, resolveRange),
    [source, resolveRange]
  );
  const selection = React.useMemo(
    () => range && resolveReferenceRange(range),
    [range, resolveReferenceRange]
  );
  const showQuartiles = tab === 2;
  const {summary, referenceSummary, gpu, diagnostic} = useInspection(
    source,
    rows,
    referenceRows,
    referenceValues,
    showQuartiles
  );
  React.useLayoutEffect(() => {
    if (!brushPopulation) return;
    if (rowsWithoutRange || !currentBrush || (committedRequest && !range)) {
      setBrushPopulation(null);
    } else if (committedRequest && !isSameRange(currentBrush.committed, range)) {
      setBrushPopulation({...currentBrush, committed: range});
    }
  }, [brushPopulation, rowsWithoutRange, currentBrush, committedRequest, range]);

  function changeRange(next: DistributionRange | null) {
    if (!rowsWithoutRange && source) {
      setBrushPopulation({field, source, rows: referenceRows, committed: range, requested: next});
    }
    onRangeChange(next);
  }

  return (
    <aside className="luma-linked-inspector" aria-label="Linked analysis">
      <header>
        <strong title={field}>{field || 'Analysis'}</strong>
        <span>
          {rows.length.toLocaleString('en-US')} {rows.length === 1 ? 'row' : 'rows'}
        </span>
      </header>
      <div role="tablist" aria-label="Analysis view">
        {TABS.map((name, index) => (
          <button
            key={name}
            id={`${identifier}-${index}`}
            type="button"
            role="tab"
            aria-controls={identifier}
            aria-selected={tab === index}
            tabIndex={tab === index ? 0 : -1}
            onClick={() => setTab(index)}
            onKeyDown={event => {
              const offset = event.key === 'ArrowLeft' ? -1 : event.key === 'ArrowRight' ? 1 : 0;
              if (!offset && event.key !== 'Home' && event.key !== 'End') return;
              event.preventDefault();
              const next =
                event.key === 'Home'
                  ? 0
                  : event.key === 'End'
                    ? TABS.length - 1
                    : (index + TABS.length + offset) % TABS.length;
              setTab(next);
              event.currentTarget.parentElement?.querySelectorAll('button')[next].focus();
            }}
          >
            {name}
          </button>
        ))}
      </div>
      {range && (
        <div className="lli-filter">
          <span>
            {String(range[0])} – {String(range[1])}
          </span>
          <button type="button" onClick={() => changeRange(null)}>
            Clear filter
          </button>
        </div>
      )}
      <div role="tabpanel" id={identifier} aria-labelledby={`${identifier}-${tab}`}>
        {!source ? (
          <p>Choose a numeric field.</p>
        ) : (
          <>
            {tab === 0 && (
              <>
                <DistributionChart
                  label={field}
                  datasetKey={source}
                  values={referenceValues}
                  sourceRows={referenceRows}
                  range={range}
                  resolveRange={resolveReferenceRange}
                  onRangeChange={changeRange}
                  colors={colors}
                  breaks={breaks}
                  breaksAreComputed={breaksAreComputed}
                />
                <p>Drag across bars or use Shift and the arrow keys to filter the map.</p>
              </>
            )}
            {tab === 1 && (
              <Relationship
                values={source}
                inspector={props}
                second={second}
                setSecond={setSecond}
              />
            )}
            {showQuartiles && referenceSummary && (
              <div className="lli-quartiles">
                <BoxPlot
                  label={field}
                  summary={referenceSummary}
                  range={range}
                  isRangeSelected={bounds =>
                    selection !== null &&
                    isSameDistributionSelection(
                      referenceValues,
                      referenceRows,
                      selection,
                      resolveReferenceRange(bounds)
                    )
                  }
                  onRangeChange={changeRange}
                  formatTick={format}
                />
              </div>
            )}
          </>
        )}
      </div>
      {source && !summary && <p role="status">Calculating statistics…</p>}
      {gpu && <p>WebGPU · float32 moments</p>}
      {diagnostic && (
        <p role="status">
          {gpu || !summary ? 'Showing CPU reference quartiles.' : 'Showing CPU statistics.'}{' '}
          {diagnostic.message}
        </p>
      )}
      {summary && (
        <dl>
          {Object.entries({
            Count: summary.count,
            Missing: summary.missingCount,
            Mean: summary.mean,
            Median: summary.median,
            'Std. deviation': summary.standardDeviation,
            IQR: summary.interquartileRange,
            Minimum: summary.min,
            Maximum: summary.max
          }).map(([name, value]) => (
            <div key={name}>
              <dt>{name}</dt>
              <dd title={Number.isFinite(value) ? String(value) : undefined}>{format(value)}</dd>
            </div>
          ))}
        </dl>
      )}
    </aside>
  );
}
