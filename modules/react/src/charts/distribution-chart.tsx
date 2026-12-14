// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

'use client';

import * as React from 'react';
import {compareWithThreshold} from '../workspace/threshold';
import {
  getBinRange,
  getDistributionBins,
  getDistributionSelection,
  getSelectedDistributionBins,
  isSameDistributionSelection,
  type DistributionRange,
  type ResolveDistributionRange
} from './distribution';

export type DistributionChartProps = {
  values: ArrayLike<number>;
  range: DistributionRange | null;
  /** Compare the controlled range against exact observation bounds. */
  exact?: boolean;
  /** Null clears the range and supersedes any outstanding range request. */
  onRangeChange: (range: DistributionRange | null) => void;
  /** Resolve user bounds using the same precision policy as the host filter. */
  resolveRange?: ResolveDistributionRange;
  /** Original row index for each value in a projected population. */
  sourceRows?: readonly number[];
  colors: readonly string[];
  breaks: readonly number[];
  /** Preserve class cuts already calculated from observations. */
  breaksAreComputed?: boolean;
  label: string;
  /** Identity of the source, independent of filtering or new array wrappers. */
  datasetKey?: object | string | number | symbol;
  formatTick?: (value: number) => string;
  /** Format an exact bin endpoint in its accessible label. Defaults to the numeric value. */
  formatInterval?: (value: number) => string;
  bins?: number;
};

type Drag = {pointerId: number; start: number; end: number};

const TOP = 9;
const PLOT_HEIGHT = 125;
const BASELINE = TOP + PLOT_HEIGHT;
const HEIGHT = BASELINE + 21;
const INK = '#374151';
const COUNT_FORMAT = new Intl.NumberFormat('en-US', {
  notation: 'compact',
  maximumFractionDigits: 1
});

function getCountStep(peak: number) {
  const target = Math.max(1, peak / 4);
  const unit = 10 ** Math.floor(Math.log10(target));
  return unit * ([1, 2, 5].find(step => step * unit >= target) ?? 10);
}

function getPointerBin(event: React.PointerEvent<SVGRectElement>, start: number, count: number) {
  const {left, width} = event.currentTarget.getBoundingClientRect();
  const index = start + Math.floor((event.clientX - left) / width);
  return Math.max(0, Math.min(count - 1, index));
}

export function DistributionChart({
  values,
  range,
  exact,
  onRangeChange,
  resolveRange,
  sourceRows,
  colors,
  breaks,
  breaksAreComputed = false,
  label,
  datasetKey,
  formatTick,
  formatInterval = String,
  bins = 24
}: DistributionChartProps) {
  const histogram = React.useMemo(() => getDistributionBins(values, bins), [values, bins]);
  const chart = React.useRef<SVGSVGElement>(null);
  const targets = React.useRef<(SVGRectElement | null)[]>([]);
  const anchor = React.useRef<number | null>(null);
  const pendingRange = React.useRef<DistributionRange | null | undefined>(undefined);
  const [width, setWidth] = React.useState(280);
  const [hovered, setHovered] = React.useState<number | null>(null);
  const [focused, setFocused] = React.useState<number | null>(null);
  const [drag, setDrag] = React.useState<Drag | null>(null);

  React.useLayoutEffect(() => {
    const observer = new ResizeObserver(([entry]) => setWidth(entry.contentRect.width));
    observer.observe(chart.current!);
    return () => observer.disconnect();
  }, []);

  const peak = histogram.reduce((largest, bin) => Math.max(largest, bin.count), 0);
  const step = getCountStep(peak);
  const rows = Math.max(1, Math.ceil(peak / step));
  const left = 10 + COUNT_FORMAT.format(rows * step).length * 6;
  const plotWidth = Math.max(1, width - left - 6);
  const count = histogram.length;
  const binWidth = plotWidth / Math.max(1, count);
  const minimum = histogram[0]?.lower ?? 0;
  const maximum = histogram[count - 1]?.upper ?? 0;
  // Equal-width bins are defined by their extent and count. Counts and the
  // identity of the observations array can change during an active gesture.
  React.useLayoutEffect(() => {
    anchor.current = null;
    setDrag(null);
    setHovered(null);
  }, [datasetKey, label, count, minimum, maximum]);
  const rangeLower = range?.[0];
  const rangeUpper = range?.[1];
  React.useLayoutEffect(() => {
    pendingRange.current = undefined;
  }, [datasetKey, label, rangeLower, rangeUpper, exact]);
  const selection = React.useMemo(
    () =>
      range &&
      (exact ? {bounds: range, exact} : getDistributionSelection(values, range, resolveRange)),
    [values, range, exact, resolveRange]
  );
  const selectedBins = React.useMemo(
    () => selection && getSelectedDistributionBins(values, histogram, selection),
    [values, histogram, selection]
  );
  const tickLabels = React.useMemo(() => {
    if (formatTick) return [...histogram.map(bin => formatTick(bin.lower)), formatTick(maximum)];
    const magnitude = Math.max(Math.abs(minimum), Math.abs(maximum));
    const relativeScale = maximum > minimum ? (magnitude / (maximum - minimum)) * count : 1;
    const precision = Math.min(17, Math.max(4, 2 + Math.ceil(Math.log10(relativeScale))));
    const labels = new Array<string>(count + 1);
    labels[count] = String(maximum);
    let nextObservation = Infinity;
    for (let edge = count - 1; edge > 0; edge--) {
      const boundary = histogram[edge].lower;
      nextObservation = Math.min(nextObservation, histogram[edge].min);
      const rounded = Number(boundary.toPrecision(precision));
      // The previous nonempty bin's maximum and the next one's minimum
      // constrain rounding in opposite directions.
      labels[edge] = String(
        Number.isFinite(rounded) && rounded <= nextObservation ? rounded : boundary
      );
    }
    labels[0] = String(minimum);
    let previousObservation = -Infinity;
    for (let edge = 1; edge < count; edge++) {
      previousObservation = Math.max(previousObservation, histogram[edge - 1].max);
      if (Number(labels[edge]) <= previousObservation) labels[edge] = String(histogram[edge].lower);
    }
    return labels;
  }, [histogram, count, minimum, maximum, formatTick]);
  const labelLength = tickLabels.reduce((longest, label) => Math.max(longest, label.length), 0);
  const tickSpacing = Math.max(60, 7 * labelLength);
  const tickCount = Math.min(count, Math.max(1, Math.floor(plotWidth / tickSpacing)));
  const tickEdges = React.useMemo(() => {
    if (!tickCount) return [];
    const seen = new Set<string>();
    const edges: number[] = [];
    for (let index = 0; index <= tickCount; index++) {
      const edge = Math.round((index * count) / tickCount);
      const label = tickLabels[edge];
      // Keep the endpoint if an interior tick formats to the same text.
      if (seen.has(label) || (edge > 0 && edge < count && label === tickLabels[count])) continue;
      seen.add(label);
      edges.push(edge);
    }
    return edges;
  }, [count, tickCount, tickLabels]);
  const active = drag?.end ?? hovered ?? focused;
  const activeCount =
    active === null ? undefined : histogram[active]?.count.toLocaleString('en-US');
  const tabStop = focused !== null && focused < count ? focused : 0;
  const tooltipWidth = 16 + (activeCount?.length ?? 0) * 7;

  function requestRange(next: DistributionRange | null) {
    pendingRange.current = next?.[0] === rangeLower && next?.[1] === rangeUpper ? undefined : next;
    onRangeChange(next);
  }

  function select(start: number, end: number, toggle: boolean) {
    const next = getBinRange(histogram, start, end);
    if (!next) return;
    const unchanged =
      toggle &&
      selection &&
      isSameDistributionSelection(
        values,
        sourceRows,
        selection,
        getDistributionSelection(values, next, resolveRange)
      );
    requestRange(unchanged ? null : next);
  }

  function handleKey(event: React.KeyboardEvent<SVGRectElement>, index: number) {
    if (event.key === 'Escape') {
      anchor.current = null;
      const rangeToClear = pendingRange.current === undefined ? range : pendingRange.current;
      if (drag) setDrag(null);
      else if (rangeToClear) requestRange(null);
      else return;
    } else if (event.key === 'Enter' || event.key === ' ') {
      anchor.current = index;
      if (!event.repeat) select(index, index, true);
    } else {
      let next: number;
      switch (event.key) {
        case 'ArrowLeft':
          next = Math.max(0, index - 1);
          break;
        case 'ArrowRight':
          next = Math.min(count - 1, index + 1);
          break;
        case 'Home':
          next = 0;
          break;
        case 'End':
          next = count - 1;
          break;
        default:
          return;
      }
      setHovered(null);
      targets.current[next]?.focus();
      if (event.shiftKey) {
        anchor.current ??= index;
        select(anchor.current, next, false);
      } else {
        anchor.current = next;
      }
    }
    event.preventDefault();
  }

  return (
    <svg
      ref={chart}
      width="100%"
      height={HEIGHT}
      role="group"
      aria-label={label}
      style={{display: 'block', background: 'white', fontSize: 10.5, userSelect: 'none'}}
      fill={INK}
    >
      <desc>
        {count
          ? 'Drag across bins or use Left and Right to move, Shift to extend, Enter or Space to select, and Escape to clear.'
          : 'No finite values'}
      </desc>
      {!count && (
        <text x="50%" y="50%" textAnchor="middle">
          No finite values
        </text>
      )}
      {count > 0 && (
        <g aria-hidden="true">
          {Array.from({length: rows + 1}, (_, index) => {
            const position = BASELINE - (index * PLOT_HEIGHT) / rows;
            return (
              <g key={index} transform={`translate(0 ${position})`}>
                <line
                  x1={left}
                  x2={left + plotWidth}
                  stroke={index ? '#dce1e6' : '#a6afb9'}
                  strokeDasharray={index ? '3 3' : undefined}
                />
                <text x={left - 5} y={3.5} textAnchor="end">
                  {COUNT_FORMAT.format(index * step)}
                </text>
              </g>
            );
          })}
          {minimum === maximum ? (
            <text x={left + plotWidth / 2} y={BASELINE + 15} textAnchor="middle">
              {tickLabels[0]}
            </text>
          ) : (
            tickEdges.map(edge => {
              const alignment = edge === 0 ? 'start' : edge === count ? 'end' : 'middle';
              return (
                <g key={edge} transform={`translate(${left + edge * binWidth} ${BASELINE})`}>
                  <line y2={4} stroke="#a6afb9" />
                  <text y={15} textAnchor={alignment}>
                    {tickLabels[edge]}
                  </text>
                </g>
              );
            })
          )}
        </g>
      )}
      {histogram.map((bin, index) => {
        const selected = drag
          ? index >= Math.min(drag.start, drag.end) && index <= Math.max(drag.start, drag.end)
          : (selectedBins?.has(index) ?? false);
        const height = (bin.count * PLOT_HEIGHT) / (rows * step);
        const gap = Math.min(1.5, binWidth / 4);
        let color = 0;
        while (
          color < breaks.length &&
          (breaksAreComputed
            ? bin.midpoint >= breaks[color]
            : compareWithThreshold(bin.midpoint, '>=', breaks[color]))
        )
          color++;
        // A rounded endpoint can exclude an observation that belongs to this bin.
        const lower = formatInterval(bin.lower);
        const upper = formatInterval(bin.upper);
        const interval =
          bin.lower === bin.upper
            ? lower
            : `${lower} to ${index === count - 1 ? '' : 'under '}${upper}`;
        return (
          <g key={index} transform={`translate(${left + index * binWidth} 0)`}>
            {selected && <rect y={TOP} width={binWidth} height={PLOT_HEIGHT} fill="#e9eef3" />}
            <rect
              x={gap / 2}
              y={BASELINE - height}
              width={binWidth - gap}
              height={height}
              fill={colors[Math.min(color, colors.length - 1)] ?? INK}
              opacity={(range || drag) && !selected ? 0.28 : 1}
            />
            <rect
              ref={element => {
                targets.current[index] = element;
              }}
              role="button"
              aria-label={`${interval}: ${bin.count} ${bin.count === 1 ? 'value' : 'values'}`}
              aria-pressed={selected}
              aria-disabled={!bin.count}
              tabIndex={index === tabStop ? 0 : -1}
              y={TOP}
              width={binWidth}
              height={PLOT_HEIGHT}
              fill="transparent"
              stroke={index === active || index === focused ? INK : 'none'}
              style={{cursor: 'crosshair', touchAction: 'none'}}
              onFocus={event => {
                if (event.currentTarget.matches(':focus-visible')) setFocused(index);
              }}
              onBlur={() => setFocused(null)}
              onKeyDown={event => handleKey(event, index)}
              onClick={event => {
                if (event.detail === 0) select(index, index, true);
              }}
              onPointerEnter={() => setHovered(index)}
              onPointerLeave={() => setHovered(null)}
              onPointerDown={event => {
                if (!event.isPrimary || event.button !== 0) return;
                event.currentTarget.setPointerCapture(event.pointerId);
                event.currentTarget.focus();
                anchor.current = index;
                setDrag({pointerId: event.pointerId, start: index, end: index});
              }}
              onPointerMove={event => {
                if (drag?.pointerId !== event.pointerId) return;
                const end = getPointerBin(event, index, count);
                if (end !== drag.end) setDrag({...drag, end});
              }}
              onPointerUp={event => {
                if (drag?.pointerId !== event.pointerId) return;
                setDrag(null);
                const end = getPointerBin(event, index, count);
                select(drag.start, end, drag.start === end);
              }}
              onPointerCancel={() => setDrag(null)}
              onLostPointerCapture={() => setDrag(null)}
            />
          </g>
        );
      })}
      {active !== null && activeCount && (
        <g
          aria-hidden="true"
          pointerEvents="none"
          transform={`translate(${left + (active < count / 2 ? plotWidth - tooltipWidth - 4 : 4)} ${TOP + 3})`}
        >
          <rect width={tooltipWidth} height={19} rx={3} fill={INK} />
          <text x={tooltipWidth / 2} y={13} fill="white" textAnchor="middle">
            {activeCount}
          </text>
        </g>
      )}
    </svg>
  );
}
