// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

'use client';

import * as React from 'react';
import {formatRelationshipValue, getRelationship} from './relationship';
import {createRelationshipPicker, RelationshipCanvas} from './relationship-canvas';

export type RelationshipPlotProps = {
  xValues: ArrayLike<number>;
  yValues: ArrayLike<number>;
  xLabel: string;
  yLabel: string;
  colors: readonly string[];
  selected: number | null;
  onSelect: (index: number | null) => void;
  onHover?: (index: number | null) => void;
  /** Stable identity for the original rows when the plotted arrays change with a visibility mask. */
  datasetKey?: object | string | number | symbol;
  /** The current marks are a completed result while a replacement is being calculated. */
  pending?: boolean;
  /** Include rank correlation and regression diagnostics for the plotted pairs. */
  showStatistics?: boolean;
  /** Optional feature names indexed by original row. */
  labels?: readonly string[];
};

const ACCENT = '#3455dc';
const HEIGHT = 150;
const CANVAS_POINT_COUNT = 1024;
const ELLIPSIS: React.CSSProperties = {
  whiteSpace: 'nowrap',
  overflow: 'hidden',
  textOverflow: 'ellipsis'
};

function horizontalPosition(fraction: number) {
  return `${fraction * 100}%`;
}

function verticalPosition(fraction: number) {
  return (1 - fraction) * HEIGHT;
}

function axisLabel(label: string, origin: number) {
  return origin ? `Δ ${label} (from ${origin})` : label;
}

function renderValue(label: string, value: number, origin: number) {
  return (
    <div style={{display: 'flex', justifyContent: 'space-between', gap: 6}}>
      <span style={{...ELLIPSIS, color: '#cbd5e1'}}>{label}</span>
      {origin ? String(value) : formatRelationshipValue(value, 7)}
    </div>
  );
}

type RelationshipMarksProps = Pick<
  RelationshipPlotProps,
  'xValues' | 'yValues' | 'xLabel' | 'yLabel' | 'colors' | 'labels'
> & {
  group: React.RefObject<SVGGElement | null>;
  points: ReturnType<typeof getRelationship>['points'];
  selectedIndex: number | undefined;
  tabStop: number;
};

const RelationshipMarks = React.memo(function RelationshipMarks({
  group,
  points,
  selectedIndex,
  tabStop,
  xValues,
  yValues,
  xLabel,
  yLabel,
  labels,
  colors
}: RelationshipMarksProps) {
  return (
    <g ref={group} style={{cursor: 'pointer'}}>
      {points.map(({index, horizontal, vertical}, offset) => (
        <circle
          key={index}
          data-point-offset={offset}
          role="button"
          aria-pressed={selectedIndex === index}
          aria-label={`${labels?.[index] || `Row ${index + 1}`}, ${xLabel}: ${xValues[index]}, ${yLabel}: ${yValues[index]}`}
          tabIndex={offset === tabStop ? 0 : -1}
          cx={horizontalPosition(horizontal)}
          cy={verticalPosition(vertical)}
          r="3.5"
          fill={colors[index]}
          fillOpacity={selectedIndex === undefined ? 0.84 : 0.42}
          stroke="transparent"
          strokeWidth="6"
        />
      ))}
    </g>
  );
});

export function RelationshipPlot({
  xValues,
  yValues,
  xLabel,
  yLabel,
  colors,
  selected,
  onSelect,
  onHover,
  datasetKey,
  pending = false,
  showStatistics = false,
  labels
}: RelationshipPlotProps) {
  const {points, horizontalAxis, verticalAxis, fit, summary} = React.useMemo(
    () => getRelationship(xValues, yValues, showStatistics),
    [xValues, yValues, showStatistics]
  );
  const pointOffsets = React.useMemo(
    () => new Map(points.map((point, offset) => [point.index, offset])),
    [points]
  );
  const pick = React.useMemo(
    () => (points.length >= CANVAS_POINT_COUNT ? createRelationshipPicker(points) : null),
    [points]
  );
  const defaultDatasetKey = React.useMemo(() => ({xValues, yValues}), [xValues, yValues]);
  const dataset = datasetKey ?? defaultDatasetKey;
  const [showTrend, setShowTrend] = React.useState(false);
  const [active, setActive] = React.useState<{dataset: typeof dataset; index: number} | null>(null);
  const reportedPoint = React.useRef(active);
  const pointGroup = React.useRef<SVGGElement>(null);
  const previousTabStop = React.useRef<Element | null>(null);
  const pendingFocus = React.useRef<
    {dataset: typeof dataset; index: number; element: Element} | undefined
  >(undefined);
  const clipId = React.useId();
  const selectedOffset = selected === null ? undefined : pointOffsets.get(selected);
  const activeOffset = active?.dataset === dataset ? pointOffsets.get(active.index) : undefined;
  const selectedPoint = selectedOffset === undefined ? undefined : points[selectedOffset];
  const activePoint = activeOffset === undefined ? undefined : points[activeOffset];
  const baseTabStop = selectedOffset ?? 0;
  const tabStop = activeOffset ?? baseTabStop;
  const focusedIndex = points[tabStop]?.index;
  const clearActive = React.useEffectEvent(() => {
    if (reportedPoint.current) {
      reportedPoint.current = null;
      onHover?.(null);
    }
  });
  React.useLayoutEffect(() => {
    if (active && activeOffset === undefined) {
      setActive(null);
      clearActive();
    }
  }, [active, activeOffset]);
  React.useLayoutEffect(() => () => clearActive(), []);
  const horizontalLabel = axisLabel(xLabel, horizontalAxis.origin);
  const verticalLabel = axisLabel(yLabel, verticalAxis.origin);
  const tickWidth = 6 * Math.max(2, ...horizontalAxis.ticks.map(tick => tick.label.length));
  const left = 24 + 6 * Math.max(2, ...verticalAxis.ticks.map(tick => tick.label.length));
  const right = 3 + tickWidth / 2;
  const sparseLabels = (tickWidth + 6) * (horizontalAxis.ticks.length - 1) > 265 - left - right;
  const trendVisible = Boolean(fit && showTrend);
  const rowLabel = (index: number) => labels?.[index] || `Row ${index + 1}`;

  function renderMarker(point: (typeof points)[number], stroke: string) {
    const centerX = horizontalPosition(point.horizontal);
    const centerY = verticalPosition(point.vertical);
    return (
      <g pointerEvents="none" aria-hidden="true">
        <circle cx={centerX} cy={centerY} r="6.5" fill="white" stroke={stroke} strokeWidth="1.8" />
        <circle cx={centerX} cy={centerY} r="4.3" fill={colors[point.index]} />
      </g>
    );
  }

  // Move the roving tab stop directly so hover changes only the previous and next targets.
  React.useLayoutEffect(() => {
    if (pick) {
      previousTabStop.current = null;
      return;
    }
    const children = pointGroup.current?.children;
    const base = children?.item(baseTabStop);
    const next = children?.item(tabStop) ?? null;
    if (base !== next) base?.setAttribute('tabindex', '-1');
    if (previousTabStop.current !== next) previousTabStop.current?.setAttribute('tabindex', '-1');
    next?.setAttribute('tabindex', '0');
    previousTabStop.current = next;
  }, [baseTabStop, tabStop, points, pick]);

  React.useLayoutEffect(() => {
    const group = pointGroup.current;
    const ownerDocument = group?.ownerDocument;
    const focused = ownerDocument?.activeElement;
    if (pending) {
      const offset =
        focused?.parentNode === group ? focused?.getAttribute('data-point-offset') : null;
      const point = offset == null ? undefined : points[Number(offset)];
      if (focused && point) pendingFocus.current = {dataset, index: point.index, element: focused};
      return;
    }
    const previous = pendingFocus.current;
    // The completed plot may switch renderers, replacing the focused mark.
    // Preserve the original row if it survived and focus has stayed with the chart.
    if (
      previous?.dataset === dataset &&
      group &&
      ownerDocument &&
      focused === ownerDocument.body &&
      !previous.element.isConnected
    ) {
      const offset = pointOffsets.get(previous.index);
      const replacement = offset === undefined ? null : group.children.item(pick ? 0 : offset);
      (replacement as SVGElement | null)?.focus({preventScroll: true});
    }
    pendingFocus.current = undefined;
  }, [dataset, pending, pick, pointOffsets, points]);

  function highlight(index: number | null) {
    const previous = reportedPoint.current;
    if (
      index === null ? previous === null : previous?.dataset === dataset && previous.index === index
    )
      return;
    const next = index === null ? null : {dataset, index};
    reportedPoint.current = next;
    setActive(next);
    onHover?.(index);
  }

  function toggleSelection(index: number) {
    onSelect(index === selected ? null : index);
  }

  function getPointOffset(target: EventTarget | null) {
    if (!(target instanceof Element) || target.parentNode !== pointGroup.current) return undefined;
    const value = target.getAttribute('data-point-offset');
    return value === null ? undefined : Number(value);
  }

  function highlightTarget(target: EventTarget) {
    if (pending) return;
    const offset = getPointOffset(target);
    if (offset === undefined) return;
    const previous = pendingFocus.current;
    highlight(
      previous?.dataset === dataset && !previous.element.isConnected
        ? previous.index
        : points[offset].index
    );
  }

  function pointerOffset(event: React.MouseEvent<SVGSVGElement>) {
    return pick
      ? pick(event.currentTarget.getBoundingClientRect(), event.clientX, event.clientY)
      : getPointOffset(event.target);
  }

  function highlightPointer(event: React.PointerEvent<SVGSVGElement>) {
    if (pending) return;
    const offset = pointerOffset(event);
    if (offset !== undefined) highlight(points[offset].index);
    else if (pick) highlight(null);
  }

  function handleKey(event: React.KeyboardEvent<SVGSVGElement>) {
    if (pending && event.key !== 'Escape') return;
    const offset = getPointOffset(event.target);
    if (offset === undefined) return;
    let next = offset;
    switch (event.key) {
      case 'ArrowRight':
      case 'ArrowDown':
        next = Math.min(points.length - 1, offset + 1);
        break;
      case 'ArrowLeft':
      case 'ArrowUp':
        next = Math.max(0, offset - 1);
        break;
      case 'Home':
        next = 0;
        break;
      case 'End':
        next = points.length - 1;
        break;
      case 'Enter':
      case ' ':
        if (!event.repeat) toggleSelection(points[offset].index);
        break;
      case 'Escape':
        if (!reportedPoint.current && selected === null) return;
        highlight(null);
        if (selected !== null) onSelect(null);
        break;
      default:
        return;
    }
    event.preventDefault();
    if (next !== offset) {
      if (pick) {
        highlight(points[next].index);
        return;
      }
      const target = pointGroup.current?.children.item(next) as SVGCircleElement | null;
      target?.focus({preventScroll: true});
    }
  }

  return (
    <div
      style={{
        width: '100%',
        minWidth: 0,
        background: '#fff',
        color: '#334155',
        fontSize: 11,
        lineHeight: '15px',
        fontVariantNumeric: 'tabular-nums'
      }}
    >
      <div style={{display: 'flex', alignItems: 'center', gap: 6, height: 26}}>
        <span>Pearson r</span>
        <strong style={{fontSize: 12, color: ACCENT}}>
          {fit ? fit.correlation.toFixed(2).replace('-0.00', '0.00') : '—'}
        </strong>
        <span style={{color: '#64748b'}}>· n = {points.length}</span>
        <button
          type="button"
          disabled={!fit}
          aria-pressed={trendVisible}
          onClick={() => setShowTrend(visible => !visible)}
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: 6,
            marginLeft: 'auto',
            padding: '5px 0 5px 5px',
            font: 'inherit',
            color: trendVisible ? ACCENT : 'inherit',
            background: 'none',
            border: 0,
            cursor: fit ? 'pointer' : 'default',
            opacity: fit ? 1 : 0.5
          }}
        >
          Trend line
          <svg aria-hidden="true" width="24" height="14">
            <rect width="24" height="14" rx="7" fill={trendVisible ? ACCENT : '#94a3b8'} />
            <circle cx={trendVisible ? 17 : 7} cy="7" r="5" fill="white" />
          </svg>
        </button>
      </div>
      <div style={{position: 'relative', margin: `14px ${right}px 0 ${left}px`, height: 190}}>
        <span
          title={verticalLabel}
          style={{
            ...ELLIPSIS,
            position: 'absolute',
            left: -left,
            height: HEIGHT,
            writingMode: 'vertical-rl',
            transform: 'rotate(180deg)',
            textAlign: 'center',
            fontWeight: 500
          }}
        >
          {verticalLabel}
        </span>
        <svg
          role="group"
          aria-busy={pending || undefined}
          aria-label={`${xLabel} versus ${yLabel}. Use arrow keys to browse points, Enter or Space to select, Escape to clear.`}
          width="100%"
          height={HEIGHT}
          style={{display: 'block', overflow: 'visible', opacity: pending ? 0.55 : 1}}
          onPointerOver={highlightPointer}
          onPointerMove={pick ? highlightPointer : undefined}
          onPointerOut={event => {
            if (
              event.pointerType !== 'touch' &&
              getPointOffset(event.target) !== undefined &&
              getPointOffset(event.relatedTarget) === undefined
            ) {
              highlight(null);
            }
          }}
          onFocus={event => highlightTarget(event.target)}
          onBlur={event => {
            if (
              getPointOffset(event.target) !== undefined &&
              getPointOffset(event.relatedTarget) === undefined
            ) {
              pendingFocus.current = undefined;
              highlight(null);
            }
          }}
          onClick={event => {
            if (pending) return;
            const offset =
              event.detail === 0 && !event.clientX && !event.clientY
                ? getPointOffset(event.target)
                : pointerOffset(event);
            if (offset === undefined) {
              highlight(null);
              onSelect(null);
            } else {
              event.stopPropagation();
              toggleSelection(points[offset].index);
            }
          }}
          onKeyDown={handleKey}
        >
          <g aria-hidden="true" fill="#64748b" fontSize="10">
            {horizontalAxis.ticks.map(({position, label}, offset) => (
              <g key={position}>
                <line
                  x1={horizontalPosition(position)}
                  x2={horizontalPosition(position)}
                  y2={HEIGHT}
                  stroke="#e2e8f0"
                />
                {(!sparseLabels || offset % 2 === 0) && (
                  <text x={horizontalPosition(position)} y={HEIGHT + 17} textAnchor="middle">
                    {label}
                  </text>
                )}
              </g>
            ))}
            {verticalAxis.ticks.map(({position, label}) => (
              <g key={position} transform={`translate(0 ${verticalPosition(position)})`}>
                <line x2="100%" stroke="#e2e8f0" />
                <text x="-7" y="3.5" textAnchor="end">
                  {label}
                </text>
              </g>
            ))}
          </g>
          {!points.length && (
            <text x="50%" y="50%" fill="#64748b" textAnchor="middle">
              No finite pairs
            </text>
          )}
          {fit && showTrend && (
            <g pointerEvents="none">
              <clipPath id={clipId}>
                <rect width="100%" height={HEIGHT} />
              </clipPath>
              <line
                clipPath={`url(#${clipId})`}
                x2="100%"
                y1={verticalPosition(fit.start)}
                y2={verticalPosition(fit.end)}
                stroke={ACCENT}
                strokeWidth="1.6"
                strokeDasharray="5 3"
              />
            </g>
          )}
          {pick ? (
            <>
              <RelationshipCanvas
                points={points}
                colors={colors}
                opacity={selectedPoint ? 0.42 : 0.84}
                height={HEIGHT}
              />
              <g ref={pointGroup}>
                <rect
                  data-point-offset={tabStop}
                  role="button"
                  aria-pressed={selectedPoint?.index === focusedIndex}
                  aria-label={`${rowLabel(focusedIndex)}, ${xLabel}: ${xValues[focusedIndex]}, ${yLabel}: ${yValues[focusedIndex]}`}
                  tabIndex={0}
                  width="100%"
                  height={HEIGHT}
                  fill="transparent"
                  stroke="transparent"
                  strokeWidth="13"
                  style={{cursor: activePoint ? 'pointer' : 'default'}}
                />
              </g>
            </>
          ) : (
            <RelationshipMarks
              group={pointGroup}
              points={points}
              selectedIndex={selectedPoint?.index}
              tabStop={baseTabStop}
              xValues={xValues}
              yValues={yValues}
              xLabel={xLabel}
              yLabel={yLabel}
              labels={labels}
              colors={colors}
            />
          )}
          {selectedPoint && renderMarker(selectedPoint, ACCENT)}
          {activePoint && activePoint !== selectedPoint && renderMarker(activePoint, '#334155')}
        </svg>
        <div
          title={horizontalLabel}
          style={{...ELLIPSIS, marginTop: 23, textAlign: 'center', fontWeight: 500}}
        >
          {horizontalLabel}
        </div>
        {activePoint && !pending && (
          <div
            role="tooltip"
            style={{
              position: 'absolute',
              pointerEvents: 'none',
              left: `clamp(${82 - left}px, ${horizontalPosition(activePoint.horizontal)}, calc(100% - ${82 - right}px))`,
              top: verticalPosition(activePoint.vertical),
              transform:
                activePoint.vertical > 0.5
                  ? 'translate(-50%, 12px)'
                  : 'translate(-50%, calc(-100% - 12px))',
              boxSizing: 'border-box',
              width: 160,
              padding: '6px 9px',
              borderRadius: 6,
              background: '#1e293b',
              color: 'white',
              boxShadow: '0 2px 6px #0f172a26'
            }}
          >
            <strong>{rowLabel(activePoint.index)}</strong>
            {renderValue(xLabel, xValues[activePoint.index], horizontalAxis.origin)}
            {renderValue(yLabel, yValues[activePoint.index], verticalAxis.origin)}
          </div>
        )}
      </div>
      {showStatistics && (
        <div role="group" aria-label="Relationship statistics" style={{marginTop: 8}}>
          {fit ? (
            <div style={{display: 'flex', flexWrap: 'wrap', gap: '3px 12px'}}>
              <span>
                Spearman ρ <strong>{formatRelationshipValue(summary.spearman, 3)}</strong>
              </span>
              <span>
                R² <strong>{formatRelationshipValue(summary.rSquared, 3)}</strong>
              </span>
              <span>
                Slope{' '}
                <strong>
                  {Number.isFinite(summary.slope) ? formatRelationshipValue(summary.slope, 4) : '—'}
                </strong>
              </span>
            </div>
          ) : (
            <span>Correlation requires two or more pairs with variation on both axes.</span>
          )}
        </div>
      )}
    </div>
  );
}
