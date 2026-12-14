// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

'use client';

import * as React from 'react';
import {toError} from '../core/resources';
import type {MoranViewProps} from '../statistics/types';
import {createScatterRenderer} from './scatter-renderer';
import {getDragBounds, getMoranBrushBounds, POINT_PADDING, type MoranBrush} from './brush';

export type MoranScatterplotProps = MoranViewProps & {
  className?: string;
  style?: React.CSSProperties;
  /** The same standardized rectangle can drive the linked cluster map. */
  brush?: MoranBrush | null;
  /** Commit one rectangle on release. Clear with Escape or the clear button. */
  onBrush?: (brush: MoranBrush | null) => void;
};

type Drag = {
  pointerId: number;
  startX: number;
  startY: number;
  bounds: DOMRect;
};

function showBrush(element: HTMLDivElement | null, bounds?: MoranBrush | null) {
  if (!element) return;
  element.hidden = !bounds;
  if (!bounds) return;
  const [left, bottom, right, top] = bounds;
  element.style.inset = [3 - top, 3 - right, bottom + 3, left + 3]
    .map(distance => `${(distance / 6) * 100}%`)
    .join(' ');
}

const BRUSH_LABELS = ['Minimum value', 'Minimum lag', 'Maximum value', 'Maximum lag'];

function BrushFields({
  brush,
  onBrush
}: Pick<MoranScatterplotProps, 'brush'> & {
  onBrush: NonNullable<MoranScatterplotProps['onBrush']>;
}) {
  const [values, setValues] = React.useState(() => Array.from(getMoranBrushBounds(brush), String));
  const [issue, setIssue] = React.useState<string>();

  React.useEffect(() => {
    setValues(Array.from(getMoranBrushBounds(brush), String));
    setIssue(undefined);
  }, [brush]);

  function apply() {
    const [minimumValue, minimumLag, maximumValue, maximumLag] = values.map(value =>
      value === '' ? Number.NaN : Number(value)
    );
    let bounds: MoranBrush;
    try {
      bounds = getMoranBrushBounds([minimumValue, minimumLag, maximumValue, maximumLag]);
    } catch (error) {
      setIssue(toError(error).message);
      return;
    }
    setIssue(undefined);
    onBrush(bounds);
  }

  return (
    <details style={{gridColumn: 2}}>
      <summary>Set brush bounds</summary>
      <fieldset style={{display: 'flex', flexWrap: 'wrap', gap: 6, minWidth: 0}}>
        <legend>Brush bounds (standard deviations)</legend>
        {BRUSH_LABELS.map((label, index) => (
          <label key={label}>
            {label}{' '}
            <input
              type="number"
              min={-3}
              max={3}
              step="any"
              style={{width: '5em'}}
              value={values[index]}
              onChange={event => {
                const value = event.currentTarget.value;
                setValues(previous =>
                  previous.map((entry, position) => (position === index ? value : entry))
                );
              }}
            />
          </label>
        ))}
        <button type="button" onClick={apply}>
          Apply brush
        </button>
        {issue && <span role="alert">{issue}</span>}
      </fieldset>
    </details>
  );
}

const AXIS_STOPS =
  'transparent calc(50% - 0.5px), #a4b5c0 0, #a4b5c0 calc(50% + 0.5px), transparent 0';

/**
 * Plots standardized values and their row-standardized spatial lags using the result's device.
 * Omitted rows have no valid coordinates. Tails outside ±3 standard deviations sit on the edges.
 * A click reads a single unsigned row ID. Resize and prop updates never read data back.
 */
export function MoranScatterplot({
  result,
  significance,
  correction,
  selected,
  onSelect,
  brush,
  onBrush,
  className,
  style
}: MoranScatterplotProps) {
  const canvas = React.useRef<HTMLCanvasElement>(null);
  const renderer = React.useRef<ReturnType<typeof createScatterRenderer> | null>(null);
  const pendingPick = React.useRef(0);
  const rectangle = React.useRef<HTMLDivElement>(null);
  const drag = React.useRef<Drag | null>(null);
  const suppressClick = React.useRef(false);
  const [keyboardFocus, setKeyboardFocus] = React.useState<{
    result: typeof result;
    row: number;
  } | null>(null);
  const focusedRow = keyboardFocus?.result === result ? keyboardFocus.row : null;
  const device = result.values.device;
  const view = React.useMemo(
    () => ({result, significance, correction, selected: focusedRow ?? selected, brush}),
    [result, significance, correction, selected, brush, focusedRow]
  );
  const redraw = React.useEffectEvent(() => renderer.current?.draw(view));

  React.useLayoutEffect(() => result.retain(), [result.retain]);

  React.useLayoutEffect(() => {
    const target = canvas.current!;
    const plot = createScatterRenderer(device, target);
    renderer.current = plot;
    const observer = new ResizeObserver(redraw);
    observer.observe(target);
    let resolution = matchMedia(`(resolution: ${window.devicePixelRatio}dppx)`);
    let frame = 0;
    function handleResolutionChange() {
      resolution.removeEventListener('change', handleResolutionChange);
      resolution = matchMedia(`(resolution: ${window.devicePixelRatio}dppx)`);
      resolution.addEventListener('change', handleResolutionChange);
      cancelAnimationFrame(frame);
      // Wait for the canvas context's DPR listener to update its pending backing size.
      frame = requestAnimationFrame(() => redraw());
    }
    resolution.addEventListener('change', handleResolutionChange);
    return () => {
      resolution.removeEventListener('change', handleResolutionChange);
      cancelAnimationFrame(frame);
      observer.disconnect();
      renderer.current = null;
      plot.destroy();
    };
  }, [device]);

  React.useLayoutEffect(() => {
    renderer.current?.draw(view);
  }, [view]);

  React.useLayoutEffect(() => {
    return () => {
      pendingPick.current++;
    };
  }, [view, onSelect]);

  React.useLayoutEffect(() => {
    setKeyboardFocus(previous => (previous?.result === result ? previous : null));
  }, [result]);

  React.useLayoutEffect(() => {
    showBrush(rectangle.current, brush);
    if (drag.current) suppressClick.current = true;
    drag.current = null;
  }, [brush, result]);

  function beginDrag(event: React.PointerEvent<HTMLCanvasElement>) {
    if (!event.isPrimary || event.button !== 0) return;
    pendingPick.current++;
    suppressClick.current = false;
    setKeyboardFocus(null);
    if (!onBrush) return;
    const target = event.currentTarget;
    target.focus({preventScroll: true});
    target.setPointerCapture(event.pointerId);
    drag.current = {
      pointerId: event.pointerId,
      startX: event.clientX,
      startY: event.clientY,
      bounds: target.getBoundingClientRect()
    };
  }

  // Preview directly in the overlay, keeping pointer movement out of the React and GPU loops.
  function updateDrag(event: React.PointerEvent<HTMLCanvasElement>) {
    const active = drag.current;
    if (!active || event.pointerId !== active.pointerId) return;
    const {
      startX,
      startY,
      bounds: {width, height, left, top}
    } = active;
    const next = getDragBounds(
      width,
      height,
      startX - left,
      startY - top,
      event.clientX - left,
      event.clientY - top
    );
    if (Math.max(Math.abs(startX - event.clientX), Math.abs(startY - event.clientY)) >= 3) {
      suppressClick.current = true;
    }
    if (event.type === 'pointerup') {
      drag.current = null;
      showBrush(rectangle.current, brush);
      if (next) onBrush?.(next);
    } else {
      showBrush(rectangle.current, next ?? brush);
    }
  }

  function cancelDrag() {
    if (!drag.current) return;
    drag.current = null;
    suppressClick.current = true;
    showBrush(rectangle.current, brush);
  }

  async function selectPoint(event: React.MouseEvent<HTMLCanvasElement>) {
    if (suppressClick.current || !renderer.current || !onSelect) return;
    const request = ++pendingPick.current;
    const {left, top, width, height} = event.currentTarget.getBoundingClientRect();
    try {
      const index = await renderer.current.pick(
        view,
        (event.clientX - left) / width,
        (event.clientY - top) / height
      );
      if (request === pendingPick.current && index !== undefined) onSelect(index);
    } catch (error) {
      if (request === pendingPick.current) {
        device.reportError(toError(error), result)();
      }
    }
  }

  async function handleKeyDown(event: React.KeyboardEvent<HTMLCanvasElement>) {
    const {key} = event;
    if (key === 'Escape' && onBrush) {
      if (drag.current) {
        event.preventDefault();
        cancelDrag();
      } else if (brush) {
        event.preventDefault();
        onBrush(null);
      }
      return;
    }
    if (!onSelect) return;
    if (key === 'Enter' && focusedRow !== null) {
      event.preventDefault();
      pendingPick.current++;
      onSelect(focusedRow);
      return;
    }
    const direction =
      key === 'ArrowLeft' || key === 'ArrowUp'
        ? 'previous'
        : key === 'ArrowRight' || key === 'ArrowDown'
          ? 'next'
          : undefined;
    if (!direction || !renderer.current) return;
    event.preventDefault();
    const request = ++pendingPick.current;
    try {
      const row = await renderer.current.moveFocus(view, direction, focusedRow ?? selected ?? null);
      if (request === pendingPick.current && row != null) setKeyboardFocus({result, row});
    } catch (error) {
      if (request === pendingPick.current) device.reportError(toError(error), result)();
    }
  }

  return (
    <div
      className={className}
      style={{
        display: 'grid',
        gridTemplateColumns: '20px minmax(0, 1fr)',
        gridTemplateRows: 'minmax(0, 1fr) 22px',
        alignItems: 'center',
        height: 220,
        fontSize: 11,
        lineHeight: 1.2,
        color: '#566b7a',
        ...style
      }}
    >
      <span style={{writingMode: 'vertical-rl', transform: 'rotate(180deg)', textAlign: 'center'}}>
        Spatial lag
      </span>
      <div style={{position: 'relative', height: '100%', minHeight: 0}}>
        <canvas
          aria-label={`Moran scatterplot. Standardized value on the horizontal axis and spatial lag on the vertical axis.${onSelect ? ' Use arrow keys to focus observations in row order and Enter to select.' : ''}`}
          ref={canvas}
          title={onBrush ? 'Drag to brush. Press Escape to clear.' : undefined}
          tabIndex={onBrush || onSelect ? 0 : undefined}
          onPointerDown={onBrush || onSelect ? beginDrag : undefined}
          onPointerMove={onBrush ? updateDrag : undefined}
          onPointerUp={onBrush ? updateDrag : undefined}
          onPointerCancel={cancelDrag}
          onLostPointerCapture={cancelDrag}
          onKeyDown={onBrush || onSelect ? handleKeyDown : undefined}
          onBlur={() => {
            pendingPick.current++;
            setKeyboardFocus(null);
          }}
          onClick={onSelect ? selectPoint : undefined}
          style={{
            width: '100%',
            height: '100%',
            display: 'block',
            cursor: onSelect || onBrush ? 'crosshair' : 'default',
            touchAction: onBrush ? 'none' : undefined,
            background: `linear-gradient(${AXIS_STOPS}), linear-gradient(90deg, ${AXIS_STOPS}), #f8fafb`
          }}
        />
        <div
          aria-hidden="true"
          style={{position: 'absolute', inset: POINT_PADDING, pointerEvents: 'none'}}
        >
          <div
            ref={rectangle}
            hidden
            style={{
              position: 'absolute',
              border: '1px solid #0c7164',
              background: 'rgba(16,135,123,.08)'
            }}
          />
        </div>
        {brush && onBrush && (
          <button
            type="button"
            onClick={() => onBrush(null)}
            style={{position: 'absolute', top: 3, right: 3, fontSize: 11, padding: '3px 6px'}}
          >
            Clear brush
          </button>
        )}
      </div>
      <span style={{gridColumn: 2, textAlign: 'center'}}>Value · both axes capped at ±3σ</span>
      {onSelect && (
        <span
          aria-live="polite"
          style={{
            position: 'absolute',
            width: 1,
            height: 1,
            overflow: 'hidden',
            clipPath: 'inset(50%)'
          }}
        >
          {focusedRow !== null && `Observation ${focusedRow + 1} of ${result.count}`}
        </span>
      )}
      {onBrush && <BrushFields brush={brush} onBrush={onBrush} />}
    </div>
  );
}
