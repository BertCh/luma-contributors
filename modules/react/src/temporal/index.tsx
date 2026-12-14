// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
/// <reference types="vite/client" />

'use client';

import * as React from 'react';
import {DistributionChart} from '../charts/distribution-chart';
import {
  getDistributionSelection,
  type DistributionRange,
  type ResolveDistributionRange
} from '../charts/distribution';
import {findThresholdSlices} from '../workspace/threshold';
import './temporal.css';

export type TimeBrushProps = {
  values: readonly number[] | Float32Array;
  range: DistributionRange | null;
  /** The controlled range uses exact observation bounds after playback or resize. */
  exact?: boolean;
  /** Resolve numeric bounds using the host's original observation rows. */
  resolveRange?: ResolveDistributionRange;
  /** Playback and resize request exact bounds. Null clears the time range. */
  onChange: (range: DistributionRange | null, exact?: boolean) => void;
  dates: boolean;
};

const PLAYBACK_DELAY = 650;
const DAY = 86400000;

function formatDate(value: number) {
  if (!Number.isFinite(value) || Math.abs(value) > 8.64e15) return '—';
  const iso = new Date(value).toISOString();
  const [date, time] = iso.split('T');
  if (time === '00:00:00.000Z') return date;
  const length = time.endsWith(':00.000Z') ? 5 : time.endsWith('.000Z') ? 8 : 12;
  return `${date} ${time.slice(0, length)}`;
}

function formatDateTick(value: number, spacing: number, spansDates: boolean) {
  const [date, time] = new Date(value).toISOString().split('T');
  if (spacing >= DAY) return date;
  const clock = time.slice(0, spacing < 1000 ? 12 : spacing < 60000 ? 8 : 5);
  return spansDates ? `${date} ${clock}` : clock;
}

function formatDateBoundary(value: number) {
  const label = `${formatDate(value)} UTC`;
  // Date truncates fractional milliseconds, but a histogram boundary can fall
  // between two representable Date values.
  return Number.isInteger(value) ? label : `${label} (epoch ms ${value})`;
}

const resolveExactRange: ResolveDistributionRange = bounds => ({bounds, exact: true});

// A step is one distinct observation time, so duplicates stay together and gaps
// in irregular series never produce empty playback frames.
export function getPlaybackWindow(
  steps: readonly number[],
  range: DistributionRange | null,
  exact = false
) {
  const count = steps.length;
  const readStep = (index: number) => steps[index];
  const slices = range
    ? findThresholdSlices(count, readStep, {
        minimum: range[0],
        maximum: range[1],
        exact
      })
    : [];
  // An empty selection still gives Resize its old anchor at the next observation.
  const first =
    slices[0]?.[0] ??
    (range
      ? (findThresholdSlices(count, readStep, {minimum: range[0], exact: true})[0]?.[0] ?? count)
      : 0);
  const last = (slices.at(-1)?.[1] ?? 0) - 1;
  const size =
    slices.reduce((total, [start, end]) => total + end - start, 0) || Math.ceil(count / 10);

  function resize(requested: number): DistributionRange | null {
    if (!count) return null;
    if (!Number.isFinite(requested)) throw new RangeError('Expected a finite playback width.');
    const width = Math.max(1, Math.min(count, Math.floor(requested)));
    const start = Math.max(0, Math.min(first, count - width));
    return [steps[start], steps[start + width - 1]];
  }

  function advance(): DistributionRange | null {
    if (count < 2) return null;
    const width = size === count ? Math.ceil(count / 10) : size;
    const stride = Math.max(1, Math.floor(width / 4));
    const start = last < first || last === count - 1 ? 0 : Math.min(first + stride, count - width);
    return [steps[start], steps[start + width - 1]];
  }

  return {size, resize, advance};
}

export function TimeBrush({values, range, exact, resolveRange, onChange, dates}: TimeBrushProps) {
  const [playing, setPlaying] = React.useState(false);
  const [pendingWindow, setPendingWindow] = React.useState<DistributionRange | null>(null);
  const observations = React.useMemo(
    () =>
      dates
        ? Array.from(values).filter(value => Number.isFinite(value) && Math.abs(value) <= 8.64e15)
        : values,
    [values, dates]
  );
  const steps = React.useMemo(
    () => [...new Set(observations)].filter(Number.isFinite).sort((left, right) => left - right),
    [observations]
  );
  const compareRange = dates ? resolveExactRange : resolveRange;
  const playback = React.useMemo(() => {
    const selection = range && getDistributionSelection(observations, range, compareRange);
    return getPlaybackWindow(
      steps,
      exact ? range : (selection?.bounds ?? null),
      exact || selection?.exact
    );
  }, [steps, observations, range, exact, compareRange]);
  const minimum = steps[0];
  const maximum = steps[steps.length - 1];
  const rangeStart = range?.[0];
  const rangeEnd = range?.[1];
  const binCount = Math.max(1, Math.min(48, steps.length));
  const spacing = (maximum - minimum) / binCount;
  const spansDates = Math.floor(minimum / DAY) !== Math.floor(maximum / DAY);
  const disabled = steps.length < 2;
  const windowLabel = `${playback.size.toLocaleString('en-US')} ${playback.size === 1 ? 'step' : 'steps'}`;

  function change(next: DistributionRange | null, exactBounds?: boolean) {
    setPlaying(false);
    setPendingWindow(null);
    if (exactBounds) onChange(next, true);
    else onChange(next);
  }

  function advance() {
    if (pendingWindow) return;
    const next = playback.advance();
    if (!next || next[1] === maximum) setPlaying(false);
    if (next) {
      setPendingWindow(next);
      onChange(next, true);
    }
  }

  // Advance only after the host commits a new range. A repeated interval tick
  // during readback would otherwise cause the brush to abort its own request.
  React.useLayoutEffect(() => {
    setPendingWindow(null);
  }, [rangeStart, rangeEnd, exact, minimum, maximum, steps.length]);

  const tick = React.useEffectEvent(advance);
  React.useEffect(() => {
    if (!range || disabled) setPlaying(false);
  }, [range, disabled]);
  React.useEffect(() => {
    if (!playing) return undefined;
    const timer = setInterval(tick, PLAYBACK_DELAY);
    return () => clearInterval(timer);
  }, [playing]);

  const format = dates ? formatDate : String;
  const [start, end] = range ?? [minimum, maximum];
  return (
    <section className="luma-time-brush" aria-label="Time filter">
      <div className="ltb-heading">
        <strong>{dates ? 'Time (UTC)' : 'Time'}</strong>
        <span>
          {steps.length > 0 &&
            (start === end ? format(start) : `${format(start)} – ${format(end)}`)}
        </span>
        <button
          type="button"
          disabled={!range && !playing && !pendingWindow}
          onClick={() => change(null)}
        >
          Reset
        </button>
      </div>
      <DistributionChart
        label={dates ? 'Timeline (UTC)' : 'Timeline'}
        datasetKey={values}
        values={observations}
        range={range}
        exact={exact}
        resolveRange={compareRange}
        onRangeChange={change}
        colors={['#3455dc']}
        breaks={[]}
        bins={binCount}
        formatTick={dates ? value => formatDateTick(value, spacing, spansDates) : undefined}
        formatInterval={dates ? formatDateBoundary : undefined}
      />
      <div className="ltb-controls">
        <button
          type="button"
          disabled={disabled}
          onClick={() => {
            setPlaying(!playing);
            if (!playing) advance();
          }}
        >
          <svg width="12" height="12" viewBox="0 0 12 12" fill="currentColor" aria-hidden="true">
            <path d={playing ? 'M2 1h3v10H2zM7 1h3v10H7z' : 'M2 1v10l9-5z'} />
          </svg>
          {playing ? 'Pause' : 'Play'}
        </button>
        <label>
          Window
          <input
            type="range"
            min={1}
            max={Math.max(1, steps.length)}
            disabled={disabled}
            value={Math.max(1, playback.size)}
            aria-valuetext={windowLabel}
            onChange={event => change(playback.resize(event.currentTarget.valueAsNumber), true)}
          />
          <span title="Each step is a distinct time in the data">{windowLabel}</span>
        </label>
      </div>
    </section>
  );
}
