// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {rememberBrushMask} from '../inspection/brush-mask';
import {createMapRangeSession, type MapRangeSettings} from './gpu-filter';
import {acquireSharedDevice} from './processing/gpu/device';
import {filterRows, resolveNumericRange, type Filters, type MapLayer} from './session';
import {resolveTimeRange} from './time-column';

// Keep small interactions synchronous. This threshold is a tuning point.
const MINIMUM_BRUSH_ROWS = 65536;

type BrushSession = {
  signal?: AbortSignal;
  read(settings: MapRangeSettings, signal: AbortSignal): Promise<number[]>;
  destroy(): void;
};

async function openBrush(
  values: readonly number[],
  secondaryValues: readonly number[] | undefined,
  signal: AbortSignal,
  onWithdraw: () => void
): Promise<BrushSession> {
  const lease = await acquireSharedDevice(signal);
  const lifetime = lease.signal ? AbortSignal.any([signal, lease.signal]) : signal;
  let session: Awaited<ReturnType<typeof createMapRangeSession>> | undefined;
  try {
    lease.signal?.addEventListener('abort', onWithdraw, {once: true, signal});
    lifetime.throwIfAborted();
    const active = await createMapRangeSession(lease.device, {values, secondaryValues}, lifetime);
    session = active;
    lifetime.throwIfAborted();
    return {
      signal: lifetime,
      async read(settings, signal) {
        const readSignal = AbortSignal.any([lifetime, signal]);
        readSignal.throwIfAborted();
        const result = active.run(settings);
        const rows = Array.from(await result.readRows(readSignal));
        readSignal.throwIfAborted();
        rememberBrushMask(rows, values, {
          ...result,
          isCurrent: () => !lifetime.aborted && result.isCurrent()
        });
        return rows;
      },
      destroy() {
        try {
          active.destroy();
        } finally {
          lease.release();
        }
      }
    };
  } catch (error) {
    try {
      session?.destroy();
    } finally {
      lease.release();
    }
    throw error;
  }
}

function resolveBrush(layer: MapLayer, next: Filters, time: ReturnType<typeof resolveTimeRange>) {
  if (layer.count < MINIMUM_BRUSH_ROWS) return undefined;
  if (
    next.spatial ||
    next.focus ||
    next.query.trim() ||
    next.category !== null ||
    next.attributes?.rules.length
  )
    return undefined;
  if (next.time && !time) return undefined;
  const secondary = time && {
    minimum: time.bounds[0],
    maximum: time.bounds[1],
    ...(time.exact && {exact: true})
  };
  if (next.range) {
    const range = resolveNumericRange(layer, next.range);
    if (!range) return undefined;
    return {
      values: range.values,
      secondaryValues: time ? time.values : undefined,
      settings: {minimum: range.bounds[0], maximum: range.bounds[1], secondary}
    };
  }
  if (time && secondary) {
    return {values: time.values, secondaryValues: undefined, settings: secondary};
  }
  return undefined;
}

/** Keep one compiled column pair per workspace. Coalesce edits to either range while work is pending. */
export function createMapBrush(open = openBrush) {
  let cached:
    | {
        values: readonly number[];
        secondaryValues?: readonly number[];
        controller: AbortController;
        session: Promise<BrushSession>;
      }
    | undefined;
  let pending:
    | {
        layer: MapLayer;
        filters: Filters;
        change: Partial<Filters>;
        controller: AbortController;
        commitHost: () => void;
      }
    | undefined;

  function retire() {
    const previous = cached;
    cached = undefined;
    previous?.controller.abort();
    if (previous)
      void previous.session.then(
        session => session.destroy(),
        () => {}
      );
  }

  // Before an unrelated edit, apply any outstanding brush synchronously so the edit,
  // undo history and selected row all see the same snapshot.
  function flush() {
    const current = pending;
    pending = undefined;
    current?.controller.abort();
    current?.commitHost();
  }

  function update(
    layer: MapLayer,
    filters: Filters,
    next: Partial<Filters>,
    commit: (change: Partial<Filters>, rows?: number[]) => void,
    {delegateHostFiltering = false}: {delegateHostFiltering?: boolean} = {}
  ) {
    if (pending && (pending.layer !== layer || pending.filters !== filters)) flush();
    const change = {...pending?.change, ...next};
    if (next.time !== undefined && (filters.timeExact || pending?.change.timeExact))
      change.timeExact = next.time ? next.timeExact : undefined;
    pending?.controller.abort();
    pending = undefined;
    const updated = {...filters, ...change};
    const time = updated.time
      ? resolveTimeRange(layer, updated.timeField, updated.time, updated.timeExact)
      : undefined;
    const brush = resolveBrush(layer, updated, time);
    if (!brush) {
      commit(change);
      return;
    }
    function commitHost() {
      if (time && !delegateHostFiltering) commit(change, filterRows(layer, updated));
      else commit(change);
    }
    const controller = new AbortController();
    const {signal} = controller;
    pending = {layer, filters, change, controller, commitHost};
    const {values, secondaryValues, settings} = brush;
    // A paired graph can continue evaluating the primary column after the time brush clears.
    if (
      cached?.values !== values ||
      (secondaryValues && cached.secondaryValues !== secondaryValues)
    ) {
      retire();
      const lifetime = new AbortController();
      function withdraw() {
        if (cached?.controller !== lifetime) return;
        retire();
        flush();
      }
      cached = {
        values,
        secondaryValues,
        controller: lifetime,
        session: open(values, secondaryValues, lifetime.signal, withdraw)
      };
      const entry = cached;
      void entry.session.then(
        session => {
          if (cached !== entry || !session.signal) return;
          if (session.signal.aborted) withdraw();
          else
            session.signal.addEventListener('abort', withdraw, {
              once: true,
              signal: lifetime.signal
            });
        },
        () => {}
      );
    }
    void cached.session
      .then(session => {
        signal.throwIfAborted();
        return session.read(settings, signal);
      })
      .then(
        selected => {
          if (signal.aborted) return;
          pending = undefined;
          commit(change, selected);
        },
        () => {
          if (signal.aborted) return;
          retire();
          flush();
        }
      );
  }

  function destroy() {
    pending?.controller.abort();
    pending = undefined;
    retire();
  }

  return {update, flush, destroy};
}
