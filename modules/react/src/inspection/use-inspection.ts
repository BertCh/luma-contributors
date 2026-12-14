// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as React from 'react';
import {summarizeBoxPlot} from '../statistics/descriptive';
import {divideFloat64Units, getFloat64Units} from '../statistics/numeric';
import {toError} from '../core/resources';
import {acquireSharedDevice} from '../workspace/processing/gpu/device';
import {hasBrushMask, validateProfileRows} from './brush-mask';
import type {createInspectorSession} from './profile-session';

type ProfileSession = Awaited<ReturnType<typeof createInspectorSession>>;
type Profile = Awaited<ReturnType<ProfileSession['read']>>;
type OpenSession = Promise<
  (ProfileSession & {signal: AbortSignal}) | {diagnostic: Error} | undefined
>;

// Small layers stay synchronous. The upper bound keeps all three quartile ranks
// exact in float32, including the fractional part of (n - 1) * 0.75.
const MINIMUM_PROFILE_ROWS = 65536;
const MAXIMUM_PROFILE_ROWS = 2 ** 22;

export function packProfileValues(source: ArrayLike<number>) {
  if (source.length < MINIMUM_PROFILE_ROWS || source.length > MAXIMUM_PROFILE_ROWS) return;
  const values = new Float32Array(source.length);
  for (let index = 0; index < source.length; index++) {
    const value = source[index];
    if (!Number.isFinite(value)) {
      values[index] = NaN;
      continue;
    }
    // Require lossless input, leaving headroom for squared differences and
    // reduction intermediates. Unsupported columns keep the double-precision path.
    if (
      Math.fround(value) !== value ||
      Math.abs(value) > 2 ** 40 ||
      (value !== 0 && Math.abs(value) < 2 ** -20)
    )
      return;
    values[index] = value;
  }
  return values;
}

async function openProfile(values: Float32Array, signal: AbortSignal, onWithdraw: () => void) {
  const lease = await acquireSharedDevice(signal).catch(() => undefined);
  if (!lease) return undefined;
  const lifetime = lease.signal ? AbortSignal.any([signal, lease.signal]) : signal;
  let session: ProfileSession | undefined;
  try {
    lease.signal?.addEventListener('abort', onWithdraw, {once: true, signal});
    lifetime.throwIfAborted();
    const {createInspectorSession} = await import('./profile-session');
    lifetime.throwIfAborted();
    const active = await createInspectorSession(lease.device, values, lifetime);
    session = active;
    lifetime.throwIfAborted();
    let retired = false;
    return {
      signal: lifetime,
      async read(rows: readonly number[], signal: AbortSignal) {
        const readSignal = AbortSignal.any([lifetime, signal]);
        readSignal.throwIfAborted();
        const summary = await active.read(rows, readSignal);
        readSignal.throwIfAborted();
        return summary;
      },
      async destroy() {
        if (retired) return;
        retired = true;
        lease.signal?.removeEventListener('abort', onWithdraw);
        try {
          await active.destroy();
        } finally {
          lease.release();
        }
      }
    };
  } catch (error) {
    lease.signal?.removeEventListener('abort', onWithdraw);
    try {
      await session?.destroy();
    } finally {
      lease.release();
    }
    if (lifetime.aborted) return undefined;
    throw error;
  }
}

/** Use the GPU's exact quartile brackets and scan only for observed fence endpoints. */
export function summarizeProfileBoxPlot(values: readonly number[], profile: Profile) {
  if (!profile.count) return {...summarizeBoxPlot([]), missingCount: profile.missingCount};
  const [first, third] = profile.quartileBrackets.map(
    ({lower, higher, quarters}) =>
      BigInt(4 - quarters) * getFloat64Units(lower) + BigInt(quarters) * getFloat64Units(higher)
  );
  const range = third - first;

  // Quartiles use quarter units of Number.MIN_VALUE. Tukey's 3/2 margin gives eighths.
  const lowerUnits = 2n * first - 3n * range;
  const upperUnits = 2n * third + 3n * range;
  const lower = divideFloat64Units(lowerUnits, 8n);
  const upper = divideFloat64Units(upperUnits, 8n);
  const excludeLower = Number.isFinite(lower) && getFloat64Units(lower) * 8n < lowerUnits;
  const excludeUpper = Number.isFinite(upper) && getFloat64Units(upper) * 8n > upperUnits;

  let lowerWhisker = Infinity;
  let upperWhisker = -Infinity;
  let highestLowOutlier = -Infinity;
  let lowestHighOutlier = Infinity;
  let lowerOutlierCount = 0;
  let upperOutlierCount = 0;
  for (const value of values) {
    if (!Number.isFinite(value)) continue;
    if (value < lower || (excludeLower && value === lower)) {
      lowerOutlierCount++;
      highestLowOutlier = Math.max(highestLowOutlier, value);
    } else if (value > upper || (excludeUpper && value === upper)) {
      upperOutlierCount++;
      lowestHighOutlier = Math.min(lowestHighOutlier, value);
    } else {
      lowerWhisker = Math.min(lowerWhisker, value);
      upperWhisker = Math.max(upperWhisker, value);
    }
  }
  return {
    ...profile,
    interquartileRange: divideFloat64Units(range, 4n),
    lowerWhisker,
    upperWhisker,
    lowerOutlierCount,
    upperOutlierCount,
    lowerOutliers: lowerOutlierCount ? ([profile.min, highestLowOutlier] as const) : null,
    upperOutliers: upperOutlierCount ? ([lowestHighOutlier, profile.max] as const) : null
  };
}

type Snapshot = {
  rows: readonly number[];
  source: ArrayLike<number>;
  summary?: Profile;
  diagnostic?: Error;
};

function useSummary(
  session: React.RefObject<OpenSession | undefined>,
  source: ArrayLike<number> | undefined,
  packed: Float32Array | undefined,
  rows: readonly number[] | undefined,
  prepared?: readonly number[]
) {
  // A small explicit list is cheaper to summarize synchronously than expanding
  // it to a full mask. A live brush already has that mask on the GPU.
  const accelerate = Boolean(
    packed && rows && (rows.length >= MINIMUM_PROFILE_ROWS || hasBrushMask(rows))
  );
  const [snapshot, setSnapshot] = React.useState<Snapshot>();
  React.useEffect(() => {
    if (!source || !accelerate || !rows || !session.current) {
      setSnapshot(undefined);
      return undefined;
    }
    const controller = new AbortController();
    const {signal} = controller;
    const publish = (summary?: Profile, diagnostic?: Error) => {
      if (!signal.aborted) setSnapshot({rows, source, summary, diagnostic});
    };
    void session.current
      .then(async active => {
        if (!active) {
          publish();
          return;
        }
        if ('diagnostic' in active) {
          publish(undefined, active.diagnostic);
          return;
        }
        try {
          signal.throwIfAborted();
          active.signal.throwIfAborted();
          validateProfileRows(rows, source.length);
          const summary = await active.read(rows, signal);
          active.signal.throwIfAborted();
          publish(summary);
        } catch (cause) {
          publish(undefined, active.signal.aborted ? undefined : toError(cause));
        }
      })
      .catch(cause => publish(undefined, toError(cause)));
    return () => controller.abort();
  }, [source, accelerate, rows, session]);
  const result =
    accelerate && snapshot?.source === source && snapshot?.rows === rows ? snapshot : undefined;
  const host = !accelerate || Boolean(result && !result.summary);
  const fallback = React.useMemo(
    () =>
      host && source && rows
        ? summarizeBoxPlot(prepared ?? rows.map(row => source[row]))
        : undefined,
    [host, source, rows, prepared]
  );
  return {
    summary: fallback ?? result?.summary,
    gpu: Boolean(result?.summary),
    diagnostic: result?.diagnostic
  };
}

export function useInspection(
  source: ArrayLike<number> | undefined,
  rows: readonly number[],
  referenceRows: readonly number[],
  referenceValues: readonly number[],
  showQuartiles: boolean
) {
  const packed = React.useMemo(() => source && packProfileValues(source), [source]);
  const [withdrawn, setWithdrawn] = React.useState<Float32Array>();
  const session = React.useRef<OpenSession | undefined>(undefined);
  React.useEffect(() => {
    if (!packed) return undefined;
    const controller = new AbortController();
    const opened: OpenSession = openProfile(packed, controller.signal, withdraw).catch(cause => ({
      diagnostic: toError(cause)
    }));
    function retire() {
      void opened.then(active => {
        if (active && 'destroy' in active) return active.destroy();
        return undefined;
      });
    }
    function withdraw() {
      setWithdrawn(packed);
      retire();
    }
    session.current = opened;
    return () => {
      session.current = undefined;
      controller.abort();
      retire();
    };
  }, [packed]);

  const active = withdrawn === packed ? undefined : packed;
  const reference = useSummary(
    session,
    source,
    active,
    rows === referenceRows || showQuartiles ? referenceRows : undefined,
    referenceValues
  );
  const filtered = useSummary(session, source, active, rows === referenceRows ? undefined : rows);
  const selected = rows === referenceRows ? reference : filtered;
  const referenceSummary = React.useMemo(() => {
    if (!showQuartiles || !reference.summary) return undefined;
    return 'quartileBrackets' in reference.summary
      ? summarizeProfileBoxPlot(referenceValues, reference.summary)
      : reference.summary;
  }, [showQuartiles, reference.summary, referenceValues]);
  return {
    ...selected,
    referenceSummary,
    diagnostic: selected.diagnostic ?? (showQuartiles ? reference.diagnostic : undefined)
  };
}
