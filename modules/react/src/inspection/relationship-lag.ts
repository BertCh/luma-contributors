// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {useEffect, useMemo, useRef, useState} from 'react';
import {toError} from '../core/resources';
import {getSpatialLag, type HostSpatialWeights} from '../statistics/spatial-lag';
import {acquireSharedDevice} from '../workspace/processing/gpu/device';
import type {createRelationshipLagSession} from './relationship-lag-session';

// Preserve synchronous interaction for small graphs. Large hubs can justify WebGPU
// even when there are few focal rows, so measure the work by the edge count.
const MINIMUM_EDGES = 4096;
const HYBRID_LAG_ENGINE = 'WebGPU sums · CPU float64 means';

export class RelationshipLagUnavailable extends RangeError {}

type LagSession = {
  signal?: AbortSignal;
  read(horizontal: ArrayLike<number>, rows?: readonly number[]): Promise<Float64Array>;
  destroy(): void;
};

async function openLag(
  source: ArrayLike<number>,
  weights: HostSpatialWeights,
  signal: AbortSignal,
  onWithdraw: () => void
): Promise<LagSession> {
  const lease = await acquireSharedDevice(signal).catch(cause => {
    signal.throwIfAborted();
    throw new RelationshipLagUnavailable('Relationship lag requires an available WebGPU device.', {
      cause
    });
  });
  const lifetime = lease.signal ? AbortSignal.any([signal, lease.signal]) : signal;
  let session: Awaited<ReturnType<typeof createRelationshipLagSession>> | undefined;
  try {
    lease.signal?.addEventListener('abort', onWithdraw, {once: true, signal});
    lifetime.throwIfAborted();
    const {createRelationshipLagSession} = await import('./relationship-lag-session');
    lifetime.throwIfAborted();
    const active = await createRelationshipLagSession(lease.device, source, weights, lifetime);
    session = active;
    lifetime.throwIfAborted();
    return {
      signal: lifetime,
      read: (horizontal, rows) => active.read(horizontal, rows, lifetime),
      destroy() {
        lease.signal?.removeEventListener('abort', onWithdraw);
        try {
          active.destroy();
        } finally {
          lease.release();
        }
      }
    };
  } catch (error) {
    lease.signal?.removeEventListener('abort', onWithdraw);
    try {
      session?.destroy();
    } finally {
      lease.release();
    }
    throw error;
  }
}

/** A single owner serializes readback. Replace queued edits with the latest visible set. */
export function createLagReader(
  source: ArrayLike<number>,
  weights: HostSpatialWeights,
  publish: (horizontal: ArrayLike<number>, result?: Float64Array, diagnostic?: Error) => void,
  open = openLag
) {
  const controller = new AbortController();
  let session: LagSession | undefined;
  let pending: {horizontal: ArrayLike<number>; rows?: readonly number[]} | undefined;
  let latest: typeof pending;
  let running = false;
  let unavailable = false;

  function publishFallback(horizontal: ArrayLike<number>, cause?: unknown) {
    if (cause === undefined || cause instanceof RelationshipLagUnavailable) {
      publish(horizontal, undefined);
    } else {
      publish(horizontal, undefined, toError(cause));
    }
  }

  function release() {
    const current = session;
    session = undefined;
    current?.signal?.removeEventListener('abort', withdraw);
    current?.destroy();
  }

  function withdraw() {
    if (controller.signal.aborted || unavailable) return;
    unavailable = true;
    pending = undefined;
    if (!running) release();
    if (latest) publishFallback(latest.horizontal);
  }

  async function drain() {
    running = true;
    try {
      while (pending && !controller.signal.aborted) {
        // Fold brush changes made during compilation into the first submission.
        if (!unavailable && !session) {
          try {
            session = await open(source, weights, controller.signal, withdraw);
            if (session.signal?.aborted) withdraw();
            else session.signal?.addEventListener('abort', withdraw, {once: true});
          } catch (cause) {
            const request = pending;
            pending = undefined;
            if (request && !unavailable && !controller.signal.aborted) {
              unavailable = cause instanceof RelationshipLagUnavailable;
              publishFallback(request.horizontal, cause);
            }
          }
          continue;
        }
        const {horizontal, rows} = pending;
        pending = undefined;
        let result: Float64Array | undefined;
        const active = session;
        if (active && !unavailable) {
          try {
            result = rows ? await active.read(horizontal, rows) : await active.read(horizontal);
          } catch (cause) {
            let failure = cause;
            try {
              release();
            } catch (cleanup) {
              failure = new AggregateError(
                [cause, cleanup],
                `${toError(cause).message} Session cleanup also failed.`,
                {cause}
              );
            }
            if (!unavailable && !controller.signal.aborted && !active.signal?.aborted) {
              unavailable = failure instanceof RelationshipLagUnavailable;
              if (!pending) publishFallback(horizontal, failure);
            }
            continue;
          }
          if (active.signal?.aborted && !controller.signal.aborted) continue;
        }
        if (!pending && !controller.signal.aborted) publish(horizontal, result);
      }
    } finally {
      running = false;
      if (controller.signal.aborted || unavailable) release();
    }
  }

  return {
    update(horizontal: ArrayLike<number>, rows?: readonly number[]) {
      if (controller.signal.aborted) return;
      if (unavailable) {
        publishFallback(horizontal);
        return;
      }
      latest = pending = {horizontal, rows};
      if (!running) void drain();
    },
    destroy() {
      controller.abort();
      latest = undefined;
      pending = undefined;
      if (!running) release();
    }
  };
}

type LagResult = {
  values: Float64Array | undefined;
  engine: 'CPU' | 'WebGPU' | undefined;
  engineDescription?: string;
  pending: boolean;
  diagnostic?: Error;
};

/** Source values and topology are immutable. Only the visibility mask changes while brushing. */
export function useRelationshipLag(
  source: ArrayLike<number>,
  horizontal: ArrayLike<number>,
  weights?: HostSpatialWeights,
  rows?: readonly number[]
): LagResult {
  const accelerated = Boolean(
    weights && weights.neighbors.length >= MINIMUM_EDGES && globalThis.navigator?.gpu
  );
  const reader = useRef<ReturnType<typeof createLagReader> | undefined>(undefined);
  const [completed, setCompleted] = useState<{
    source: ArrayLike<number>;
    weights: HostSpatialWeights;
    horizontal: ArrayLike<number>;
    values?: Float64Array;
    diagnostic?: Error;
  }>();

  useEffect(() => {
    if (!weights || !accelerated) return;
    const current = createLagReader(source, weights, (visible, result, diagnostic) => {
      setCompleted({source, weights, horizontal: visible, values: result, diagnostic});
    });
    reader.current = current;
    return () => {
      reader.current = undefined;
      current.destroy();
    };
  }, [source, weights, accelerated]);

  useEffect(() => {
    reader.current?.update(horizontal, rows);
  }, [source, weights, accelerated, horizontal, rows]);

  return useMemo<LagResult>(() => {
    if (!weights) return {values: undefined, engine: undefined, pending: false};
    if (accelerated) {
      if (
        completed?.source !== source ||
        completed.weights !== weights ||
        completed.horizontal !== horizontal
      )
        return {values: undefined, engine: undefined, pending: true};
      if (completed.values)
        return {
          values: completed.values,
          engine: 'WebGPU',
          engineDescription: HYBRID_LAG_ENGINE,
          pending: false
        };
      if (completed.diagnostic)
        return {
          values: getSpatialLag(horizontal, weights),
          engine: 'CPU',
          pending: false,
          diagnostic: completed.diagnostic
        };
    }
    return {values: getSpatialLag(horizontal, weights), engine: 'CPU', pending: false};
  }, [source, weights, horizontal, accelerated, completed]);
}
