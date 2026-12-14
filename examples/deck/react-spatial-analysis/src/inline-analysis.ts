// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import type {MapLayer} from '@luma-contributors/react/workspace';
// Use the workspace's precision publisher until its public host API exposes it.
import {getPreservedFieldSummary} from '../../../../modules/react/src/workspace/processing/gpu/gv-7-precision';

type DeviceLease = {device: Device; signal?: AbortSignal; release(): void};
type RegisterCleanup = (resource: {destroy(): void}) => void;

export async function runInlineAnalysis<Result>(
  requested: AbortSignal,
  acquire: (signal: AbortSignal) => Promise<DeviceLease>,
  run: (device: Device, signal: AbortSignal, own: RegisterCleanup) => Promise<Result>,
  publish: (result: Result) => void
) {
  requested.throwIfAborted();
  const lease = await acquire(requested);
  const signal = lease.signal ? AbortSignal.any([requested, lease.signal]) : requested;
  const resources: {destroy(): void}[] = [{destroy: () => lease.release()}];
  const execution = (async () => {
    let result: Result;
    let failed = false;
    try {
      signal.throwIfAborted();
      result = await run(lease.device, signal, resource => resources.push(resource));
      signal.throwIfAborted();
    } catch (error) {
      failed = true;
      throw error;
    } finally {
      const failures: unknown[] = [];
      for (const resource of resources.reverse()) {
        try {
          resource.destroy();
        } catch (error) {
          failures.push(error);
        }
      }
      if (!failed && failures.length)
        throw new AggregateError(failures, 'Analysis cleanup failed.');
    }
    signal.throwIfAborted();
    publish(result);
  })();
  let cancel: (() => void) | undefined;
  const cancelled = new Promise<never>((_, reject) => {
    cancel = () => reject(signal.reason);
    if (signal.aborted) cancel();
    else signal.addEventListener('abort', cancel, {once: true});
  });
  try {
    await Promise.race([execution, cancelled]);
  } finally {
    if (cancel) signal.removeEventListener('abort', cancel);
  }
}

export function getInlinePrecisionSummary(fields: readonly string[], source?: MapLayer) {
  const precision = source
    ? (getPreservedFieldSummary(source, fields) ?? [])
    : [{label: 'float32Fields', value: JSON.stringify(fields)}];
  return [{label: 'Engine', value: 'WebGPU'}, ...precision];
}

export function getStatisticOutputIssue(layer: Pick<MapLayer, 'keys' | 'name'>, metric: string) {
  const conflict = [metric, 'Pattern (BH 5%)', 'p-value', 'BH adjusted p', 'Neighbors'].find(
    field => layer.keys.includes(field)
  );
  return conflict === undefined
    ? undefined
    : layer.name + ' already has the “' + conflict + '” field. Choose a layer without it.';
}
