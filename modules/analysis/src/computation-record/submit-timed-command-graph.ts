// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device, QuerySet} from '@luma.gl/core/api';
import {
  GPUGraphFrame,
  type CompiledGPUCommandGraph,
  type GPUCommandGraphEncodeOptions,
  type GPUCommandGraphEncoding,
  type GPUCommandGraphTimingReport
} from '@luma.gl/graph/api';

/** One encoded and submitted run of a compiled graph, with its optional GPU timings. */
export type GPUCommandGraphTimedSubmission = {
  /** Published encoding statistics of the run. */
  encoding: GPUCommandGraphEncoding;
  /**
   * Whether per-node GPU timestamps were written. Timestamps give every compute node its own pass,
   * so a timestamped run is not coalesced (an observer effect; record it in `metrics[].encoding`).
   */
  timestamped: boolean;
  /**
   * Reads the per-node timings once after submission and frees the query set. Resolves to
   * `undefined` when no timestamps were written, so a record states no timing instead of zero.
   */
  readTimings(): Promise<GPUCommandGraphTimingReport | undefined>;
  /** Frees the query set without reading it; `readTimings` also frees it. */
  destroy(): void;
};

/** Overlapping checked submissions can each leave a live query set after failed cleanup. */
const QUERY_SETS_PENDING_DESTRUCTION = new WeakMap<Device, Set<QuerySet>>();
/** WebGPU createQuerySet allows 4096 queries. Each timed pass uses a pair. */
const MAXIMUM_TIMED_PASS_COUNT = 4096 / 2;

/**
 * Encodes on an exclusive WebGPU graph frame and waits for queue validation before returning
 * timings or publishing frame history. This also supports nodes that declare `requiresFrame`.
 * A successful submission does not imply GPU execution has completed.
 */
export function submitGPUCommandGraphWithTimings<Parameters>(
  device: Device,
  compiled: CompiledGPUCommandGraph<Parameters>,
  encodeOptions: GPUCommandGraphEncodeOptions<Parameters>,
  options: {checked: true; timestamps?: boolean}
): Promise<GPUCommandGraphTimedSubmission>;
/**
 * Encodes and submits a compiled graph once for a computation record. When `timestamps` is not
 * false, the device has `timestamp-query` and all passes fit, the encoder profiles each compute and render
 * pass through the public `timeProfilingQuerySet` option, and `readTimings` returns the published
 * `GPUCommandGraphTimingReport`, ready for `createGPUComputationMetrics`. Otherwise it encodes
 * exactly as a plain `compiled.encode` and `readTimings` resolves to `undefined`.
 * A timed submission retries a live query set left by a failed submission before allocating one.
 */
export function submitGPUCommandGraphWithTimings<Parameters>(
  device: Device,
  compiled: CompiledGPUCommandGraph<Parameters>,
  encodeOptions: GPUCommandGraphEncodeOptions<Parameters>,
  options?: {checked?: false; timestamps?: boolean}
): GPUCommandGraphTimedSubmission;
export function submitGPUCommandGraphWithTimings<Parameters>(
  device: Device,
  compiled: CompiledGPUCommandGraph<Parameters>,
  encodeOptions: GPUCommandGraphEncodeOptions<Parameters>,
  options: {checked?: boolean; timestamps?: boolean} = {}
): GPUCommandGraphTimedSubmission | Promise<GPUCommandGraphTimedSubmission> {
  if (options.checked)
    return submitCheckedFrame(device, compiled, encodeOptions, options.timestamps);

  const querySet = createTimingQuerySet(device, compiled, options.timestamps);
  let encoding: GPUCommandGraphEncoding;
  const encoderCleanupErrors: unknown[] = [];
  try {
    const commandEncoder = device.createCommandEncoder(
      querySet ? {timeProfilingQuerySet: querySet} : {}
    );
    try {
      encoding = compiled.encode(commandEncoder, encodeOptions);
      device.submit(commandEncoder.finish());
    } catch (error) {
      try {
        commandEncoder.destroy();
      } catch (cleanupError) {
        encoderCleanupErrors.push(cleanupError);
      }
      throw error;
    }
    commandEncoder.destroy();
  } catch (error) {
    failTimedSubmission(device, querySet, error, encoderCleanupErrors);
  }
  return createTimedSubmission(encoding, querySet);
}

async function submitCheckedFrame<Parameters>(
  device: Device,
  compiled: CompiledGPUCommandGraph<Parameters>,
  encodeOptions: GPUCommandGraphEncodeOptions<Parameters>,
  timestamps: boolean | undefined
): Promise<GPUCommandGraphTimedSubmission> {
  if (device.type !== 'webgpu') {
    throw new Error('submitGPUCommandGraphWithTimings: checked submission requires WebGPU');
  }
  const querySet = createTimingQuerySet(device, compiled, timestamps);
  try {
    const frame = new GPUGraphFrame(
      device.createCommandEncoder(querySet ? {timeProfilingQuerySet: querySet} : {})
    );
    try {
      const encoding = compiled.encode(frame, encodeOptions);
      await frame.submitChecked();
      return createTimedSubmission(encoding, querySet);
    } finally {
      // Discard reservations on encoding failure. Checked submission settles its own frame.
      frame.complete();
    }
  } catch (error) {
    failTimedSubmission(device, querySet, error);
  }
}

function createTimingQuerySet(
  device: Device,
  compiled: Pick<CompiledGPUCommandGraph, 'stats' | 'preflight'>,
  timestamps = true
): QuerySet | undefined {
  if (!timestamps || !device.features.has('timestamp-query')) return undefined;
  const pending = QUERY_SETS_PENDING_DESTRUCTION.get(device);
  if (pending) {
    for (const querySet of pending) {
      try {
        querySet.destroy();
      } catch (error) {
        if (querySet.destroyed) pending.delete(querySet);
        throw error;
      }
      pending.delete(querySet);
    }
    QUERY_SETS_PENDING_DESTRUCTION.delete(device);
  }
  // Use the constant-time upper bound for small graphs. Large graphs can contain thousands
  // of copies, which use no timestamps. Avoid a partial timing report if all passes cannot fit.
  let passCount = compiled.stats.nodeOrder.length;
  if (passCount > MAXIMUM_TIMED_PASS_COUNT) {
    passCount = 0;
    for (const node of compiled.preflight.nodes) {
      if (node.type === 'copy') continue;
      passCount++;
      if (passCount > MAXIMUM_TIMED_PASS_COUNT) return undefined;
    }
  }
  return device.createQuerySet({type: 'timestamp', count: Math.max(2, 2 * passCount)});
}

function failTimedSubmission(
  device: Device,
  querySet: QuerySet | undefined,
  error: unknown,
  encoderCleanupErrors: unknown[] = []
): never {
  const failures = [error, ...encoderCleanupErrors];
  // Until the submission is returned, no caller owns the query set.
  try {
    querySet?.destroy();
  } catch (cleanupError) {
    if (querySet && !querySet.destroyed) {
      const pending = QUERY_SETS_PENDING_DESTRUCTION.get(device) ?? new Set<QuerySet>();
      pending.add(querySet);
      QUERY_SETS_PENDING_DESTRUCTION.set(device, pending);
    }
    failures.push(cleanupError);
  }
  if (failures.length > 1) {
    throw new AggregateError(failures, 'Timed graph submission and resource cleanup failed', {
      cause: error
    });
  }
  throw error;
}

function createTimedSubmission(
  encoding: GPUCommandGraphEncoding,
  querySet: QuerySet | undefined
): GPUCommandGraphTimedSubmission {
  const destroy = () => {
    querySet?.destroy();
    querySet = undefined;
  };
  const timestamped = querySet !== undefined && encoding.canReadGPUTimings;
  return {
    encoding,
    timestamped,
    readTimings: async () => {
      try {
        return timestamped ? await encoding.readTimings() : undefined;
      } finally {
        destroy();
      }
    },
    destroy
  };
}
