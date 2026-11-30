// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {webgpuAdapter} from '@luma.gl/core/webgpu';
import type {LabPipeline} from './lab-pipeline';

export type LabProbe = {
  expected: number | null;
  median: number | null;
  firstSurface: number | null;
  opacity: number;
  opacityValid: boolean;
  dispersion: number | null;
};

export function getProbeSources(active: LabPipeline, column: number, row: number) {
  const index = row * active.size.width + column;
  const {expected, median, firstSurface, opacity, opacityValidity, dispersion, dispersionValidity} =
    active.probe;
  return [
    expected.depth,
    median.depth,
    opacity,
    dispersion,
    firstSurface.depth,
    expected.validity,
    median.validity,
    dispersionValidity,
    firstSurface.validity,
    opacityValidity
  ].map(view => ({view, index}));
}

export function getProbeValues(data: DataView, start = 0): LabProbe {
  const float = (index: number) => data.getFloat32(4 * (start + index), true);
  const valid = (index: number) => data.getUint32(4 * (start + index), true) !== 0;
  return {
    expected: valid(5) ? float(0) : null,
    median: valid(6) ? float(1) : null,
    opacity: float(2),
    dispersion: valid(7) ? float(3) : null,
    firstSurface: valid(8) ? float(4) : null,
    opacityValid: valid(9)
  };
}

/** luma.gl's own debug scopes report through this callback instead of the native listener. */
export function getLabDeviceOptions(debug: boolean, onError: (error: Error) => void) {
  return {type: 'webgpu' as const, adapters: [webgpuAdapter], debug, onError};
}

export class LabOutOfMemoryError extends Error {}

export async function withLabValidation<Result>(
  native: {
    pushErrorScope(filter: GPUErrorFilter): void;
    popErrorScope(): Promise<{message: string} | null>;
  },
  run: () => Result | Promise<Result>,
  report: (reason: unknown) => void
): Promise<Result> {
  native.pushErrorScope('validation');
  native.pushErrorScope('out-of-memory');
  let failure: {reason: unknown} | undefined;
  try {
    return await run();
  } catch (reason) {
    failure = {reason};
    throw reason;
  } finally {
    const [memory, validation] = await Promise.all([
      native.popErrorScope(),
      native.popErrorScope()
    ]);
    const validationError = validation && new Error(`WebGPU validation: ${validation.message}`);
    if (memory || validationError) {
      if (failure) report(failure.reason);
      if (memory) {
        if (validationError) report(validationError);
        throw new LabOutOfMemoryError(memory.message || 'WebGPU ran out of memory.');
      }
      throw validationError;
    }
  }
}

/** Retry the first presentation at most once when the caller can load a smaller scene. */
export async function presentWithLabFallback(
  present: () => Promise<void>,
  fallback?: (error: LabOutOfMemoryError) => void
): Promise<void> {
  try {
    await present();
  } catch (error) {
    if (!(error instanceof LabOutOfMemoryError) || !fallback) throw error;
    fallback(error);
    await present();
  }
}

const PROBE_INTERVAL_MILLISECONDS = 110;
type ProbePosition = readonly [x: number, y: number];

/** Sample the latest pointer after the throttle interval, including after outstanding work. */
export function createLabHoverProbe<Result>(
  read: (position: ProbePosition) => Promise<Result | undefined>,
  publish: (result?: Result) => void,
  report: (reason: unknown) => void
) {
  let position: ProbePosition | undefined;
  let revision = 0;
  let sampledRevision = 0;
  let lastRead = -Infinity;
  let inFlight = false;
  let timer: ReturnType<typeof setTimeout> | undefined;

  function schedule(): void {
    if (!position || revision === sampledRevision || inFlight || timer !== undefined) return;
    const delay = PROBE_INTERVAL_MILLISECONDS - (performance.now() - lastRead);
    if (delay > 0) {
      timer = setTimeout(() => {
        timer = undefined;
        schedule();
      }, Math.ceil(delay));
      return;
    }
    const samplePosition = position;
    const sampleRevision = revision;
    sampledRevision = revision;
    inFlight = true;
    lastRead = performance.now();
    void (async () => {
      try {
        const result = await read(samplePosition);
        if (sampleRevision === revision) publish(result);
      } catch (reason) {
        report(reason);
      } finally {
        inFlight = false;
        schedule();
      }
    })();
  }

  return {
    move(next?: ProbePosition): void {
      position = next;
      revision++;
      if (!position) {
        clearTimeout(timer);
        timer = undefined;
        publish();
      }
      schedule();
    },
    refresh(): void {
      if (!position) return;
      revision++;
      publish();
      schedule();
    }
  };
}
