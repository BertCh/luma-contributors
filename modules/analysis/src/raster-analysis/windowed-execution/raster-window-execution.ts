// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterScalarFormat} from '@luma.gl/graph/gpu-raster';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  describeRasterWindow,
  type GPURasterWindowProps,
  type RasterWindowDescription,
  type RasterWindowOptions
} from '../raster-window/index';
import type {RasterWindow, RasterWindowPlan} from '../raster-window-planning/index';
import {MAXIMUM_RASTER_WINDOW_BAND_COUNT} from '../raster-window/raster-window-parameters';
import {validateRasterWindowExecutionPlan} from './raster-window-execution-plan';
import {
  captureHistogramEdges,
  RASTER_WINDOW_FORMATS,
  roundRasterWindowSum
} from './windowed-reduction-parameters';

const RASTER_WINDOW_EXECUTION_ID = 'raster-window-execution';
// Bound the host's concurrent callbacks and in-order completion queue.
const MAXIMUM_CONCURRENT_SLOTS = 64;

type DecodedRaster = GPURasterWindowProps['raster'];
type ReleaseWindowResource = () => void | Promise<void>;

export type RasterWindowExecutionContext = Readonly<{
  window: RasterWindow;
  /** Slot from zero through min(plan.concurrentSlots, plan.windowCount) - 1. */
  slot: number;
  /** Aborted on cancellation or the first failed window. */
  signal: AbortSignal;
  /**
   * Register immediately after acquisition. The runner releases in reverse acquisition order
   * after both callbacks settle, including acquisitions made while abort was pending.
   */
  deferRelease(release: ReleaseWindowResource): void;
}>;

export type RasterWindowExecutionInput = RasterWindowExecutionContext &
  Readonly<{
    raster: DecodedRaster;
    /** Options for GPURasterWindow in decoded-payload coordinates. */
    windowOptions: Readonly<RasterWindowOptions>;
    description: RasterWindowDescription;
    format: GPURasterScalarFormat;
    /** Shared literal edges in the selected statistic band's representation. */
    histogramEdges: readonly number[];
  }>;

export type RasterWindowReduction = Readonly<{
  /** Exact coefficient in units of 2^-149 for float32 and units of one for integer bands. */
  sum: bigint;
  /** Extrema are ignored when validCount is zero. */
  minimum: number;
  maximum: number;
  validCount: number;
  histogram: Uint32Array;
  status: Readonly<{complete: number}>;
}>;

export type RasterWindowExecutionOutput = Readonly<{
  sum: Float64Array;
  minimum: Float64Array;
  maximum: Float64Array;
  validCount: Float64Array;
  histogram: Float64Array;
  status: Readonly<{complete: Uint32Array}>;
}>;

export type RasterWindowExecutionProps = {
  id?: string;
  plan: RasterWindowPlan;
  /** Number of bands returned by readWindow before optional band selection. */
  decodedBandCount: number;
  /** Format used by the execution callback for its statistic band. */
  format: GPURasterScalarFormat;
  /** 2–257 ordered literal edges, with an inclusive final endpoint. */
  histogramEdges: readonly number[];
  windowOptions?: Pick<RasterWindowOptions, 'bands' | 'alphaBand'>;
  /** Decode exactly window.availablePixelBounds in the plan's level pixel lattice. */
  readWindow(context: RasterWindowExecutionContext): DecodedRaster | Promise<DecodedRaster>;
  /**
   * Run the caller's processing/reduction over the owned core and transfer the partial.
   * Settle only when registered resources are safe to release, even after cancellation.
   */
  executeWindow(
    input: RasterWindowExecutionInput
  ): RasterWindowReduction | Promise<RasterWindowReduction>;
  /** Caller-owned destinations, exactly one row each except the histogram. */
  output: RasterWindowExecutionOutput;
};

/**
 * Run a budgeted raster plan using caller-provided I/O and execution. Each slot spans decoding,
 * computation, readback and disposal. Completed partials are folded by window index. Reuse is
 * sequential. Failure or cancellation leaves the previous data with status.complete cleared.
 */
export class RasterWindowExecution {
  readonly id: string;

  private readonly plan: RasterWindowPlan;
  private readonly decodedBandCount: number;
  private readonly format: GPURasterScalarFormat;
  private readonly histogramEdges: readonly number[];
  private readonly windowOptions: NonNullable<RasterWindowExecutionProps['windowOptions']>;
  private readonly readWindow: RasterWindowExecutionProps['readWindow'];
  private readonly executeWindow: RasterWindowExecutionProps['executeWindow'];
  private readonly output: RasterWindowExecutionOutput;
  private running = false;

  constructor(input: RasterWindowExecutionProps) {
    const props = captureConstructionFields(input, [
      'id',
      'plan',
      'decodedBandCount',
      'format',
      'histogramEdges',
      'windowOptions',
      'readWindow',
      'executeWindow',
      'output'
    ]);
    const {
      id = RASTER_WINDOW_EXECUTION_ID,
      plan,
      decodedBandCount,
      format,
      readWindow,
      executeWindow
    } = props;
    validateRequirement(
      id,
      plan != null && typeof plan.getWindow === 'function' && plan.grid != null,
      'plan must come from planRasterWindows'
    );
    validateCapacity(id, 'plan.concurrentSlots', plan.concurrentSlots, 1, MAXIMUM_CONCURRENT_SLOTS);
    validateCapacity(id, 'plan.windowCount', plan.windowCount, 1, Number.MAX_SAFE_INTEGER);
    validateCapacity(
      id,
      'plan.grid cell count',
      plan.grid.width * plan.grid.height,
      1,
      Number.MAX_SAFE_INTEGER
    );
    validateRequirement(
      id,
      RASTER_WINDOW_FORMATS.includes(format),
      'format must be float32, sint32 or uint32'
    );
    validateRequirement(
      id,
      typeof readWindow === 'function',
      'readWindow must be a decoder callback'
    );
    validateRequirement(
      id,
      typeof executeWindow === 'function',
      'executeWindow must be an execution callback'
    );
    validateCapacity(id, 'decodedBandCount', decodedBandCount, 1, MAXIMUM_RASTER_WINDOW_BAND_COUNT);
    const windowOptions = props.windowOptions ?? {};
    validateRequirement(
      id,
      typeof windowOptions === 'object' && !Array.isArray(windowOptions),
      'windowOptions must be a band-selection object'
    );
    const {bands: providedBands, alphaBand} = captureConstructionFields(windowOptions, [
      'bands',
      'alphaBand'
    ]);
    const bands = Array.isArray(providedBands)
      ? Object.freeze(Array.from(providedBands))
      : undefined;
    validateRequirement(
      id,
      providedBands === undefined ||
        (bands !== undefined &&
          bands.length > 0 &&
          bands.every(band => Number.isSafeInteger(band) && band >= 0) &&
          new Set(bands).size === bands.length),
      'windowOptions.bands must be distinct nonnegative safe integer payload positions'
    );
    validateRequirement(
      id,
      alphaBand == null || (Number.isSafeInteger(alphaBand) && alphaBand >= 0),
      'windowOptions.alphaBand must be null or a nonnegative safe integer payload position'
    );
    validateRequirement(
      id,
      bands === undefined || bands.every(band => band < decodedBandCount),
      `windowOptions.bands must be less than decodedBandCount (${decodedBandCount})`
    );
    validateRequirement(
      id,
      alphaBand == null || alphaBand < decodedBandCount,
      `windowOptions.alphaBand must be less than decodedBandCount (${decodedBandCount})`
    );
    validateRasterWindowExecutionPlan(id, plan, bands?.length ?? decodedBandCount);

    this.id = id;
    this.plan = plan;
    this.decodedBandCount = decodedBandCount;
    this.format = format;
    this.histogramEdges = captureHistogramEdges(id, format, props.histogramEdges);
    this.windowOptions = Object.freeze({bands, alphaBand});
    this.readWindow = readWindow;
    this.executeWindow = executeWindow;
    this.output = captureOutput(id, props.output, this.histogramEdges.length - 1);
  }

  async run(signal?: AbortSignal): Promise<void> {
    const {id, plan, output, format, histogramEdges} = this;
    validateRequirement(id, !this.running, 'run must be idle before starting another execution');
    this.running = true;
    output.status.complete[0] = 0;
    const controller = new AbortController();
    const outcome: {failure?: {reason: unknown}} = {};
    const cleanupErrors: unknown[] = [];
    const stop = (reason: unknown) => {
      if (outcome.failure) return;
      outcome.failure = {reason};
      controller.abort(reason);
    };
    const forwardAbort = () => stop(signal?.reason);
    const slotCount = Math.min(plan.concurrentSlots, plan.windowCount);
    const pending = new Map<number, Promise<RasterWindowReduction | undefined>>();
    try {
      if (signal?.aborted) forwardAbort();
      else signal?.addEventListener('abort', forwardAbort, {once: true});
      const histogram = new Float64Array(histogramEdges.length - 1);
      let validCount = 0;
      let minimum = Infinity;
      let maximum = -Infinity;
      let exactSum = 0n;
      let nextWindow = 0;
      for (let index = 0; index < plan.windowCount && !controller.signal.aborted; index++) {
        while (
          pending.size < slotCount &&
          nextWindow < plan.windowCount &&
          !controller.signal.aborted
        ) {
          const windowIndex = nextWindow++;
          pending.set(
            windowIndex,
            this.processWindow(
              windowIndex,
              windowIndex % slotCount,
              controller.signal,
              stop,
              cleanupError => {
                if (outcome.failure) cleanupErrors.push(cleanupError);
                else stop(cleanupError);
              }
            )
          );
        }
        const partial = await pending.get(index);
        pending.delete(index);
        if (!partial || controller.signal.aborted) break;
        exactSum += partial.sum;
        if (partial.validCount > 0) {
          minimum = Math.min(minimum, partial.minimum);
          maximum = Math.max(maximum, partial.maximum);
        }
        validCount += partial.validCount;
        for (let bin = 0; bin < histogram.length; bin++) histogram[bin] += partial.histogram[bin];
      }
      if (!controller.signal.aborted) {
        const sum = roundRasterWindowSum(exactSum, format);
        validateRequirement(id, Number.isFinite(sum), 'output.sum must be finite');
        output.histogram.set(histogram);
        output.sum[0] = sum;
        output.minimum[0] = validCount ? minimum : NaN;
        output.maximum[0] = validCount ? maximum : NaN;
        output.validCount[0] = validCount;
        output.status.complete[0] = 1;
      }
    } catch (error) {
      stop(error);
    } finally {
      // No new work can start. Keep ownership until every in-flight callback and disposer settles.
      if (pending.size > 0) await Promise.all(pending.values());
      signal?.removeEventListener('abort', forwardAbort);
      this.running = false;
    }
    const {failure} = outcome;
    if (failure) {
      if (cleanupErrors.length) {
        throw new AggregateError(
          [failure.reason, ...cleanupErrors],
          `${id} execution and window cleanup failed`
        );
      }
      throw failure.reason;
    }
  }

  private async processWindow(
    index: number,
    slot: number,
    signal: AbortSignal,
    fail: (error: unknown) => void,
    failCleanup: (error: unknown) => void
  ): Promise<RasterWindowReduction | undefined> {
    const {id, plan, format, histogramEdges} = this;
    const releases: ReleaseWindowResource[] = [];
    let acceptingReleases = true;
    try {
      const window = plan.getWindow(index);
      const context: RasterWindowExecutionContext = Object.freeze({
        window,
        slot,
        signal,
        deferRelease(release: ReleaseWindowResource) {
          validateRequirement(
            id,
            acceptingReleases && typeof release === 'function',
            'deferRelease must register a function before the callbacks settle'
          );
          releases.push(release);
        }
      });
      const raster = await this.readWindow(context);
      if (signal.aborted) return undefined;
      validateRequirement(
        id,
        raster?.width === window.inputGrid.width && raster.height === window.inputGrid.height,
        `window ${index} readWindow must return ${window.inputGrid.width} × ${window.inputGrid.height} clipped cells`
      );
      validateRequirement(
        id,
        raster.bandCount === this.decodedBandCount,
        `window ${index} readWindow must return decodedBandCount (${this.decodedBandCount}) bands`
      );
      const [inputLeft, inputTop] = window.availablePixelBounds;
      const [paddedLeft, paddedTop, paddedRight, paddedBottom] = window.paddedPixelBounds;
      const pixelBounds = Object.freeze([
        paddedLeft - inputLeft,
        paddedTop - inputTop,
        paddedRight - inputLeft,
        paddedBottom - inputTop
      ] as const);
      const [left, top, right, bottom] = window.corePixelBounds;
      const corePixelBounds = Object.freeze([
        left - inputLeft,
        top - inputTop,
        right - inputLeft,
        bottom - inputTop
      ] as const);
      const windowOptions = Object.freeze({...this.windowOptions, pixelBounds, corePixelBounds});
      const description = describeRasterWindow(raster, windowOptions, id);
      const partial = await this.executeWindow(
        Object.freeze({
          ...context,
          raster,
          windowOptions,
          description,
          format,
          histogramEdges
        })
      );
      if (signal.aborted) return undefined;
      const cellCount = window.coreGrid.width * window.coreGrid.height;
      return capturePartial(id, index, partial, cellCount, histogramEdges.length - 1);
    } catch (error) {
      fail(error);
      return undefined;
    } finally {
      acceptingReleases = false;
      for (const release of releases.reverse()) {
        try {
          await release();
        } catch (error) {
          failCleanup(error);
        }
      }
    }
  }
}

function capturePartial(
  id: string,
  index: number,
  partial: RasterWindowReduction,
  cellCount: number,
  binCount: number
): RasterWindowReduction {
  const name = `window ${index} executeWindow`;
  validateRequirement(id, partial?.status?.complete === 1, `${name} status.complete must be 1`);
  const {validCount, sum, minimum, maximum, histogram} = partial;
  validateCapacity(id, `${name} validCount`, validCount, 0, cellCount);
  validateRequirement(
    id,
    typeof sum === 'bigint',
    `${name} sum must be an exact bigint coefficient`
  );
  validateRequirement(
    id,
    validCount > 0 || sum === 0n,
    `${name} sum must be zero when validCount is zero`
  );
  validateRequirement(
    id,
    validCount === 0 ||
      (Number.isFinite(minimum) && Number.isFinite(maximum) && minimum <= maximum),
    `${name} extrema must be finite and ordered for a nonempty core`
  );
  validateRequirement(
    id,
    histogram instanceof Uint32Array && histogram.length === binCount,
    `${name} histogram must be a Uint32Array of length ${binCount}`
  );
  const counts = new Uint32Array(histogram);
  validateRequirement(
    id,
    counts.reduce((total, count) => total + count, 0) <= validCount,
    `${name} histogram total must not exceed validCount`
  );
  return {validCount, sum, minimum, maximum, histogram: counts, status: {complete: 1}};
}

function captureOutput(
  id: string,
  output: RasterWindowExecutionOutput,
  binCount: number
): RasterWindowExecutionOutput {
  validateRequirement(
    id,
    output != null && typeof output === 'object',
    'output must supply caller-owned statistics arrays'
  );
  const {sum, minimum, maximum, validCount, histogram} = captureConstructionFields(output, [
    'sum',
    'minimum',
    'maximum',
    'validCount',
    'histogram'
  ]);
  const statistics = {sum, minimum, maximum, validCount, histogram};
  const status = output.status;
  validateRequirement(
    id,
    status != null && typeof status === 'object',
    'output.status must supply the complete destination'
  );
  const capturedStatus = captureWritableStatusFields(
    id,
    status,
    ['complete'],
    'output.status',
    'cpu-rows'
  );
  const {complete} = capturedStatus;
  validateRequirement(
    id,
    complete instanceof Uint32Array && complete.length === 1,
    'output.status.complete must be a one-row Uint32Array'
  );
  for (const [name, rows] of Object.entries(statistics)) {
    const length = name === 'histogram' ? binCount : 1;
    validateRequirement(
      id,
      rows instanceof Float64Array && rows.length === length,
      `output.${name} must be a Float64Array of length ${length}`
    );
  }
  const arrays = Object.entries({...statistics, 'status.complete': complete});
  for (const [index, [name, rows]] of arrays.entries()) {
    for (const [otherName, other] of arrays.slice(0, index)) {
      validateRequirement(
        id,
        rows.buffer !== other.buffer ||
          rows.byteOffset + rows.byteLength <= other.byteOffset ||
          other.byteOffset + other.byteLength <= rows.byteOffset,
        `output.${name} must not overlap output.${otherName}`
      );
    }
  }
  return Object.freeze({...statistics, status: capturedStatus});
}
