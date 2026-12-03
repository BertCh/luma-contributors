// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GraphDataView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  resolveGPUTemporalContext,
  type GPUTemporalContext
} from '../../analysis-core/contracts/temporal-context';
import type {ArrowAnalyticsTimeUnit} from '../../analysis-core/graph-support/arrow-analytics-normalization';
import {
  validateGraphViewsBelongToGraph,
  validateSinglePackedView,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getWGSLFloatLiteral,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {TIME_WORDS_WGSL} from '../../dataframe-analysis/time-window-filter/time-words';

/** Length of the Gregorian mean year, 365.2425 days, in seconds. */
export const GPU_RASTER_SECONDS_PER_YEAR = 31556952;

/** Signed range of an exact raster duration or lag encoded into two uint32 words. */
export const MINIMUM_RASTER_DATE_OFFSET = -(1n << 63n);
export const MAXIMUM_RASTER_DATE_OFFSET = (1n << 63n) - 1n;

const TICKS_PER_SECOND: Readonly<Record<ArrowAnalyticsTimeUnit, number>> = {
  second: 1,
  millisecond: 1e3,
  microsecond: 1e6,
  nanosecond: 1e9
};

/**
 * Acquisition dates of a raster stack, one per slice. Times must be strictly increasing; this is a
 * precondition. Year-based models use centred fractional years in float32, with a 365.2425-day
 * year and the midpoint of the first and last acquisitions as origin.
 */
export type GPURasterIrregularDateAxis = {
  /** One `uint32x2` Int64 `(low, high)` row per slice, in the unit of `temporalContext`. */
  acquisitionTimes: GraphDataView<'uint32x2'>;
  /** Must be `int64-words` with `{kind: 'irregular'}`; any unit and any epoch. */
  temporalContext: GPUTemporalContext;
};

/** Capture the date-axis port and its compile-time context while keeping the view by identity. */
export function captureGPURasterIrregularDateAxis(
  id: string,
  axis: GPURasterIrregularDateAxis
): GPURasterIrregularDateAxis {
  validateRequirement(id, axis !== null && typeof axis === 'object', 'dateAxis must be a map');
  const captured = captureConstructionFields(axis, ['acquisitionTimes', 'temporalContext']);
  const context = captured.temporalContext;
  validateRequirement(
    id,
    context !== null && typeof context === 'object',
    'dateAxis.temporalContext must describe an irregular Int64 time axis'
  );
  const temporalContext = captureConstructionFields(context, [
    'unit',
    'epoch',
    'encoding',
    'timeZone',
    'axis'
  ]);
  const temporalAxis = temporalContext.axis;
  const capturedAxis =
    !temporalAxis || typeof temporalAxis !== 'object'
      ? temporalAxis
      : temporalAxis.kind === 'regular'
        ? captureConstructionFields(temporalAxis, ['kind', 'step'])
        : captureConstructionFields(temporalAxis, ['kind']);
  return Object.freeze({
    acquisitionTimes: captured.acquisitionTimes,
    temporalContext: Object.freeze({
      ...temporalContext,
      axis: capturedAxis
    })
  });
}

/** Validates a date axis and returns the ticks per year of its unit. */
export function resolveGPURasterIrregularDateAxis(
  id: string,
  axis: GPURasterIrregularDateAxis,
  sliceCount: number
): number {
  const context = resolveGPUTemporalContext(id, axis.temporalContext, {
    encodings: ['int64-words'],
    axisKinds: ['irregular']
  });
  validateSinglePackedView(axis.acquisitionTimes, ['uint32x2'], `${id} dateAxis.acquisitionTimes`);
  validateRequirement(
    id,
    axis.acquisitionTimes.length >= sliceCount,
    'dateAxis.acquisitionTimes must hold one row per slice'
  );
  return getGPURasterTicksPerYear(context.unit);
}

/** Checks that the acquisition-time view belongs to `graph`. */
export function validateGPURasterDateAxisGraph<Parameters>(
  id: string,
  graph: GPUCommandGraph<Parameters>,
  axis: GPURasterIrregularDateAxis
): void {
  validateGraphViewsBelongToGraph(id, graph, [axis.acquisitionTimes]);
}

/** Ticks of `unit` in one Gregorian mean year. */
export function getGPURasterTicksPerYear(unit: ArrowAnalyticsTimeUnit): number {
  return GPU_RASTER_SECONDS_PER_YEAR * TICKS_PER_SECOND[unit];
}

/**
 * Centred fractional years of a strictly increasing acquisition series, for CPU-side use such as
 * choosing a regular output grid. Matches the axis the kernels build from the same words.
 * Distinct dates can share a float32 coordinate; use GPURasterTemporalResample.targetTimes
 * for exact acquisition identity instead of fractional-year matching.
 */
export function getGPURasterCentredFractionalYears(
  times: BigInt64Array,
  unit: ArrowAnalyticsTimeUnit
): Float32Array {
  const ticksPerYear = Math.fround(getGPURasterTicksPerYear(unit));
  const yearsPerTick = Math.fround(1 / ticksPerYear);
  const midpoint = times[0] + (times[times.length - 1] - times[0]) / 2n;
  return Float32Array.from(times, time => {
    // Match word conversion followed by one multiplication by the pinned float32 reciprocal.
    // Converting the whole BigInt through float64 can double-round near a float32 midpoint.
    const difference = time - midpoint;
    const magnitude = difference < 0n ? -difference : difference;
    const high = Math.fround(Number(magnitude >> 32n));
    const low = Math.fround(Number(magnitude & 0xffffffffn));
    const roundedMagnitude = Math.fround(high * 4294967296 + low);
    return Math.fround((difference < 0n ? -roundedMagnitude : roundedMagnitude) * yearsPerTick);
  });
}

/** Binding the declarations of {@link getGPURasterDateAxisDeclarations} read. */
export function getGPURasterDateAxisBinding(axis: GPURasterIrregularDateAxis): WGSLKernelBinding {
  return {name: 'acquisitionTimes', view: axis.acquisitionTimes, type: 'u32', access: 'read'};
}

/**
 * WGSL declaring `rasterSliceYears(slice)`, the centred fractional year of a slice, and
 * `rasterYearsBetween(later, earlier)`, the exact elapsed years between two slices. Elapsed years
 * come straight from the Int64 words, so a difference of nearby dates keeps full float32 precision
 * even far from the centre. Requires the binding of {@link getGPURasterDateAxisBinding}.
 */
export function getGPURasterDateAxisDeclarations(ticksPerYear: number, sliceCount: number): string {
  return `${TIME_WORDS_WGSL}
const RASTER_AXIS_YEARS_PER_TICK: f32 = ${getWGSLFloatLiteral(Math.fround(1 / Math.fround(ticksPerYear)))};
${RASTER_DATE_AXIS_LOAD_WGSL}
fn rasterAxisMidpoint() -> vec2<u32> {
  let first = rasterAxisWords(0u);
  let difference = timeWordsSubtract(rasterAxisWords(${sliceCount - 1}u), first);
  let low = first.x + ((difference.x >> 1u) | (difference.y << 31u));
  return vec2<u32>(low, first.y + (difference.y >> 1u) + select(0u, 1u, low < first.x));
}
fn rasterSliceYears(slice: u32) -> f32 {
  return timeWordsDifferenceToF32(rasterAxisWords(slice), rasterAxisMidpoint()) * RASTER_AXIS_YEARS_PER_TICK;
}
fn rasterYearsBetween(later: u32, earlier: u32) -> f32 {
  return timeWordsDifferenceToF32(rasterAxisWords(later), rasterAxisWords(earlier)) * RASTER_AXIS_YEARS_PER_TICK;
}
`;
}

const RASTER_DATE_AXIS_LOAD_WGSL = `fn rasterAxisWords(slice: u32) -> vec2<u32> {
  return vec2<u32>(acquisitionTimes[acquisitionTimesOffset + 2u * slice], acquisitionTimes[acquisitionTimesOffset + 2u * slice + 1u]);
}`;

/** Exact acquisition words and shared Int64 arithmetic, for kernels that do not need years. */
export const RASTER_DATE_AXIS_WORDS_WGSL = `${TIME_WORDS_WGSL}
${RASTER_DATE_AXIS_LOAD_WGSL}`;

/** Generate a bound search for signed raster dates. The shared uint64 search uses unsigned order. */
export function getGPURasterDateBoundWGSL(
  functionName: string,
  dateReader: string,
  rowCount: number,
  bound: 'lower' | 'upper'
): string {
  return `fn ${functionName}(date: vec2<u32>) -> u32 {
  var lower = 0u;
  var upper = ${rowCount}u;
  for (var searchStep = 0u; searchStep < ${Math.ceil(Math.log2(rowCount + 1))}u; searchStep++) {
    if (lower == upper) { break; }
    let middle = lower + (upper - lower) / 2u;
    if (timeWordsCompare(${dateReader}(middle), date) ${bound === 'upper' ? '<=' : '<'} 0i) {
      lower = middle + 1u;
    } else {
      upper = middle;
    }
  }
  return lower;
}`;
}
