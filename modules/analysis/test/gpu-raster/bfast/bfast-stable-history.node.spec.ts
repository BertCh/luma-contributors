// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {afterAll, expect, it} from 'vitest';
import {
  GPURasterBFASTMonitor,
  getGPURasterBFASTMonitorParameterValues,
  type GPURasterBFASTMonitorProps
} from '../../../src/raster-analysis/raster-time-series/gpu-raster-bfast-monitor';
import {
  CORE_PRIVATE_MEMORY_LIMIT_BYTES,
  createNullWebGPUDevice,
  createVectorView,
  getParsedKernelSources,
  getPrivateMemoryBytes,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  getFarSeasonalFixtures,
  getInterceptStableHistoryFixtures,
  getResponseLimitFixtures,
  getRisingBoundaryFixtures,
  getSecondSpacedTrendFixtures,
  getSeasonalStableHistoryFixtures,
  getWideTrendFixtures,
  monitorStableHistoryByEnumeration
} from './bfast-stable-history-reference';

const device = createNullWebGPUDevice();
const MISSING_SLICE = 0xffffffff;
afterAll(() => device.destroy());

function createFixture() {
  const graph = new GPUCommandGraph(device);
  const view = <Format extends 'float32' | 'uint32' | 'uint32x2'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, name, format, length);
  const stableHistory = {minimumSegmentLength: 4, maximumBreakCount: 2};
  const props = {
    cellCount: 2,
    sliceCount: 20,
    historySliceCount: 16,
    harmonicCount: 0,
    includeTrend: false,
    stableHistory,
    values: view('values', 'float32', 40),
    mask: view('mask', 'uint32', 40),
    parameters: view('parameters', 'float32', 3),
    dateAxis: {
      acquisitionTimes: view('times', 'uint32x2', 20),
      temporalContext: {
        encoding: 'int64-words',
        unit: 'second',
        epoch: 0n,
        axis: {kind: 'irregular'}
      }
    } as const,
    output: {
      coefficients: view('coefficients', 'float32', 2),
      scores: view('scores', 'float32', 4),
      cellSummary: view('summary', 'uint32', 6),
      historyStart: view('history-start', 'uint32', 2),
      process: view('process', 'float32', 8)
    }
  } satisfies GPURasterBFASTMonitorProps;
  return {graph, view, props};
}

it('selects the last historical regime and crosses only on valid monitoring observations', () => {
  const {cases, ticks, options} = getInterceptStableHistoryFixtures();
  const reference = cases.map(({values, mask}) =>
    monitorStableHistoryByEnumeration(values, mask, ticks, options)
  );
  expect(reference.map(({historyStart}) => historyStart)).toEqual([1, 9, MISSING_SLICE, 0, 1, 8]);
  expect(reference.map(({summary}) => summary)).toEqual([
    [MISSING_SLICE, 0, 15],
    [18, 0, 7],
    [MISSING_SLICE, 3, 0],
    [MISSING_SLICE, 2, 16],
    [MISSING_SLICE, 0, 15],
    [MISSING_SLICE, 0, 8]
  ]);
  // Final history is [9, 11, 9, 11, 9, 11, 9]. Its mean is 69/7 and the process
  // denominator is sqrt(8). The first two retained windows sum to 24/7 and 38/7.
  expect(reference[1].coefficients[0]).toBeCloseTo(69 / 7, 12);
  expect(reference[1].process[0]).toBeNaN();
  expect(reference[1].process[1]).toBeCloseTo(24 / (7 * Math.sqrt(8)), 12);
  expect(reference[1].process[2]).toBeCloseTo(38 / (7 * Math.sqrt(8)), 12);
  expect(reference[4].scores[0]).toBeNaN();
  expect(reference[4].scores[1]).toBe(0);
});

it('fits the seasonal design on actual dates and detects a negative monitoring event', () => {
  const {cases, ticks, options} = getSeasonalStableHistoryFixtures();
  const reference = cases.map(({values, mask}) =>
    monitorStableHistoryByEnumeration(values, mask, ticks, options)
  );
  expect(reference.map(({historyStart}) => historyStart)).toEqual([0, 8, MISSING_SLICE]);
  expect(reference.map(({summary}) => summary)).toEqual([
    [MISSING_SLICE, 0, 16],
    [18, 0, 8],
    [MISSING_SLICE, 3, 0]
  ]);
  // The axis midpoint is 2.5 years, which reverses both harmonic columns. Balanced
  // history noise is orthogonal to the design and yields processScale = sqrt(8*8/4) = 4.
  [3.875, 0.75, -14, -3].forEach((expected, column) => {
    expect(reference[1].coefficients[column]).toBeCloseTo(expected, 12);
  });
  expect(reference[1].process[1]).toBeCloseTo(-0.5, 12);
  expect(reference[1].process[2]).toBeCloseTo(-1.5, 12);
});

it('resolves single-millisecond phases after a distant forecast and publishes midpoint coefficients', () => {
  for (const farTick of [1n << 31n, 1n << 40n]) {
    const {cases, ticks, options} = getFarSeasonalFixtures(farTick);
    const [{values, mask}] = cases;
    const result = monitorStableHistoryByEnumeration(values, mask, ticks, options);
    expect(result.historyStart).toBe(0);
    expect(result.summary).toEqual([9, 0, 8]);
    // Over the eight historical slices the intercept is zero, cosine is 1, sine is zero
    // and RSS is 2. The full axis midpoint advances the phase by one tick (a quarter cycle).
    expect(result.coefficients[0]).toBeCloseTo(0, 12);
    expect(result.coefficients[1]).toBeCloseTo(0, 12);
    expect(result.coefficients[2]).toBeCloseTo(-1, 12);
    expect(result.process[0]).toBeCloseTo(0, 12);
    expect(result.process[1]).toBeCloseTo(values[9] / Math.sqrt(16 / 5), 12);
  }
});

it('distinguishes an exact wide-spaced trend from noise and fits second-spaced trends', () => {
  const wide = getWideTrendFixtures();
  const [exact, noisy] = wide.cases.map(({values, mask}) =>
    monitorStableHistoryByEnumeration(values, mask, wide.ticks, wide.options)
  );
  expect(exact.historyStart).toBe(0);
  expect(exact.summary).toEqual([MISSING_SLICE, 2, 3]);
  expect(exact.process[0]).toBeNaN();
  expect(noisy.summary).toEqual([3, 0, 3]);

  const seconds = getSecondSpacedTrendFixtures();
  const [{values, mask}] = seconds.cases;
  const fitted = monitorStableHistoryByEnumeration(values, mask, seconds.ticks, seconds.options);
  expect(fitted.summary).toEqual([8, 0, 8]);
  // sum((tick - 3.5) * alternatingNoise) = -4; sum((tick - 3.5)^2) = 42.
  expect(fitted.coefficients[1] / seconds.options.ticksPerYear).toBeCloseTo(2 - 4 / 42, 12);
});

it('uses the rising boundary and the selected suffix count after the flat monitoring range', () => {
  const {cases, ticks, options} = getRisingBoundaryFixtures();
  const [{values, mask}] = cases;
  const result = monitorStableHistoryByEnumeration(values, mask, ticks, options);
  expect(result.historyStart).toBe(4);
  expect(result.summary).toEqual([20, 0, 4]);
  expect(result.process[11]).toBeCloseTo(1.55, 12);
  expect(result.process[11]).toBeGreaterThan(Math.SQRT2);
  expect(result.process[11]).toBeLessThan(Math.sqrt(2 * Math.log(4)));
  expect(result.scores[1]).toBeCloseTo(2 / Math.sqrt(2 * Math.log(17 / 4)), 12);
});

it('reports a selected start and an explicit response-limit status for extreme values', () => {
  const {cases, ticks, options} = getResponseLimitFixtures();
  const [supported, extreme] = cases.map(({values, mask}) =>
    monitorStableHistoryByEnumeration(values, mask, ticks, options)
  );
  expect(supported.summary).toEqual([4, 0, 4]);
  expect(extreme.historyStart).toBe(0);
  expect(extreme.summary).toEqual([MISSING_SLICE, 5, 4]);
  expect(extreme.process[0]).toBeNaN();
});

it('validates encoded bandwidth before packing and rejects a zero-bandwidth oracle window', () => {
  const target = Float32Array.of(9, 8, 7);
  for (const bandwidth of [0, -1, 2, NaN, Infinity, 1e-60]) {
    expect(() =>
      getGPURasterBFASTMonitorParameterValues({bandwidth, criticalValue: 1}, target)
    ).toThrow(/^getGPURasterBFASTMonitorParameterValues bandwidth must encode float32 in \(0, 1\]/);
    expect(target).toEqual(Float32Array.of(9, 8, 7));
  }
  expect(getGPURasterBFASTMonitorParameterValues({bandwidth: 1, criticalValue: 1}, target)).toBe(
    target
  );
  expect(target).toEqual(Float32Array.of(1, 1, 1));
  const {cases, ticks, options} = getInterceptStableHistoryFixtures();
  const {values, mask} = cases[1];
  const result = monitorStableHistoryByEnumeration(values, mask, ticks, {...options, bandwidth: 0});
  expect(result.historyStart).toBe(9);
  expect(result.summary).toEqual([MISSING_SLICE, 4, 7]);
  expect(result.process).toEqual([NaN, NaN, NaN, NaN]);
});

it('refuses unsupported history options and unusable historyStart output with named limits', () => {
  const {props, view} = createFixture();
  const cases: [Partial<GPURasterBFASTMonitorProps>, RegExp][] = [
    [{stableHistory: 1 as never}, /stableHistory must be a map/],
    [
      {stableHistory: undefined},
      /stableHistory and output\.historyStart must be supplied together/
    ],
    [
      {output: {...props.output, historyStart: undefined}},
      /stableHistory and output\.historyStart must be supplied together/
    ],
    [{harmonicCount: 4}, /harmonicCount must be an integer in \[0, 3\]/],
    [{includeTrend: 1 as never}, /includeTrend must be boolean/],
    [
      {historySliceCount: 1},
      /historySliceCount with stableHistory must be an integer in \[2, 19\]/
    ],
    [
      {sliceCount: 34, historySliceCount: 33},
      /historySliceCount with stableHistory must be an integer in \[2, 32\]/
    ],
    [
      {stableHistory: {...props.stableHistory, minimumSegmentLength: 1}},
      /stableHistory\.minimumSegmentLength must be an integer in \[2, 16\]/
    ],
    [
      {stableHistory: {...props.stableHistory, maximumBreakCount: 5}},
      /stableHistory\.maximumBreakCount must be an integer in \[1, 4\]/
    ],
    [
      {output: {...props.output, historyStart: view('wrong-format', 'float32', 2) as never}},
      /output\.historyStart must have format uint32/
    ],
    [
      {output: {...props.output, historyStart: view('short-history-start', 'uint32', 1)}},
      /output\.historyStart\.length must be an integer in \[2,/
    ],
    [
      {output: {...props.output, historyStart: props.output.cellSummary}},
      /output\[3\] chunk 0 logical byte ranges must not overlap/
    ]
  ];
  for (const [overrides, message] of cases) {
    expect(() => new GPURasterBFASTMonitor({...props, ...overrides})).toThrow(
      new RegExp(`^raster-bfast-monitor ${message.source}`)
    );
  }
});

it('captures options and packs the selection-to-fit handoff into the existing summary binding', () => {
  const {graph, props, view} = createFixture();
  const monitor = new GPURasterBFASTMonitor({
    ...props,
    cellCount: 1,
    sliceCount: 256,
    historySliceCount: 32,
    harmonicCount: 3,
    includeTrend: true,
    stableHistory: {minimumSegmentLength: 9, maximumBreakCount: 4},
    values: view('long-values', 'float32', 256),
    mask: view('long-mask', 'uint32', 256),
    dateAxis: {...props.dateAxis, acquisitionTimes: view('long-times', 'uint32x2', 256)},
    output: {
      ...props.output,
      coefficients: view('wide-fit', 'float32', 8),
      process: view('long-process', 'float32', 224)
    }
  });
  monitor.props.stableHistory!.maximumBreakCount = 1;
  monitor.props.output.historyStart = undefined;
  const nodes = monitor.getCommandNodes(graph);
  expect(nodes).toHaveLength(2);
  expect(nodes).toHaveLength(monitor.estimatedCommandNodeCount);
  const {configurations} = getParsedKernelSources(nodes);
  expect(configurations).toHaveLength(2);
  const [selection, fit] = configurations;
  expect(selection.source).toContain('var previousEnds: array<u32, 165>');
  expect(selection.source).toContain('cellSummary[summaryIndex] = selectedStart;');
  expect(selection.source).toContain('divideUint64ByUint32(whole, significand).remainder');
  expect(fit.source).toContain('var slice = selectedHistoryStart;');
  expect(fit.source).toContain('midpointTurns = bfastSeasonalTurns(rasterAxisMidpoint()');
  expect(fit.source).toContain(
    'exactlyLinear && response[slice] == trend * response[lastHistorySlice]'
  );
  expect(fit.source).toContain('position = historyTotal;');
  expect(getStorageBindingCount(fit.source)).toBe(8);
  for (const configuration of configurations) {
    expect(getPrivateMemoryBytes(configuration)).toBeLessThanOrEqual(
      CORE_PRIVATE_MEMORY_LIMIT_BYTES
    );
  }
});

it('plans two commands for each complete cell chunk and requires matching history start chunks', () => {
  const {graph, props, view} = createFixture();
  const chunks = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    width: number
  ) =>
    createVectorView(name, format, [
      view(`${name}-first`, format, width),
      view(`${name}-second`, format, width)
    ]);
  const chunked = {
    ...props,
    values: chunks('chunk-values', 'float32', 20),
    mask: chunks('chunk-mask', 'uint32', 20),
    output: {
      coefficients: chunks('chunk-coefficients', 'float32', 1),
      scores: chunks('chunk-scores', 'float32', 2),
      cellSummary: chunks('chunk-summary', 'uint32', 3),
      historyStart: chunks('chunk-starts', 'uint32', 1),
      process: chunks('chunk-process', 'float32', 4)
    }
  };
  expect(
    () =>
      new GPURasterBFASTMonitor({
        ...chunked,
        output: {...chunked.output, historyStart: props.output.historyStart}
      })
  ).toThrow(/^raster-bfast-monitor output\.historyStart must match the cell chunk topology/);
  const monitor = new GPURasterBFASTMonitor(chunked);
  expect(monitor.estimatedCommandNodeCount).toBe(4);
  expect(monitor.getCommandNodes(graph)).toHaveLength(4);
});
