// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {afterAll, expect, it} from 'vitest';
import {
  GPURasterBFASTBreakpoints,
  type GPURasterBFASTBreakpointsProps
} from '../../../src/raster-analysis/bfast/gpu-raster-bfast-breakpoints';
import {
  getGPURasterBFASTInterceptMOSUMCalibrationValues,
  getGPURasterBFASTMOSUMCalibrationValues
} from '../../../src/raster-analysis/bfast/bfast-mosum-parameters';
import {
  GPURasterBFASTMonitor,
  type GPURasterBFASTMonitorProps
} from '../../../src/raster-analysis/raster-time-series/gpu-raster-bfast-monitor';
import {
  CORE_PRIVATE_MEMORY_LIMIT_BYTES,
  createNullWebGPUDevice,
  createVectorView,
  getParsedKernelSources,
  getPrivateMemoryBytes
} from '../../utils/gpu-contributor-test-utils';
import {
  CLOSE_LEVEL_BREAK_FIXTURE,
  findBreakpointsByEnumeration,
  getBrownianMaximumTail,
  getMonitorProbabilityForFixture,
  getMonitorStatisticForFixture,
  LEVEL_BREAK_FIXTURE,
  MONITOR_TEST_QUANTILES
} from './bfast-reference';

const device = createNullWebGPUDevice();
afterAll(() => device.destroy());

function createFixture() {
  const graph = new GPUCommandGraph(device);
  const view = <Format extends 'float32' | 'uint32' | 'uint32x2'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, name, format, length);
  const common = {
    cellCount: 2,
    sliceCount: 24,
    historySliceCount: 16,
    values: view('values', 'float32', 48),
    mask: view('mask', 'uint32', 48),
    parameters: view('parameters', 'float32', 3),
    dateAxis: {
      acquisitionTimes: view('dates', 'uint32x2', 24),
      temporalContext: {
        encoding: 'int64-words',
        unit: 'second',
        epoch: 0n,
        axis: {kind: 'irregular'}
      }
    } as const
  };
  const breakpoints: GPURasterBFASTBreakpointsProps = {
    ...common,
    harmonicCount: 1,
    includeTrend: false,
    maximumBreakCount: 2,
    minimumSegmentLength: 4,
    output: {
      breakCount: view('break-count', 'uint32', 2),
      breakSlices: view('break-slices', 'uint32', 4),
      validity: view('validity', 'uint32', 2)
    }
  };
  const monitor: GPURasterBFASTMonitorProps = {
    ...common,
    harmonicCount: 0,
    includeTrend: false,
    mosumCalibration: view('table', 'float32', 8),
    output: {
      coefficients: view('coefficients', 'float32', 2),
      scores: view('scores', 'float32', 4),
      cellSummary: view('summary', 'uint32', 6),
      pValue: view('p-value', 'float32', 2)
    }
  };
  return {graph, view, breakpoints, monitor};
}

it('enumerates two changes across gaps, retains no-break models, and rejects insufficient history', () => {
  const years = Array.from({length: 18}, (_, slice) => slice / 4);
  const noise = years.map((_, slice) => (slice % 2 ? -1 : 1));
  const values = noise.map((value, slice) => value + [0, 10, -7][Math.floor(slice / 6)]);
  const mask = years.map((_, slice) => Number(slice !== 6));
  values[12] = NaN;
  const options = {
    historySliceCount: 18,
    minimumSegmentLength: 4,
    maximumBreakCount: 3,
    harmonicCount: 0,
    includeTrend: false
  };
  // The first valid observations of the second and third regimes are slices 7 and 13.
  expect(findBreakpointsByEnumeration(values, mask, years, options)).toEqual([7, 13]);
  expect(findBreakpointsByEnumeration(noise, mask, years, options)).toEqual([]);
  expect(
    findBreakpointsByEnumeration(
      noise,
      years.map(() => 0),
      years,
      options
    )
  ).toBeNull();
});

it('calibrates the absolute monitoring maximum, including a history-spanning first window', () => {
  const signal = 1 + 12 * Math.sqrt(2 / 7);
  const statistic = getMonitorStatisticForFixture([signal, 1000, -1, 0], [1, 0, 0, 0]);
  expect(statistic).toBeCloseTo(1.5, 12);
  expect(getMonitorProbabilityForFixture(statistic)).toBeCloseTo(0.15, 12);
  expect(getMonitorProbabilityForFixture(4)).toBe(0.02);
  expect(getMonitorProbabilityForFixture(0)).toBe(1);
  expect(getMonitorStatisticForFixture([signal], [0])).toBeNaN();
});

it('uses the measured positive RSS and fits trends even when the time unit is much larger than the interval', () => {
  const years = CLOSE_LEVEL_BREAK_FIXTURE.map((_, slice) => slice);
  const oneBreakResidual = 273 - 33 ** 2 / 8;
  const twoBreakResidual = 273 - 33 ** 2 / 4;
  expect(oneBreakResidual / twoBreakResidual).toBe(182.5);
  expect(12 * Math.log(oneBreakResidual / twoBreakResidual)).toBeGreaterThan(2 * Math.log(12));
  expect(
    findBreakpointsByEnumeration(
      CLOSE_LEVEL_BREAK_FIXTURE,
      years.map(() => 1),
      years,
      {
        historySliceCount: 12,
        minimumSegmentLength: 4,
        maximumBreakCount: 2,
        harmonicCount: 0,
        includeTrend: false
      }
    )
  ).toEqual([4, 8]);
  const line = [0, 1, 2, 3];
  expect(
    findBreakpointsByEnumeration(
      line,
      [1, 1, 1, 1],
      line.map(second => second / 31556952),
      {
        historySliceCount: 4,
        minimumSegmentLength: 3,
        maximumBreakCount: 2,
        harmonicCount: 0,
        includeTrend: true
      }
    )
  ).toEqual([]);
});

it('reproduces the full-window two-sided monitoring row from the Brownian maximum law', () => {
  const row = getGPURasterBFASTInterceptMOSUMCalibrationValues();
  expect(Array.from(row.subarray(0, 2))).toEqual([1, 2]);
  expect(Array.from(row).filter((_, index) => index >= 2 && index % 2 === 0)).toEqual([
    1.5, 2, 2.5
  ]);
  for (let index = 2; index < row.length; index += 2) {
    expect(row[index + 1]).toBeCloseTo(getBrownianMaximumTail(row[index]), 7);
  }
  expect(getBrownianMaximumTail(2)).toBeCloseTo(0.091000523846366, 12);
});

it('selects the best complete partition even when the best single break is absent from it', () => {
  const years = LEVEL_BREAK_FIXTURE.map((_, slice) => slice);
  const mask = years.map(() => 1);
  const options = {
    historySliceCount: LEVEL_BREAK_FIXTURE.length,
    minimumSegmentLength: 4,
    harmonicCount: 0,
    includeTrend: false
  };
  // With one break the minimum RSS is 400 at slice 8. With two it is 72 at slices 4 and 12.
  expect(
    findBreakpointsByEnumeration(LEVEL_BREAK_FIXTURE, mask, years, {
      ...options,
      maximumBreakCount: 1
    })
  ).toEqual([8]);
  expect(
    findBreakpointsByEnumeration(LEVEL_BREAK_FIXTURE, mask, years, {
      ...options,
      maximumBreakCount: 2
    })
  ).toEqual([4, 12]);
});

it('refuses unusable breakpoint construction props with named limits', () => {
  const {view, breakpoints} = createFixture();
  const cases: [Partial<GPURasterBFASTBreakpointsProps>, RegExp][] = [
    [{cellCount: 0}, /cellCount must be an integer in \[1,/],
    [{sliceCount: 257}, /sliceCount must be an integer in \[2, 256\]/],
    [{harmonicCount: 4}, /harmonicCount must be an integer in \[0, 3\]/],
    [{includeTrend: 1 as never}, /includeTrend must be boolean/],
    [{sliceCount: 40, historySliceCount: 33}, /historySliceCount must be an integer in \[4, 32\]/],
    [{minimumSegmentLength: 3}, /minimumSegmentLength must be an integer in \[4, 16\]/],
    [{maximumBreakCount: 5}, /maximumBreakCount must be an integer in \[1, 4\]/],
    [{parameters: undefined}, /parameters must be a data graph view of float32/],
    [{values: view('short-values', 'float32', 47)}, /values.length must be an integer in \[48,/],
    [{mask: view('short-mask', 'uint32', 47)}, /mask.length must be an integer in \[48,/],
    [
      {output: {...breakpoints.output, breakCount: view('short-count', 'uint32', 1)}},
      /output.breakCount.length must be an integer in \[2,/
    ],
    [
      {output: {...breakpoints.output, breakSlices: view('short-breaks', 'uint32', 3)}},
      /output.breakSlices.length must be an integer in \[4,/
    ],
    [
      {output: {...breakpoints.output, validity: view('short-validity', 'uint32', 1)}},
      /output.validity.length must be an integer in \[2,/
    ],
    [
      {output: {...breakpoints.output, validity: breakpoints.output.breakCount}},
      /output\[2\] chunk 0 logical byte ranges must not overlap/
    ]
  ];
  for (const [overrides, message] of cases) {
    expect(() => new GPURasterBFASTBreakpoints({...breakpoints, ...overrides})).toThrow(
      new RegExp(`^raster-bfast-breakpoints ${message.source}`)
    );
  }
});

it('validates paired calibration ports, table length, and p-value capacity', () => {
  const {view, monitor} = createFixture();
  const cases: [Partial<GPURasterBFASTMonitorProps>, RegExp][] = [
    [{mosumCalibration: undefined}, /mosumCalibration and output.pValue must be supplied together/],
    [
      {output: {...monitor.output, pValue: undefined}},
      /mosumCalibration and output.pValue must be supplied together/
    ],
    [
      {mosumCalibration: view('wrong-format', 'uint32', 8) as never},
      /mosumCalibration must have format float32/
    ],
    [
      {mosumCalibration: view('partial-pair', 'float32', 7)},
      /mosumCalibration quantile count .*\[2, 32\]/
    ],
    [
      {mosumCalibration: view('oversized-calibration', 'float32', 68)},
      /mosumCalibration quantile count .*\[2, 32\]/
    ],
    [
      {output: {...monitor.output, pValue: view('short-probability', 'float32', 1)}},
      /output.pValue.length must be an integer in \[2,/
    ]
  ];
  for (const [overrides, message] of cases) {
    expect(() => new GPURasterBFASTMonitor({...monitor, ...overrides})).toThrow(
      new RegExp(`^raster-bfast-monitor ${message.source}`)
    );
  }
});

it('packs validated float32 quantiles into an offset target and preserves surrounding values', () => {
  const settings = {bandwidth: 0.25, monitoringHorizon: 3, quantiles: MONITOR_TEST_QUANTILES};
  const backing = new Float32Array(12).fill(-1);
  const target = backing.subarray(1);
  const packed = getGPURasterBFASTMOSUMCalibrationValues(settings, target);
  expect(packed.length).toBe(8);
  expect(packed.buffer).toBe(target.buffer);
  expect(packed.byteOffset).toBe(target.byteOffset);
  expect(backing).toEqual(Float32Array.of(-1, 0.25, 3, 1, 0.2, 2, 0.1, 3, 0.02, -1, -1, -1));
  expect(() => getGPURasterBFASTMOSUMCalibrationValues(settings, target.subarray(0, 7))).toThrow(
    /^raster-bfast-monitor target must hold 8 values/
  );
  expect(() => getGPURasterBFASTMOSUMCalibrationValues({...settings, bandwidth: 0})).toThrow(
    /^raster-bfast-monitor mosumCalibration.bandwidth must be float32/
  );
  expect(() =>
    getGPURasterBFASTMOSUMCalibrationValues({...settings, monitoringHorizon: Infinity})
  ).toThrow(
    /^raster-bfast-monitor mosumCalibration.monitoringHorizon must be finite float32 above 1/
  );
  expect(() => getGPURasterBFASTMOSUMCalibrationValues({...settings, quantiles: []})).toThrow(
    /^raster-bfast-monitor mosumCalibration.quantiles.length must be an integer in \[2, 32\]/
  );
  expect(() =>
    getGPURasterBFASTMOSUMCalibrationValues({
      ...settings,
      quantiles: [
        {criticalValue: 1, pValue: 0.5},
        {criticalValue: 1 + 1e-9, pValue: 0.1}
      ]
    })
  ).toThrow(/^raster-bfast-monitor mosumCalibration.quantiles criticalValue .*strictly increasing/);
  expect(() =>
    getGPURasterBFASTMOSUMCalibrationValues({
      ...settings,
      quantiles: [
        {criticalValue: 1, pValue: 0.5},
        {criticalValue: 2, pValue: 0.5}
      ]
    })
  ).toThrow(/^raster-bfast-monitor mosumCalibration.quantiles pValue .*strictly decreasing/);
});

it('captures shape and outputs for deferred declaration and parses both bounded WGSL routes', () => {
  const {graph, breakpoints, monitor} = createFixture();
  const search = new GPURasterBFASTBreakpoints(breakpoints);
  const calibrated = new GPURasterBFASTMonitor(monitor);
  breakpoints.maximumBreakCount = 12;
  breakpoints.output.breakCount = breakpoints.output.breakSlices;
  monitor.mosumCalibration = undefined;
  monitor.output.pValue = undefined;
  const searchNodes = search.getCommandNodes(graph);
  const monitorNodes = calibrated.getCommandNodes(graph);
  expect(searchNodes).toHaveLength(search.estimatedCommandNodeCount);
  expect(monitorNodes).toHaveLength(2);
  expect(monitorNodes).toHaveLength(calibrated.estimatedCommandNodeCount);
  const searchSources = getParsedKernelSources(searchNodes);
  expect(searchSources.size).toBe(1);
  expect([...searchSources.values()][0]).toContain('var previousEnds: array<u32, 51>');
  const monitorSources = getParsedKernelSources(monitorNodes);
  expect(monitorSources.size).toBe(2);
  expect([...monitorSources.values()].join('\n')).toContain('quantile < 3u');
});

it('keeps the maximal breakpoint configuration inside the private-memory budget', () => {
  const {graph, view, breakpoints} = createFixture();
  const nodes = new GPURasterBFASTBreakpoints({
    ...breakpoints,
    cellCount: 1,
    sliceCount: 32,
    historySliceCount: 32,
    maximumBreakCount: 4,
    minimumSegmentLength: 9,
    harmonicCount: 3,
    includeTrend: true,
    dateAxis: {...breakpoints.dateAxis, acquisitionTimes: view('long-dates', 'uint32x2', 32)}
  }).getCommandNodes(graph);
  const {configurations} = getParsedKernelSources(nodes);
  expect(configurations).toHaveLength(1);
  expect(getPrivateMemoryBytes(configurations[0])).toBeLessThanOrEqual(
    CORE_PRIVATE_MEMORY_LIMIT_BYTES
  );
});

it('lowers each cell chunk independently while sharing the packed calibration table', () => {
  const {graph, view, monitor, breakpoints} = createFixture();
  const chunks = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    recordWidth: number
  ) =>
    createVectorView(name, format, [
      view(`${name}-first`, format, recordWidth),
      view(`${name}-second`, format, recordWidth)
    ]);
  const values = chunks('chunk-values', 'float32', 24);
  const mask = chunks('chunk-mask', 'uint32', 24);
  const search = new GPURasterBFASTBreakpoints({
    ...breakpoints,
    values,
    mask,
    output: {
      breakCount: chunks('chunk-count', 'uint32', 1),
      breakSlices: chunks('chunk-breaks', 'uint32', 2),
      validity: chunks('chunk-validity', 'uint32', 1)
    }
  });
  const calibrated = new GPURasterBFASTMonitor({
    ...monitor,
    values,
    mask,
    output: {
      coefficients: chunks('chunk-coefficients', 'float32', 1),
      scores: chunks('chunk-scores', 'float32', 2),
      cellSummary: chunks('chunk-summary', 'uint32', 3),
      pValue: chunks('chunk-p-values', 'float32', 1)
    }
  });
  expect(search.estimatedCommandNodeCount).toBe(2);
  expect(search.getCommandNodes(graph)).toHaveLength(2);
  expect(calibrated.estimatedCommandNodeCount).toBe(4);
  expect(calibrated.getCommandNodes(graph)).toHaveLength(4);
});
