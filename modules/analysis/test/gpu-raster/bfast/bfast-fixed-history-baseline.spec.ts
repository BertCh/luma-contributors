// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import type {GPUTemporalContext} from '../../../src/analysis-core/contracts/temporal-context';
import {getGPURasterBFASTInterceptMOSUMCalibrationValues} from '../../../src/raster-analysis/bfast/bfast-mosum-parameters';
import {GPURasterBFASTBreakpoints} from '../../../src/raster-analysis/bfast/gpu-raster-bfast-breakpoints';
import {
  GPURasterBFASTMonitor,
  getGPURasterBFASTMonitorParameterValues
} from '../../../src/raster-analysis/raster-time-series/gpu-raster-bfast-monitor';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {createRasterTimeSeriesHarness} from '../raster-time-series/raster-time-series-test-utils';
import {LEVEL_BREAK_FIXTURE, MONITOR_HISTORY} from './bfast-reference';

const CONTEXT: GPUTemporalContext = {
  unit: 'second',
  epoch: 0n,
  encoding: 'int64-words',
  axis: {kind: 'irregular'}
};

// The spec can also run against the pre-stable-history revision. Capture and compare on the
// same adapter, using raw u32 reads from the f32 buffers to preserve NaN payloads and signed zeros.
it('checks fixed-history and retrospective outputs against an optional pre-change capture', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  const {graph} = harness;
  const outputs = new Map<string, ReturnType<typeof createOutputBuffer>>();
  const output = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => {
    const buffer = createOutputBuffer(device, length);
    outputs.set(name, buffer);
    const handle = graph.importBuffer(
      {id: name, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return graph.createDataView(handle, {format, length});
  };
  const dateAxis = {
    acquisitionTimes: harness.words(BigInt64Array.from({length: 16}, (_, slice) => BigInt(slice))),
    temporalContext: CONTEXT
  };
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const monitorSeries = [
      ...MONITOR_HISTORY,
      NaN,
      ...new Array<number>(6).fill(0),
      1 + (16 * Math.SQRT2) / Math.sqrt(7)
    ];
    const values = harness.floats(monitorSeries);
    const parameters = harness.floats(
      getGPURasterBFASTMonitorParameterValues({bandwidth: 1, criticalValue: 1.99})
    );
    const calibration = harness.floats(getGPURasterBFASTInterceptMOSUMCalibrationValues());
    for (const route of ['fixed', 'calibrated', 'calibrated-scratch']) {
      graph.add(
        new GPURasterBFASTMonitor({
          id: route,
          cellCount: 1,
          sliceCount: 16,
          historySliceCount: 8,
          includeTrend: false,
          harmonicCount: 0,
          values,
          parameters,
          dateAxis,
          mosumCalibration: route === 'fixed' ? undefined : calibration,
          output: {
            coefficients: output(`${route}-coefficients`, 'float32', 1),
            scores: output(`${route}-scores`, 'float32', 2),
            cellSummary: output(`${route}-summary`, 'uint32', 3),
            process:
              route === 'calibrated-scratch' ? undefined : output(`${route}-process`, 'float32', 8),
            pValue: route === 'fixed' ? undefined : output(`${route}-probability`, 'float32', 1)
          }
        })
      );
    }
    graph.add(
      new GPURasterBFASTBreakpoints({
        cellCount: 1,
        sliceCount: 16,
        includeTrend: false,
        harmonicCount: 0,
        minimumSegmentLength: 4,
        maximumBreakCount: 2,
        values: harness.floats(LEVEL_BREAK_FIXTURE),
        parameters,
        dateAxis,
        output: {
          breakCount: output('retrospective-count', 'uint32', 1),
          breakSlices: output('retrospective-breaks', 'uint32', 2),
          validity: output('retrospective-validity', 'uint32', 1)
        }
      })
    );
    compiled = graph.compile();
    submitGraph(device, compiled, undefined);
    const words: Record<string, number[]> = {};
    for (const [name, buffer] of outputs) words[name] = await readUint32(buffer);
    expect(words['fixed-summary']).toEqual([15, 0, 8]);
    expect(words['retrospective-breaks']).toEqual([4, 12]);
    expect((await readFloat32(outputs.get('calibrated-probability')!))[0]).toBeCloseTo(
      0.091000523846366,
      5
    );
    const baseline = import.meta.env['VITE_BFAST_FIXED_HISTORY_BASELINE'];
    if (baseline) expect(words).toEqual(JSON.parse(baseline));
    if (import.meta.env['VITE_BFAST_CAPTURE_FIXED_HISTORY'] === '1') {
      console.log(`BFAST_FIXED_HISTORY_WORDS ${JSON.stringify(words)}`);
    }
  } finally {
    try {
      compiled?.destroy();
    } finally {
      harness.destroy();
      for (const buffer of outputs.values()) buffer.destroy();
    }
  }
});
