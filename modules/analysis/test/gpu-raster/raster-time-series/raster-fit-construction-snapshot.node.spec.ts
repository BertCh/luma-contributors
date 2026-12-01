// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  GPURasterCOLDMonitor,
  type GPURasterCOLDMonitorProps
} from '../../../src/raster-analysis/raster-time-series/gpu-raster-cold-monitor';
import {GPURasterHANTS} from '../../../src/raster-analysis/raster-time-series/gpu-raster-hants';
import type {GPURasterIrregularDateAxis} from '../../../src/raster-analysis/raster-time-series/raster-irregular-date-axis';
import {createKernelAuditContext} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {getGPUCommandNodeKernelSources} from '../../utils/gpu-contributor-test-utils';

it('keeps the constructed HANTS coefficient columns and date unit on the packed route', () => {
  const {device, graph, view} = createKernelAuditContext('hants-construction');
  try {
    const coefficients = view('float32', 3);
    const acquisitionTimes = view('uint32x2', 6);
    const dateAxis: GPURasterIrregularDateAxis = {
      acquisitionTimes,
      temporalContext: {
        encoding: 'int64-words',
        unit: 'second',
        epoch: 'unix',
        axis: {kind: 'irregular'}
      }
    };
    const props = {
      cellCount: 1,
      sliceCount: 6,
      values: view('float32', 6),
      parameters: view('float32', 3),
      harmonicCount: 1,
      dateAxis,
      output: {
        smoothed: view('float32', 6),
        coefficients,
        status: view('uint32', 1)
      }
    };
    const hants = new GPURasterHANTS(props);
    props.harmonicCount = 2;
    props.output.coefficients = view('float32', 5);
    dateAxis.temporalContext.unit = 'millisecond';

    const [kernel] = getGPUCommandNodeKernelSources(hants.getCommandNodes(graph));
    expect(kernel.source).toContain('let minimumSupport = 3u + overdetermination;');
    expect(hants.props.output.coefficients).toBe(coefficients);
    expect(hants.props.dateAxis?.acquisitionTimes).toBe(acquisitionTimes);
    expect(hants.props.dateAxis?.temporalContext.unit).toBe('second');
    expect(kernel.source).toContain(
      'const RASTER_AXIS_YEARS_PER_TICK: f32 = 3.1688738744151124e-8;'
    );
  } finally {
    device.destroy();
  }
});

it('keeps the constructed COLD fit limit, packed coefficient layout and date unit', () => {
  const {device, graph, view} = createKernelAuditContext('cold-construction');
  try {
    const acquisitionTimes = view('uint32x2', 12);
    const props: GPURasterCOLDMonitorProps = {
      cellCount: 1,
      sliceCount: 12,
      bandCount: 1,
      values: view('float32', 12),
      parameters: view('float32', 7),
      dateAxis: {
        acquisitionTimes,
        temporalContext: {
          encoding: 'int64-words',
          unit: 'second',
          epoch: 'unix',
          axis: {kind: 'irregular'}
        }
      },
      maximumCoefficientCount: 4,
      maximumSegmentCount: 1,
      output: {
        segments: view('uint32', 4),
        coefficients: view('float32', 8),
        segmentStatistics: view('float32', 2),
        cellSummary: view('uint32', 3)
      }
    };
    const cold = new GPURasterCOLDMonitor(props);
    props.maximumCoefficientCount = 8;
    props.bandCount = 2;
    props.dateAxis.acquisitionTimes = view('uint32x2', 12);
    props.dateAxis.temporalContext.unit = 'millisecond';

    const [kernel] = getGPUCommandNodeKernelSources(cold.getCommandNodes(graph));
    expect(kernel.source).toContain('return min(4u, select(select(4u, 6u');
    expect(kernel.source).toContain('var<private> fitCoefficients: array<f32, 8>;');
    expect(kernel.source).toContain('coefficientsOffset + (base * 1u + band) * 8u + column');
    expect(cold.props.dateAxis.acquisitionTimes).toBe(acquisitionTimes);
    expect(cold.props.dateAxis.temporalContext.unit).toBe('second');
    expect(kernel.source).toContain(
      'const RASTER_AXIS_YEARS_PER_TICK: f32 = 3.1688738744151124e-8;'
    );
  } finally {
    device.destroy();
  }
});
