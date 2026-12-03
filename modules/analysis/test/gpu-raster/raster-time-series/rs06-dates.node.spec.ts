// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {GPURasterClimateAnomaly} from '../../../src/raster-analysis/raster-time-series/gpu-raster-climate-anomaly';
import {GPURasterEOFProjection} from '../../../src/raster-analysis/raster-time-series/gpu-raster-eof-projection';
import {
  GPURasterLaggedCorrelation,
  getGPURasterLaggedCorrelationDateLagValues
} from '../../../src/raster-analysis/raster-time-series/gpu-raster-lagged-correlation';
import {
  GPURasterRollingMean,
  getGPURasterRollingMeanDateParameterValues
} from '../../../src/raster-analysis/raster-time-series/gpu-raster-rolling-mean';
import {
  GPURasterSnapshotCovariance,
  getGPURasterSnapshotCovarianceParameterValues
} from '../../../src/raster-analysis/raster-time-series/gpu-raster-snapshot-covariance';
import {getGPURasterSnapshotEOFDecomposition} from '../../../src/raster-analysis/raster-time-series/raster-snapshot-eof-decomposition';
import {GPURasterStreamingAccumulator} from '../../../src/raster-analysis/raster-time-series/gpu-raster-streaming-accumulator';
import type {GPURasterIrregularDateAxis} from '../../../src/raster-analysis/raster-time-series/raster-irregular-date-axis';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  referenceClimatology,
  referenceDateSlots,
  referenceLaggedCorrelation,
  referenceRollingMean,
  referenceSnapshotField
} from './rs06-date-reference';

function withViews(run: (fixture: ReturnType<typeof makeViews>) => void) {
  const device = createNullWebGPUDevice();
  try {
    run(makeViews(new GPUCommandGraph(device)));
  } finally {
    device.destroy();
  }
}

function makeViews(graph: GPUCommandGraph) {
  let nextBuffer = 0;
  const view = <Format extends 'float32' | 'uint32' | 'uint32x2'>(format: Format, length: number) =>
    createTransientView(graph, `rs06-test-${nextBuffer++}`, format, length);
  const dateAxis: GPURasterIrregularDateAxis = {
    acquisitionTimes: view('uint32x2', 3),
    temporalContext: {
      encoding: 'int64-words',
      axis: {kind: 'irregular'},
      unit: 'nanosecond',
      epoch: 'unix'
    }
  };
  const dateSlots = {boundaries: view('uint32x2', 4), slotIndices: view('uint32', 3)};
  const values = view('float32', 3);
  const mask = view('uint32', 3);
  const streamParameters = view('float32', 5);
  const snapshotParameters = view('float32', 2);
  const state = {counts: view('uint32', 2), sums: view('uint32', 6), status: view('uint32', 2)};
  const weights = view('float32', 1);
  return {
    graph,
    view,
    dateAxis,
    dateSlots,
    rolling: {
      cellCount: 1,
      chunkSliceCount: 3,
      windowLength: 2,
      values,
      mask,
      parameters: streamParameters,
      ring: view('float32', 2),
      seenCount: view('uint32', 1),
      output: view('float32', 3)
    },
    lag: {
      cellCount: 1,
      sliceCount: 3,
      values,
      mask,
      referenceIndex: view('float32', 3),
      parameters: view('float32', 1),
      lags: [1],
      output: {
        correlations: view('float32', 1),
        status: view('uint32', 1),
        pairCount: view('uint32', 1)
      }
    },
    streaming: {
      cellCount: 1,
      chunkSliceCount: 3,
      slotCount: 2,
      values,
      mask,
      parameters: streamParameters,
      state
    },
    anomaly: {
      cellCount: 1,
      chunkSliceCount: 3,
      slotCount: 2,
      values,
      accumulatorParameters: streamParameters,
      state,
      output: {anomaly: view('float32', 3), climatologyMean: view('float32', 2)}
    },
    covariance: {
      cellCount: 1,
      sliceCount: 3,
      values,
      mask,
      weights,
      parameters: snapshotParameters,
      output: {covarianceWords: view('uint32', 18), keptCellCount: view('uint32', 1)}
    },
    projection: {
      cellCount: 1,
      sliceCount: 3,
      modeCount: 1,
      values,
      mask,
      weights,
      parameters: snapshotParameters,
      temporalModes: view('float32', 3),
      singularValues: view('float32', 1),
      output: {eofs: view('float32', 1), status: view('uint32', 1)}
    }
  };
}

it('matches hand-derived irregular windows, exact lags, calendar slots and weighted covariance', () => {
  expect(referenceRollingMean([0n, 2n, 5n, 6n, 20n], [1, 3, 5, 7, 17], 5n, 2)).toEqual([
    NaN,
    NaN,
    4,
    NaN,
    17
  ]);
  const lag = referenceLaggedCorrelation(
    [0n, 2n, 4n, 5n, 7n],
    [1, 2, 3, 4, 5],
    [9, 2, 4, 77, 8],
    2n,
    3
  );
  expect(lag.status).toBe(0);
  expect(lag.pairCount).toBe(3);
  expect(lag.correlation).toBeCloseTo(1, 12);
  const slots = referenceDateSlots(
    [-1n, 0n, 2n, 7n, 8n, 11n, 12n],
    [0n, 2n, 8n, 12n],
    [0, 1, 0],
    2
  );
  expect(slots).toEqual([-1, 0, 1, 1, 0, 0, -1]);
  expect(referenceClimatology(slots, [99, 2, 5, 13, 6, 10, 99], 2)).toEqual({
    counts: [3, 2],
    means: [6, 9],
    deviations: [4, Math.sqrt(32)]
  });
  const {gram} = referenceSnapshotField(
    [0n, 2n, 8n],
    [
      [0, 8, 16],
      [0, 16, 32]
    ],
    [1, 0.25]
  );
  expect(gram[0]).toBeCloseTo(25, 12);
  expect(gram[4]).toBeCloseTo(4, 12);
  expect(gram[8]).toBeCloseTo(27, 12);
});

it('refuses incomplete rolling clock state and invalid durations', () =>
  withViews(({view, rolling, dateAxis}) => {
    const timeRing = view('uint32', 4);
    const parameters = view('uint32', 4);
    expect(() => new GPURasterRollingMean({...rolling, timeRing})).toThrow(
      /raster-rolling-mean timeRing requires dateAxis/
    );
    expect(() => new GPURasterRollingMean({...rolling, dateAxis, timeRing})).toThrow(
      /raster-rolling-mean parameters.*uint32/
    );
    for (const windowDuration of [0n, -1n, 1n << 63n]) {
      expect(() =>
        getGPURasterRollingMeanDateParameterValues({reset: true, windowDuration}, 3)
      ).toThrow(/getGPURasterRollingMeanDateParameterValues windowDuration must be a bigint/);
    }
    expect(
      getGPURasterRollingMeanDateParameterValues({reset: true, windowDuration: 0x200000003n}, 3)
    ).toEqual(Uint32Array.of(1, 3, 3, 2));
    expect(() => new GPURasterRollingMean({...rolling, dateAxis, parameters})).toThrow(
      /raster-rolling-mean timeRing must hold two uint32 words/
    );
    expect(
      () =>
        new GPURasterRollingMean({...rolling, dateAxis, parameters, timeRing: view('uint32', 3)})
    ).toThrow(/raster-rolling-mean timeRing must hold two uint32 words/);
    expect(
      () =>
        new GPURasterRollingMean({...rolling, dateAxis, timeRing, parameters: view('uint32', 3)})
    ).toThrow(/raster-rolling-mean parameters must hold 4 entries/);
  }));

it('refuses invalid lag representations and acquisition view shapes', () =>
  withViews(({view, lag, dateAxis, covariance, projection}) => {
    for (const ticks of [1n << 63n, -(1n << 63n) - 1n]) {
      expect(() => getGPURasterLaggedCorrelationDateLagValues([ticks])).toThrow(
        /getGPURasterLaggedCorrelationDateLagValues lags must be bigint tick offsets/
      );
    }
    expect(getGPURasterLaggedCorrelationDateLagValues([0x200000003n, -1n])).toEqual(
      Uint32Array.of(3, 2, 0xffffffff, 0xffffffff)
    );
    expect(() => new GPURasterLaggedCorrelation({...lag, lags: [1.5]})).toThrow(
      /raster-lagged-correlation lags must be integers/
    );
    expect(
      () =>
        new GPURasterLaggedCorrelation({
          ...lag,
          lags: undefined,
          dateAxis,
          lagTicks: view('uint32x2', 65)
        })
    ).toThrow(/raster-lagged-correlation lagTicks length/);
    expect(
      () =>
        new GPURasterSnapshotCovariance({
          ...covariance,
          dateAxis: {...dateAxis, acquisitionTimes: view('uint32x2', 2)}
        })
    ).toThrow(/raster-snapshot-covariance dateAxis.acquisitionTimes must hold one row per slice/);
    expect(
      () =>
        new GPURasterEOFProjection({
          ...projection,
          dateAxis: {
            ...dateAxis,
            temporalContext: {...dateAxis.temporalContext, axis: {kind: 'regular', step: 2n}}
          }
        })
    ).toThrow(/raster-eof-projection does not support a regular temporal axis/);
    expect(
      () =>
        new GPURasterSnapshotCovariance({
          ...covariance,
          dateAxis: {
            ...dateAxis,
            temporalContext: {...dateAxis.temporalContext, encoding: 'double-single'}
          }
        })
    ).toThrow(/raster-snapshot-covariance does not support double-single times/);
    expect(
      () =>
        new GPURasterSnapshotCovariance({
          ...covariance,
          dateAxis: null as unknown as GPURasterIrregularDateAxis
        })
    ).toThrow(/raster-snapshot-covariance dateAxis must be a map/);
    expect(
      () =>
        new GPURasterSnapshotCovariance({
          ...covariance,
          dateAxis: {acquisitionTimes: dateAxis.acquisitionTimes} as GPURasterIrregularDateAxis
        })
    ).toThrow(
      /raster-snapshot-covariance dateAxis.temporalContext must describe an irregular Int64 time axis/
    );
    expect(
      () =>
        new GPURasterEOFProjection({
          ...projection,
          dateAxis: {
            ...dateAxis,
            acquisitionTimes: view(
              'uint32',
              3
            ) as unknown as GPURasterIrregularDateAxis['acquisitionTimes']
          }
        })
    ).toThrow(/raster-eof-projection dateAxis.acquisitionTimes/);
  }));

it('refuses malformed or ambiguous climatology interval inputs', () =>
  withViews(({view, streaming, anomaly, dateAxis, dateSlots}) => {
    expect(() => new GPURasterStreamingAccumulator({...streaming, dateAxis})).toThrow(
      /raster-streaming-accumulator dateAxis and dateSlots must be supplied together/
    );
    expect(() => new GPURasterClimateAnomaly({...anomaly, dateSlots})).toThrow(
      /raster-climate-anomaly dateAxis and dateSlots must be supplied together/
    );
    expect(
      () =>
        new GPURasterClimateAnomaly({
          ...anomaly,
          dateAxis,
          dateSlots,
          slotIndices: view('uint32', 3)
        })
    ).toThrow(/raster-climate-anomaly .* exclude slotIndices/);
    expect(
      () =>
        new GPURasterClimateAnomaly({
          ...anomaly,
          dateAxis,
          dateSlots,
          output: {climatologyMean: anomaly.output.climatologyMean}
        })
    ).toThrow(/raster-climate-anomaly dateAxis requires output.anomaly/);
    expect(
      () =>
        new GPURasterStreamingAccumulator({
          ...streaming,
          dateAxis,
          dateSlots: {...dateSlots, boundaries: view('uint32x2', 1)}
        })
    ).toThrow(/raster-streaming-accumulator dateSlots.boundaries length/);
    expect(
      () =>
        new GPURasterStreamingAccumulator({
          ...streaming,
          dateAxis,
          dateSlots: {...dateSlots, slotIndices: view('uint32', 2)}
        })
    ).toThrow(
      /raster-streaming-accumulator dateSlots.slotIndices must hold exactly one entry per interval/
    );
    expect(
      () =>
        new GPURasterClimateAnomaly({
          ...anomaly,
          dateAxis,
          dateSlots: null as unknown as typeof dateSlots
        })
    ).toThrow(/raster-climate-anomaly dateSlots must be a map/);
  }));

it('snapshots date views and keeps packed lag lookup outside the cell correlation loop', () =>
  withViews(({graph, view, lag, dateAxis}) => {
    const lagTicks = view('uint32x2', 1);
    const acquisitionTimes = dateAxis.acquisitionTimes;
    const props = {...lag, dateAxis, lags: undefined, lagTicks};
    const contributor = new GPURasterLaggedCorrelation(props);
    props.lagTicks = view('uint32x2', 1);
    dateAxis.acquisitionTimes = view('uint32x2', 3);
    dateAxis.temporalContext.axis = {kind: 'regular', step: 1n};
    expect(contributor.props.lagTicks).toBe(lagTicks);
    expect(contributor.props.dateAxis?.acquisitionTimes).toBe(acquisitionTimes);
    expect(contributor.props.dateAxis?.temporalContext.axis.kind).toBe('irregular');
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    const kernels = getGPUCommandNodeKernelSources(nodes);
    expect(kernels[0].source).toContain('lagTicks[lagWord + 1u]');
    expect(kernels[0].source).toContain('var<storage, read_write> datePairs: array<i32>');
    expect(kernels[0].source).toContain('timeWordsCompare');
    expect(kernels[1].source).toContain('datePairs[datePairsOffset +');
    expect(kernels[1].source).not.toContain('acquisitionTimes');
  }));

it('packs EOF time weights with modes to keep all eight storage bindings available', () =>
  withViews(({graph, projection, dateAxis}) => {
    const contributor = new GPURasterEOFProjection({...projection, dateAxis});
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    const [prepare, project] = getGPUCommandNodeKernelSources(nodes);
    expect(prepare.source).toContain('squareRootWeight * temporalModes');
    expect(project.source.match(/var<storage,/g)).toHaveLength(8);
    expect(project.source).not.toContain('var<storage, read> temporalModes');
  }));

it('reports the full normalized time variance and preserves the default sample divisor', () => {
  const {gram} = referenceSnapshotField([0n, 2n, 8n], [[0, 8, 16]], [1]);
  const dated = getGPURasterSnapshotEOFDecomposition(gram, 3, 1, 'normalized-quadrature');
  const regular = getGPURasterSnapshotEOFDecomposition(gram, 3, 1);
  expect(dated.explainedVariance[0]).toBeCloseTo(28, 12);
  expect(regular.explainedVariance[0]).toBeCloseTo(14, 12);
  expect(dated.singularValues).toEqual(regular.singularValues);
  expect(dated.temporalModes).toEqual(regular.temporalModes);
});

it('exposes the exact rolling cancellation and bounds covariance float32 products', () => {
  const exact = referenceRollingMean([0n, 1n, 2n, 3n], [0, 2 ** 96, 1, -(2 ** 96)], 3n, 3);
  expect(exact).toEqual([NaN, NaN, NaN, 1 / 3]);
  expect(() =>
    getGPURasterSnapshotCovarianceParameterValues({maximumValueMagnitude: 2 ** 70}, 1)
  ).toThrow(
    /getGPURasterSnapshotCovarianceParameterValues maximumValueMagnitude must be a finite number in/
  );
  expect(
    getGPURasterSnapshotCovarianceParameterValues({maximumValueMagnitude: 2 ** 62}, 1)[1]
  ).toBe(2 ** 62);
});

it('allows shared handles between preparation and publication while still rejecting overlap', () =>
  withViews(
    ({graph, view, dateAxis, dateSlots, lag, streaming, anomaly, covariance, projection}) => {
      const shared = view('uint32', 84).buffer;
      const pooledAxis = {
        ...dateAxis,
        acquisitionTimes: graph.createDataView(shared, {format: 'uint32x2', length: 3})
      };
      const lagProps = {
        ...lag,
        dateAxis: pooledAxis,
        lags: undefined,
        lagTicks: view('uint32x2', 1)
      };
      const destination = graph.createDataView(shared, {
        format: 'float32',
        length: 3,
        byteOffset: 256
      });
      expect(
        () =>
          new GPURasterLaggedCorrelation({
            ...lagProps,
            output: {...lag.output, correlations: destination}
          })
      ).not.toThrow();
      expect(
        () =>
          new GPURasterLaggedCorrelation({
            ...lagProps,
            output: {
              ...lag.output,
              correlations: graph.createDataView(shared, {
                format: 'float32',
                length: 1,
                byteOffset: 8
              })
            }
          })
      ).toThrow(/logical byte ranges must not overlap/);
      expect(
        () =>
          new GPURasterStreamingAccumulator({
            ...streaming,
            dateAxis: pooledAxis,
            dateSlots,
            state: {
              ...streaming.state,
              counts: graph.createDataView(shared, {format: 'uint32', length: 2, byteOffset: 256})
            }
          })
      ).not.toThrow();
      expect(
        () =>
          new GPURasterClimateAnomaly({
            ...anomaly,
            dateAxis: pooledAxis,
            dateSlots,
            output: {...anomaly.output, anomaly: destination}
          })
      ).not.toThrow();
      expect(
        () =>
          new GPURasterSnapshotCovariance({
            ...covariance,
            dateAxis: pooledAxis,
            output: {
              ...covariance.output,
              covarianceWords: graph.createDataView(shared, {
                format: 'uint32',
                length: 18,
                byteOffset: 256
              })
            }
          })
      ).not.toThrow();
      expect(
        () =>
          new GPURasterEOFProjection({
            ...projection,
            dateAxis: pooledAxis,
            output: {...projection.output, eofs: destination}
          })
      ).not.toThrow();
    }
  ));
