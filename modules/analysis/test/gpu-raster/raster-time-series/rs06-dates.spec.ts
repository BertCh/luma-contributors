// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {Buffer, Device} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {getInt64TimeWords} from '../../../src/dataframe-analysis/time-window-filter/time-words';
import {GPURasterClimateAnomaly} from '../../../src/raster-analysis/raster-time-series/gpu-raster-climate-anomaly';
import {GPURasterEOFProjection} from '../../../src/raster-analysis/raster-time-series/gpu-raster-eof-projection';
import {
  GPURasterLaggedCorrelation,
  getGPURasterLaggedCorrelationDateLagValues,
  getGPURasterLaggedCorrelationParameterValues
} from '../../../src/raster-analysis/raster-time-series/gpu-raster-lagged-correlation';
import {
  GPURasterRollingMean,
  getGPURasterRollingMeanDateParameterValues
} from '../../../src/raster-analysis/raster-time-series/gpu-raster-rolling-mean';
import {
  GPURasterSnapshotCovariance,
  getGPURasterSnapshotCovarianceParameterValues
} from '../../../src/raster-analysis/raster-time-series/gpu-raster-snapshot-covariance';
import {
  GPURasterStreamingAccumulator,
  getGPURasterStreamingAccumulatorParameterValues
} from '../../../src/raster-analysis/raster-time-series/gpu-raster-streaming-accumulator';
import type {GPURasterIrregularDateAxis} from '../../../src/raster-analysis/raster-time-series/raster-irregular-date-axis';
import {
  getGPURasterSnapshotCovarianceMatrix,
  getGPURasterSnapshotEOFDecomposition
} from '../../../src/raster-analysis/raster-time-series/raster-snapshot-eof-decomposition';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  createOutputBuffer,
  createVectorView,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {createRasterTimeSeriesHarness} from './raster-time-series-test-utils';
import {
  referenceClimatology,
  referenceDateSlots,
  referenceLaggedCorrelation,
  referenceRollingMean,
  referenceSnapshotField
} from './rs06-date-reference';

const MINIMUM_TICK = -(1n << 63n);
const MAXIMUM_TICK = (1n << 63n) - 1n;
const EPOCH_OFFSET = 1n << 61n;
type Harness = ReturnType<typeof createRasterTimeSeriesHarness>;
const TEMPORAL_CONTEXT: GPURasterIrregularDateAxis['temporalContext'] = {
  encoding: 'int64-words',
  axis: {kind: 'irregular'},
  unit: 'nanosecond',
  epoch: 'unix'
};

async function getDevice() {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  return device;
}

/** One prefix row makes all the date readers use a nonzero aligned-binding offset. */
function offsetWords(harness: Harness, dates: readonly bigint[]) {
  const view = harness.words(BigInt64Array.from([99n, ...dates]));
  return harness.graph.createDataView(view.buffer, {
    format: 'uint32x2',
    length: dates.length,
    byteOffset: 8
  });
}

function makeAxis(harness: Harness, dates: readonly bigint[]): GPURasterIrregularDateAxis {
  return {
    acquisitionTimes: offsetWords(harness, dates),
    temporalContext: TEMPORAL_CONTEXT
  };
}

function createReplayGraph(device: Device) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  let compiled: ReturnType<typeof graph.compile> | undefined;
  return {
    graph,
    resource<Format extends 'uint32' | 'uint32x2' | 'float32'>(format: Format, length: number) {
      const buffer = createOutputBuffer(device, length * (format === 'uint32x2' ? 2 : 1));
      buffers.push(buffer);
      return {
        buffer,
        view: importGraphBuffer(graph, `replay-${buffers.length}`, buffer, format, length)
      };
    },
    submit() {
      compiled ??= graph.compile();
      submitGraph(device, compiled, undefined);
    },
    destroy() {
      try {
        compiled?.destroy();
      } finally {
        for (const buffer of buffers) buffer.destroy();
      }
    }
  };
}

async function withReplayGraph(
  run: (replay: ReturnType<typeof createReplayGraph>) => Promise<void>
) {
  const replay = createReplayGraph(await getDevice());
  try {
    await run(replay);
  } finally {
    replay.destroy();
  }
}

/** Match missingness exactly. Fail any unexpected nonfinite result before applying a tolerance. */
function expectValues(actual: ArrayLike<number>, expected: ArrayLike<number>, tolerance = 1e-5) {
  expect(actual.length).toBe(expected.length);
  for (let index = 0; index < expected.length; index++) {
    if (Number.isNaN(expected[index])) {
      expect(actual[index]).toBeNaN();
    } else {
      expect(Number.isFinite(actual[index])).toBe(true);
      expect(Math.abs(actual[index] - expected[index])).toBeLessThanOrEqual(tolerance);
    }
  }
}

it('replays one rolling graph with new dates, samples and durations, then resets history', () =>
  withReplayGraph(async ({graph, resource, submit}) => {
    const dates = resource('uint32x2', 3);
    const values = resource('float32', 3);
    const parameters = resource('uint32', 4);
    const output = resource('float32', 3);
    const seen = resource('uint32', 1);
    graph.add(
      new GPURasterRollingMean({
        cellCount: 1,
        chunkSliceCount: 3,
        windowLength: 3,
        dateAxis: {acquisitionTimes: dates.view, temporalContext: TEMPORAL_CONTEXT},
        values: values.view,
        parameters: parameters.view,
        timeRing: resource('uint32', 6).view,
        ring: resource('float32', 3).view,
        seenCount: seen.view,
        output: output.view
      })
    );
    const firstDates = [0n, 2n, 5n].map(date => EPOCH_OFFSET + date);
    const continuationDates = [7n, 8n, 9n].map(date => EPOCH_OFFSET + date);
    const firstValues = [1, 3, 5];
    const continuationValues = [7, 8, 9];
    const frame = (
      frameDates: bigint[],
      frameValues: number[],
      windowDuration: bigint,
      reset: boolean,
      activeSliceCount: number
    ) => {
      dates.buffer.write(getInt64TimeWords(BigInt64Array.from(frameDates)));
      values.buffer.write(Float32Array.from(frameValues));
      parameters.buffer.write(
        getGPURasterRollingMeanDateParameterValues(
          {
            reset,
            windowDuration,
            activeSliceCount
          },
          3
        )
      );
      submit();
    };

    frame(firstDates, firstValues, 5n, true, 3);
    expectValues(
      await readFloat32(output.buffer),
      referenceRollingMean(firstDates, firstValues, 5n, 3)
    );
    expect(await readUint32(seen.buffer)).toEqual([3]);

    frame(continuationDates, continuationValues, 6n, false, 3);
    const history = [...firstDates, ...continuationDates];
    const samples = [...firstValues, ...continuationValues];
    const expected = referenceRollingMean(history, samples, 6n, 3).slice(3);
    expect(expected[0]).toBe(5);
    expect(referenceRollingMean(history, samples, 5n, 3)[3]).toBe(6);
    expectValues(await readFloat32(output.buffer), expected);
    expect(await readUint32(seen.buffer)).toEqual([6]);

    frame([1n, 2n, 3n], [8, 999, 999], 6n, true, 1);
    expectValues(await readFloat32(output.buffer), [NaN, NaN, NaN]);
    expect(await readUint32(seen.buffer)).toEqual([1]);
  }));

it('refuses rolling cancellation outside the supported exponent span and retains it inside', async () => {
  const harness = createRasterTimeSeriesHarness(await getDevice());
  const dates = [0n, 1n, 2n, 3n];
  const values = [
    [0, 2 ** 96, 1, -(2 ** 96)],
    [0, 2 ** 63, 1, -(2 ** 63)],
    [0, Math.fround(3e38), Math.fround(3e38), Math.fround(3e38)],
    [0, 2, 4, 6]
  ];
  expect(referenceRollingMean(dates, values[0], 3n, 3)[3]).toBe(1 / 3);
  const result = await harness.run(
    new GPURasterRollingMean({
      cellCount: 4,
      chunkSliceCount: 4,
      windowLength: 3,
      dateAxis: makeAxis(harness, dates),
      values: harness.floats(values.flat()),
      mask: harness.integers([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1]),
      parameters: harness.integers(
        getGPURasterRollingMeanDateParameterValues({reset: true, windowDuration: 3n}, 4)
      ),
      timeRing: harness.output('timeRing', 'uint32', 24),
      ring: harness.output('ring', 'float32', 12),
      seenCount: harness.output('seen', 'uint32', 4),
      output: harness.output('means', 'float32', 16)
    })
  );
  expectValues(result['means'].slice(0, 11), [
    NaN,
    NaN,
    NaN,
    NaN,
    NaN,
    NaN,
    NaN,
    1 / 3,
    NaN,
    NaN,
    NaN
  ]);
  expect(result['means'][11] / values[2][3]).toBeCloseTo(1, 6);
  expectValues(result['means'].slice(12), [NaN, NaN, NaN, NaN]);
});

it('keeps the timestamp ring cell-aligned in vector chunks with one shared date axis', async () => {
  const harness = createRasterTimeSeriesHarness(await getDevice());
  const dates = [0n, 4n, 11n];
  const series = [
    [1, 5, 9],
    [2, 6, 12]
  ];
  const cells = [0, 1];
  const parameters = getGPURasterRollingMeanDateParameterValues(
    {
      reset: true,
      windowDuration: 5n
    },
    dates.length
  );
  const result = await harness.run(
    new GPURasterRollingMean({
      cellCount: cells.length,
      chunkSliceCount: dates.length,
      windowLength: 2,
      dateAxis: makeAxis(harness, dates),
      parameters: harness.integers(parameters),
      values: createVectorView(
        'values',
        'float32',
        series.map(values => harness.floats(values))
      ),
      ring: createVectorView(
        'ring',
        'float32',
        cells.map(cell => harness.output(`ring-${cell}`, 'float32', 2))
      ),
      timeRing: createVectorView(
        'dates',
        'uint32',
        cells.map(cell => harness.output(`dates-${cell}`, 'uint32', 4))
      ),
      seenCount: createVectorView(
        'seen',
        'uint32',
        cells.map(cell => harness.output(`seen-${cell}`, 'uint32', 1))
      ),
      output: createVectorView(
        'means',
        'float32',
        cells.map(cell => harness.output(`means-${cell}`, 'float32', 3))
      )
    })
  );
  for (const cell of cells) {
    expectValues(result[`means-${cell}`], referenceRollingMean(dates, series[cell], 5n, 2));
    expect(result[`seen-${cell}`]).toEqual([3]);
    expect(result[`dates-${cell}`]).toEqual([11, 0, 4, 0]);
  }
});

it('pairs exact signed ticks at Int64 endpoints and replays updated lags on the same graph', () =>
  withReplayGraph(async ({graph, resource, submit}) => {
    const dates = [
      MINIMUM_TICK,
      MINIMUM_TICK + 1n,
      -2n,
      0n,
      2n,
      5n,
      7n,
      MAXIMUM_TICK - 1n,
      MAXIMUM_TICK
    ];
    const reference = [7, 4, 5, 1, 3, 2, 6, 8, 9];
    const observations = [11, 13, 10, 6, 4, 1, 8, 99, 21];
    const mask = [1, 1, 1, 1, 1, 1, 1, 0, 1];
    const minimumPairCount = 2;
    const masked = observations.map((value, slice) => (mask[slice] ? value : NaN));
    // The acquisition and correlation views use one imported handle in different dispatches.
    const shared = resource('uint32', 69);
    const acquisition = graph.createDataView(shared.view.buffer, {
      format: 'uint32x2',
      length: dates.length,
      byteOffset: 8
    });
    const correlations = graph.createDataView(shared.view.buffer, {
      format: 'float32',
      length: 5,
      byteOffset: 256
    });
    const lagTicks = resource('uint32x2', 5);
    const referenceIndex = resource('float32', dates.length);
    const values = resource('float32', dates.length);
    const validity = resource('uint32', dates.length);
    const parameters = resource('float32', 1);
    const status = resource('uint32', 5);
    const pairCount = resource('uint32', 5);
    shared.buffer.write(getInt64TimeWords(BigInt64Array.from(dates)), 8);
    referenceIndex.buffer.write(Float32Array.from(reference));
    values.buffer.write(Float32Array.from(observations));
    validity.buffer.write(Uint32Array.from(mask));
    parameters.buffer.write(getGPURasterLaggedCorrelationParameterValues({minimumPairCount}));
    graph.add(
      new GPURasterLaggedCorrelation({
        cellCount: 1,
        sliceCount: dates.length,
        dateAxis: {acquisitionTimes: acquisition, temporalContext: TEMPORAL_CONTEXT},
        lagTicks: lagTicks.view,
        values: values.view,
        mask: validity.view,
        referenceIndex: referenceIndex.view,
        parameters: parameters.view,
        output: {correlations, status: status.view, pairCount: pairCount.view}
      })
    );
    const checkLags = async (firstLag: bigint, firstPairCount: number) => {
      const lags = [firstLag, -2n, 1n, 0n, MINIMUM_TICK];
      lagTicks.buffer.write(getGPURasterLaggedCorrelationDateLagValues(lags));
      submit();
      const expected = lags.map(lag =>
        referenceLaggedCorrelation(dates, reference, masked, lag, minimumPairCount)
      );
      expect(expected[0].pairCount).toBe(firstPairCount);
      expect(await readUint32(pairCount.buffer)).toEqual(expected.map(entry => entry.pairCount));
      expect(await readUint32(status.buffer)).toEqual(expected.map(entry => entry.status));
      expectValues(
        (await readFloat32(shared.buffer)).slice(64),
        expected.map(entry => entry.correlation)
      );
    };
    await checkLags(2n, 3);
    await checkLags(3n, 1);
  }));

it('shares half-open calendar slot semantics across streamed climatology and dated anomalies', async () => {
  const harness = createRasterTimeSeriesHarness(await getDevice());
  const slotCount = 3;
  const chunkSliceCount = 4;
  const boundaries = [0n, 2n, 8n, 12n, 15n].map(date => EPOCH_OFFSET + date);
  const intervalSlots = [0, 9, 0, 1];
  const dates = [-1n, 0n, 2n, 7n, 8n, 11n, 12n, 15n].map(date => EPOCH_OFFSET + date);
  const raw = [99, 2, 5, 13, 6, 10, 31, 99];
  const mask = [1, 1, 1, 1, 1, 0, 1, 1];
  const expected = referenceClimatology(
    referenceDateSlots(dates, boundaries, intervalSlots, slotCount),
    raw.map((value, index) => (mask[index] ? value : NaN)),
    slotCount
  );
  const dateSlots = {
    boundaries: offsetWords(harness, boundaries),
    slotIndices: harness.integers(intervalSlots)
  };
  const state = {
    counts: harness.output('counts', 'uint32', slotCount),
    sums: harness.output('sums', 'uint32', 3 * slotCount),
    moments: harness.output('moments', 'uint32', 3 * slotCount),
    extrema: harness.output('extrema', 'float32', 2 * slotCount),
    status: harness.output('stateStatus', 'uint32', slotCount)
  };
  const settings = {maximumValueMagnitude: 1000, maximumStreamSliceCount: 8};
  const parameters = [true, false].map(reset =>
    harness.floats(
      getGPURasterStreamingAccumulatorParameterValues({...settings, reset}, chunkSliceCount)
    )
  );
  const accumulators = [0, 1].map(frame => {
    const start = frame * chunkSliceCount;
    const end = start + chunkSliceCount;
    return new GPURasterStreamingAccumulator({
      id: `calendar-${frame}`,
      cellCount: 1,
      chunkSliceCount,
      slotCount,
      values: harness.floats(raw.slice(start, end)),
      mask: harness.integers(mask.slice(start, end)),
      dateAxis: makeAxis(harness, dates.slice(start, end)),
      dateSlots,
      parameters: parameters[frame],
      state
    });
  });
  const queryDates = [-1n, 0n, 2n, 8n, 12n, 15n].map(date => EPOCH_OFFSET + date);
  const queryValues = [99, 20, 10, 22, 99, 99];
  const querySlots = referenceDateSlots(queryDates, boundaries, intervalSlots, slotCount);
  const result = await harness.run([
    ...accumulators,
    new GPURasterClimateAnomaly({
      cellCount: 1,
      chunkSliceCount: queryDates.length,
      slotCount,
      state,
      accumulatorParameters: parameters[1],
      values: harness.floats(queryValues),
      dateAxis: makeAxis(harness, queryDates),
      dateSlots,
      output: {
        climatologyMean: harness.output('climatologyMean', 'float32', slotCount),
        standardDeviation: harness.output('standardDeviation', 'float32', slotCount),
        anomaly: harness.output('anomaly', 'float32', queryDates.length)
      }
    })
  ]);
  expect(result['counts']).toEqual(expected.counts);
  expect(result['stateStatus']).toEqual([0, 0, 0]);
  expectValues(result['climatologyMean'], expected.means);
  expectValues(result['standardDeviation'], expected.deviations);
  expectValues(
    result['anomaly'],
    querySlots.map((slot, item) => (slot < 0 ? NaN : queryValues[item] - expected.means[slot]))
  );
});

it('publishes dated count saturation, carries the overflow status, and clears it on reset', () =>
  withReplayGraph(async ({graph, resource, submit}) => {
    const dates = resource('uint32x2', 2);
    const boundaries = resource('uint32x2', 2);
    const intervalSlots = resource('uint32', 1);
    const counts = resource('uint32', 1);
    const status = resource('uint32', 1);
    const parameters = resource('float32', 5);
    const values = resource('float32', 2);
    const sums = resource('uint32', 3);
    dates.buffer.write(getInt64TimeWords(BigInt64Array.of(1n, 2n)));
    boundaries.buffer.write(getInt64TimeWords(BigInt64Array.of(0n, 3n)));
    intervalSlots.buffer.write(Uint32Array.of(0));
    counts.buffer.write(Uint32Array.of(0xfffffffe));
    values.buffer.write(Float32Array.of(2, 3));
    graph.add(
      new GPURasterStreamingAccumulator({
        cellCount: 1,
        chunkSliceCount: 2,
        dateAxis: {acquisitionTimes: dates.view, temporalContext: TEMPORAL_CONTEXT},
        dateSlots: {boundaries: boundaries.view, slotIndices: intervalSlots.view},
        parameters: parameters.view,
        values: values.view,
        state: {counts: counts.view, status: status.view, sums: sums.view}
      })
    );
    const frame = async (
      reset: boolean,
      activeSliceCount: number,
      expectedCount: number,
      expectedStatus: number
    ) => {
      parameters.buffer.write(
        getGPURasterStreamingAccumulatorParameterValues(
          {
            reset,
            activeSliceCount,
            maximumValueMagnitude: 4,
            maximumStreamSliceCount: 0xffffffff
          },
          2
        )
      );
      submit();
      expect(await readUint32(counts.buffer)).toEqual([expectedCount]);
      expect(await readUint32(status.buffer)).toEqual([expectedStatus]);
    };
    await frame(false, 2, 0xffffffff, 1);
    await frame(false, 0, 0xffffffff, 1);
    await frame(true, 1, 1, 0);
  }));

it.each([
  false,
  true
])('excludes cells for overflowing uploaded covariance bounds (dateAxis %s)', async hasDates => {
  const harness = createRasterTimeSeriesHarness(await getDevice());
  const result = await harness.run(
    new GPURasterSnapshotCovariance({
      cellCount: 1,
      sliceCount: 2,
      dateAxis: hasDates ? makeAxis(harness, [0n, 1n]) : undefined,
      values: harness.floats([2 ** 70, -(2 ** 70)]),
      parameters: harness.floats([0, 2 ** 70]),
      output: {
        covarianceWords: harness.output('words', 'uint32', 9),
        keptCellCount: harness.output('kept', 'uint32', 1)
      }
    })
  );
  expect(result['kept']).toEqual([0]);
  expect(result['words']).toEqual(Array(9).fill(0));
});

it('uses trapezoidal time weights in the Gram matrix and preserves both EOF normalization spaces', async () => {
  const device = await getDevice();
  const covarianceHarness = createRasterTimeSeriesHarness(device);
  const dates = [0n, 1n, 4n, 10n].map(offset => MAXIMUM_TICK - 10n + offset);
  const values = [
    [6, 11, 10, 10],
    [-5, -5, -3, -8],
    [64, 64, 64, 64]
  ];
  const areaWeights = [1, 0.25, 1];
  const mask = [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1];
  const expected = referenceSnapshotField(
    dates,
    [values[0], values[1], [64, NaN, 64, 64]],
    areaWeights
  );
  const cellCount = values.length;
  const sliceCount = dates.length;
  const parameters = getGPURasterSnapshotCovarianceParameterValues(
    {maximumValueMagnitude: 100},
    cellCount
  );
  const output = await covarianceHarness.run(
    new GPURasterSnapshotCovariance({
      cellCount,
      sliceCount,
      dateAxis: makeAxis(covarianceHarness, dates),
      values: covarianceHarness.floats(values.flat()),
      mask: covarianceHarness.integers(mask),
      weights: covarianceHarness.floats(areaWeights),
      parameters: covarianceHarness.floats(parameters),
      output: {
        covarianceWords: covarianceHarness.output('words', 'uint32', 30),
        keptCellCount: covarianceHarness.output('kept', 'uint32', 1)
      }
    })
  );
  expect(output['kept']).toEqual([2]);
  const gram = getGPURasterSnapshotCovarianceMatrix(output['words'], sliceCount, parameters[0]);
  expectValues(gram, expected.gram);
  const decomposition = getGPURasterSnapshotEOFDecomposition(
    gram,
    sliceCount,
    2,
    'normalized-quadrature'
  );
  // The weighted rows are orthogonal and their squared norms are 1 and 9/8.
  expectValues(decomposition.explainedVariance, [9 / 8, 1]);
  expectValues(decomposition.singularValues, [Math.sqrt(9 / 8), 1]);

  const harness = createRasterTimeSeriesHarness(device);
  const inputs = {
    cellCount,
    sliceCount,
    modeCount: 2,
    dateAxis: makeAxis(harness, dates),
    values: harness.floats(values.flat()),
    mask: harness.integers(mask),
    weights: harness.floats(areaWeights),
    parameters: harness.floats(parameters),
    temporalModes: harness.floats(decomposition.temporalModes),
    singularValues: harness.floats(decomposition.singularValues)
  };
  const result = await harness.run(
    (['weighted', 'value'] as const).map(
      componentSpace =>
        new GPURasterEOFProjection({
          id: `dates-eof-${componentSpace}`,
          ...inputs,
          componentSpace,
          output: {
            eofs: harness.output(componentSpace, 'float32', 6),
            status: harness.output(`${componentSpace}-status`, 'uint32', 3)
          }
        })
    )
  );
  // The larger mode is supported on the second cell. Both largest temporal loadings flip sign.
  expectValues(result['weighted'], [0, -1, -1, 0, NaN, NaN]);
  expectValues(result['value'], [0, -1, -2, 0, NaN, NaN]);
  expect(result['weighted-status']).toEqual([0, 0, 1]);
  expect(result['value-status']).toEqual([0, 0, 1]);
});
