// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  GPUCommandGraph,
  type CompiledGPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUStationStackLagParameterValues,
  GPUStationStackLagDifference,
  GPUStationStackToRows
} from '../../../src/dataframe-analysis/station-stack/index';
import {addStationStackRecipe} from '../../../src/raster-analysis/station-stack/index';
import {
  getGPURasterStreamingAccumulatorParameterValues,
  GPURasterRollingMean
} from '../../../src/raster-analysis/raster-time-series/index';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  OBSERVATIONS,
  PERIOD_COUNT,
  PERIOD_ORIGIN,
  PERIOD_WIDTH,
  STATION_COUNT,
  packObservationTimestamps,
  pivotAndMeltStations
} from './station-stack-oracle';

function expectValues(actual: ArrayLike<number>, expected: readonly number[]): void {
  expect(actual.length).toBe(expected.length);
  for (let index = 0; index < expected.length; index++) {
    if (Number.isNaN(expected[index])) {
      expect(actual[index], `row ${index}`).toBeNaN();
    } else {
      expect(Number.isFinite(actual[index]), `row ${index}`).toBe(true);
      expect(Math.abs(actual[index] - expected[index]), `row ${index}`).toBeLessThanOrEqual(1e-6);
    }
  }
}

function createStationTestGraph(device: Device) {
  const graph = new GPUCommandGraph(device);
  const ownedBuffers = new Map<GraphDataView, Buffer>();
  let compiled: CompiledGPUCommandGraph | undefined;

  function input<Format extends 'float32' | 'uint32' | 'uint32x2'>(
    name: string,
    format: Format,
    data: Float32Array | Uint32Array
  ): GraphDataView<Format> {
    const buffer = device.createBuffer({data, usage: Buffer.STORAGE | Buffer.COPY_DST});
    const rowCount = data.length / (format === 'uint32x2' ? 2 : 1);
    const view = importGraphBuffer(graph, name, buffer, format, rowCount);
    ownedBuffers.set(view, buffer);
    return view;
  }

  function output<Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ): GraphDataView<Format> {
    const buffer = createOutputBuffer(device, length);
    buffer.write(new Uint32Array(length).fill(0x7f7f7f7f));
    const view = importGraphBuffer(graph, name, buffer, format, length);
    ownedBuffers.set(view, buffer);
    return view;
  }

  async function checkFloat(view: GraphDataView<'float32'>, expected: readonly number[]) {
    expectValues(await readFloat32(ownedBuffers.get(view)!, view.length), expected);
  }

  function readWords(view: GraphDataView<'uint32' | 'float32'>) {
    return readUint32(ownedBuffers.get(view)!, view.length);
  }

  async function checkUint(view: GraphDataView<'uint32'>, expected: readonly number[]) {
    expect(await readWords(view)).toEqual(expected);
  }

  return {
    graph,
    input,
    output,
    checkFloat,
    checkUint,
    readWords,
    write(view: GraphDataView<'uint32'>, data: Uint32Array) {
      ownedBuffers.get(view)!.write(data);
    },
    submit() {
      compiled ??= graph.compile();
      submitGraph(device, compiled);
    },
    destroy() {
      compiled?.destroy();
      for (const buffer of ownedBuffers.values()) buffer.destroy();
    }
  };
}

it.each([
  'mean',
  'first',
  'last'
] as const)('pivots, rolls, lags and melts the %s stack and refreshes it on replay', async duplicateObservations => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createStationTestGraph(device);
  const {graph, input, output, checkFloat, checkUint} = fixture;
  const rowCount = OBSERVATIONS.length;
  const slotCount = STATION_COUNT * PERIOD_COUNT;

  try {
    const mask = input(
      'mask',
      'uint32',
      Uint32Array.from(OBSERVATIONS, row => row.mask)
    );
    const stack = {
      values: output('stack-values', 'float32', slotCount),
      validity: output('stack-validity', 'uint32', slotCount),
      validCount: output('stack-count', 'uint32', slotCount),
      rowSlots: output('row-slots', 'uint32', rowCount),
      status: {invalidCount: output('invalid-count', 'uint32', 1)}
    };
    const rolling = {
      windowLength: 2,
      values: output('rolling-values', 'float32', slotCount),
      rows: {
        values: output('row-rolling-values', 'float32', rowCount),
        validity: output('row-rolling-validity', 'uint32', rowCount)
      }
    };
    const result = addStationStackRecipe(graph, {
      stationCount: STATION_COUNT,
      stationIds: input(
        'stations',
        'uint32',
        Uint32Array.from(OBSERVATIONS, row => row.station)
      ),
      values: input(
        'values',
        'float32',
        Float32Array.from(OBSERVATIONS, row => row.value)
      ),
      timestamps: input('timestamps', 'uint32x2', packObservationTimestamps(OBSERVATIONS)),
      temporalContext: {
        encoding: 'int64-words',
        unit: 'nanosecond',
        epoch: 'unix',
        axis: {kind: 'irregular'}
      },
      periodAxis: {kind: 'fixed', origin: PERIOD_ORIGIN, width: PERIOD_WIDTH, count: PERIOD_COUNT},
      duplicateObservations,
      mask,
      output: stack,
      rollingMean: rolling
    });
    expect(result.outputs.rowSlots).toBe(stack.rowSlots);
    expect(result.status.stages[0].status.invalidCount).toBe(stack.status.invalidCount);
    const lagged = {
      lag: output('lag', 'float32', slotCount),
      difference: output('difference', 'float32', slotCount),
      validity: output('difference-validity', 'uint32', slotCount)
    };
    const lagParameters = input(
      'lag-parameters',
      'uint32',
      getGPUStationStackLagParameterValues(1, PERIOD_COUNT)
    );
    graph.add(
      new GPUStationStackLagDifference({
        stationCount: STATION_COUNT,
        periodCount: PERIOD_COUNT,
        parameters: lagParameters,
        values: stack.values,
        mask: stack.validity,
        output: lagged
      })
    );
    const meltedStack = {
      values: output('melted-values', 'float32', rowCount),
      validity: output('melted-validity', 'uint32', rowCount)
    };
    const meltMask = input(
      'melt-mask',
      'uint32',
      Uint32Array.from({length: slotCount}, (_, slot) => (slot === 1 ? 0 : 2))
    );
    graph.add(
      new GPUStationStackToRows({
        values: stack.values,
        mask: meltMask,
        rowSlots: stack.rowSlots,
        output: meltedStack
      })
    );
    const frames = [
      {observations: OBSERVATIONS, lag: 1},
      {observations: OBSERVATIONS, lag: 2},
      {observations: OBSERVATIONS.map(row => ({...row, mask: 0})), lag: 2}
    ];
    for (const {observations, lag} of frames) {
      fixture.write(
        mask,
        Uint32Array.from(observations, row => row.mask)
      );
      fixture.write(lagParameters, getGPUStationStackLagParameterValues(lag, PERIOD_COUNT));
      fixture.submit();
      const expected = pivotAndMeltStations(observations, duplicateObservations, 2, lag);
      const meltedValues = expected.rowSlots.map(slot =>
        slot === 1 ? NaN : (expected.values[slot] ?? NaN)
      );
      await checkFloat(stack.values, expected.values);
      await checkUint(stack.validity, expected.validity);
      await checkUint(stack.validCount, expected.validCount);
      await checkUint(stack.rowSlots, expected.rowSlots);
      await checkUint(stack.status.invalidCount, [expected.invalidCount]);
      await checkFloat(rolling.values, expected.rolling);
      await checkFloat(rolling.rows.values, expected.rowRolling);
      await checkUint(
        rolling.rows.validity,
        expected.rowRolling.map(value => Number(Number.isFinite(value)))
      );
      await checkFloat(lagged.lag, expected.lagValues);
      await checkFloat(lagged.difference, expected.differences);
      await checkUint(
        lagged.validity,
        expected.differences.map(value => Number(Number.isFinite(value)))
      );
      await checkFloat(meltedStack.values, meltedValues);
      await checkUint(
        meltedStack.validity,
        meltedValues.map(value => Number(Number.isFinite(value)))
      );
    }
  } finally {
    fixture.destroy();
  }
});

it('keeps raster rolling rounding by default and retains station rolling residuals', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createStationTestGraph(device);
  const {graph, input, output, checkFloat, checkUint, readWords} = fixture;
  const nearOne = 1 + 2 ** -23;
  const readings = [128, 2 ** -17, -128, 1, nearOne, nearOne];
  const observations = readings.map((value, index) => ({
    station: Math.floor(index / 3),
    timestamp: PERIOD_ORIGIN + BigInt(index % 3) * PERIOD_WIDTH,
    value,
    mask: 1
  }));
  try {
    const values = input('readings', 'float32', new Float32Array(readings));
    const defaultRolling = output('default-rolling', 'float32', 6);
    graph.add(
      new GPURasterRollingMean({
        cellCount: 2,
        chunkSliceCount: 3,
        windowLength: 3,
        values,
        parameters: input(
          'default-parameters',
          'float32',
          getGPURasterStreamingAccumulatorParameterValues(
            {reset: true, maximumValueMagnitude: 128},
            3
          )
        ),
        ring: output('default-ring', 'float32', 6),
        seenCount: output('default-seen-count', 'uint32', 2),
        output: defaultRolling
      })
    );
    const rolling = {
      windowLength: 3,
      values: output('rolling-values', 'float32', 6),
      rows: {
        values: output('rolling-rows', 'float32', 6),
        validity: output('rolling-row-validity', 'uint32', 6)
      }
    };
    addStationStackRecipe(graph, {
      stationCount: 2,
      stationIds: input(
        'stations',
        'uint32',
        Uint32Array.from(observations, row => row.station)
      ),
      timestamps: input('timestamps', 'uint32x2', packObservationTimestamps(observations)),
      values,
      temporalContext: {
        encoding: 'int64-words',
        unit: 'nanosecond',
        epoch: 'unix',
        axis: {kind: 'irregular'}
      },
      periodAxis: {kind: 'fixed', origin: PERIOD_ORIGIN, width: PERIOD_WIDTH, count: 3},
      output: {
        values: output('stack-values', 'float32', 6),
        validity: output('stack-validity', 'uint32', 6),
        validCount: output('stack-count', 'uint32', 6),
        rowSlots: output('row-slots', 'uint32', 6),
        status: {invalidCount: output('invalid-count', 'uint32', 1)}
      },
      rollingMean: rolling
    });
    fixture.submit();
    const expected = [NaN, NaN, Math.fround(2 ** -17 / 3), NaN, NaN, nearOne];
    await checkFloat(rolling.values, expected);
    await checkFloat(rolling.rows.values, expected);
    await checkUint(rolling.rows.validity, [0, 0, 1, 0, 0, 1]);
    // Each float32 addition rounds away a half ULP near 2 and 3. With one final
    // rounding the exact mean is 1 + (2 / 3) * 2^-23, which rounds up by one ULP.
    expect((await readWords(defaultRolling))[5]).toBe(0x3f800000);
    expect((await readWords(rolling.values))[5]).toBe(0x3f800001);
    expect((await readWords(rolling.rows.values))[5]).toBe(0x3f800001);
  } finally {
    fixture.destroy();
  }
});

it('honors the lag mask for finite values and flags float32 difference overflow', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createStationTestGraph(device);
  const {graph, input, output, checkFloat, checkUint} = fixture;
  const magnitude = 2 ** 127;
  const finiteBoundary = 2 ** 128 - 2 ** 104;
  try {
    const lagged = {
      lag: output('lag', 'float32', 6),
      difference: output('difference', 'float32', 6),
      validity: output('validity', 'uint32', 6)
    };
    graph.add(
      new GPUStationStackLagDifference({
        stationCount: 2,
        periodCount: 3,
        parameters: input('parameters', 'uint32', getGPUStationStackLagParameterValues(1, 3)),
        values: input(
          'values',
          'float32',
          new Float32Array([10, 20, 30, -magnitude, magnitude, -(magnitude - 2 ** 104)])
        ),
        mask: input('mask', 'uint32', new Uint32Array([1, 0, 1, 1, 1, 1])),
        output: lagged
      })
    );
    fixture.submit();
    await checkFloat(lagged.lag, [NaN, 10, NaN, NaN, -magnitude, magnitude]);
    await checkFloat(lagged.difference, [NaN, NaN, NaN, NaN, NaN, -finiteBoundary]);
    await checkUint(lagged.validity, [0, 0, 0, 0, 0, 1]);
  } finally {
    fixture.destroy();
  }
});
