// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {captureGraphCommandNodes} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUStationStackLagParameterValues,
  GPUStationStackLagDifference,
  GPUStationStackToRows,
  type GPUStationStackLagDifferenceProps,
  type GPUStationStackToRowsProps
} from '../../../src/dataframe-analysis/station-stack/index';
import {
  addStationStackRecipe,
  type GPUStationStackProps
} from '../../../src/raster-analysis/station-stack/index';
import {
  GPURasterRollingMean,
  GPU_RASTER_STREAMING_ACCUMULATOR_PARAMETER_LENGTH,
  type GPURasterRollingMeanProps
} from '../../../src/raster-analysis/raster-time-series/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  MISSING_SLOT,
  OBSERVATIONS,
  PERIOD_ORIGIN,
  PERIOD_WIDTH,
  pivotAndMeltStations
} from './station-stack-oracle';

const ROW_COUNT = 4;
const SLOT_COUNT = 6;

function createFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'float32' | 'uint32' | 'uint32x2'>(format: Format, length: number) =>
    createTransientView(graph, `fixture-${serial++}`, format, length);
  const rollingMean = {
    windowLength: 2,
    values: view('float32', SLOT_COUNT),
    rows: {values: view('float32', ROW_COUNT), validity: view('uint32', ROW_COUNT)}
  };
  const props: GPUStationStackProps = {
    id: 'fixture-stack',
    stationCount: 2,
    stationIds: view('uint32', ROW_COUNT),
    timestamps: view('uint32x2', ROW_COUNT),
    values: view('float32', ROW_COUNT),
    mask: view('uint32', ROW_COUNT),
    temporalContext: {
      encoding: 'int64-words',
      unit: 'millisecond',
      epoch: 'unix',
      axis: {kind: 'irregular'}
    },
    periodAxis: {kind: 'fixed', count: 3, origin: -8n, width: 8n},
    output: {
      values: view('float32', SLOT_COUNT),
      validity: view('uint32', SLOT_COUNT),
      validCount: view('uint32', SLOT_COUNT),
      rowSlots: view('uint32', ROW_COUNT),
      status: {invalidCount: view('uint32', 1)}
    },
    rollingMean
  };
  return {device, graph, view, props, rollingMean};
}

it('uses exact time and arrival order for duplicate ties and melts to arrival order', () => {
  expect(OBSERVATIONS[4].timestamp < OBSERVATIONS[1].timestamp).toBe(true);
  expect(OBSERVATIONS[1].timestamp < OBSERVATIONS[5].timestamp).toBe(true);
  expect(Number(OBSERVATIONS[4].timestamp)).toBe(Number(OBSERVATIONS[5].timestamp));
  expect(OBSERVATIONS[5].timestamp).toBe(OBSERVATIONS[15].timestamp);
  const mean = pivotAndMeltStations(OBSERVATIONS, 'mean', 2, 1);
  const first = pivotAndMeltStations(OBSERVATIONS, 'first', 2, 1);
  const last = pivotAndMeltStations(OBSERVATIONS, 'last', 2, 1);
  expect(mean.values).toEqual([2, 7, NaN, 12, 16, NaN, 10, 30, 40, 0, NaN, NaN, NaN, NaN, NaN]);
  expect(first.values[1]).toBe(4);
  expect(last.values[1]).toBe(8);
  expect(mean.validCount).toEqual([1, 4, 0, 1, 1, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0]);
  expect(mean.rowSlots).toEqual([
    7,
    1,
    0,
    6,
    1,
    1,
    8,
    3,
    4,
    MISSING_SLOT,
    MISSING_SLOT,
    MISSING_SLOT,
    MISSING_SLOT,
    MISSING_SLOT,
    MISSING_SLOT,
    1,
    MISSING_SLOT,
    9,
    MISSING_SLOT,
    MISSING_SLOT
  ]);
  expect(mean.invalidCount).toBe(7);
  expect(mean.rolling).toEqual([
    NaN,
    4.5,
    NaN,
    NaN,
    14,
    NaN,
    NaN,
    20,
    35,
    20,
    NaN,
    NaN,
    NaN,
    NaN,
    NaN
  ]);
  expect(mean.rowRolling.slice(0, 9)).toEqual([20, 4.5, NaN, NaN, 4.5, 4.5, 35, NaN, 14]);
  expect(first.rowRolling[1]).toBe(3);
  expect(last.rowRolling[1]).toBe(5);
  expect(mean.lagValues.slice(0, 10)).toEqual([NaN, 2, 7, NaN, 12, NaN, NaN, 10, 30, 40]);
  expect(mean.differences.slice(0, 10)).toEqual([NaN, 5, NaN, NaN, 4, NaN, NaN, 20, 10, -40]);
});

it('treats float32 difference overflow as missing while retaining the lag', () => {
  const magnitude = 2 ** 127;
  const observations = [-magnitude, magnitude].map((value, period) => ({
    station: 0,
    timestamp: PERIOD_ORIGIN + BigInt(period) * PERIOD_WIDTH,
    value,
    mask: 1
  }));
  const {lagValues, differences} = pivotAndMeltStations(observations, 'mean', 2, 1);
  expect(lagValues[1]).toBe(-magnitude);
  expect(differences[1]).toBeNaN();
});

it('refuses invalid stack shapes, axis descriptors, layouts, statuses and aliases', () => {
  const {device, graph, props, view, rollingMean} = createFixture();
  const reject = (patch: Partial<GPUStationStackProps>, message: RegExp) =>
    expect(() => addStationStackRecipe(graph, {...props, ...patch})).toThrow(message);
  try {
    reject({stationCount: 0}, /^fixture-stack stationCount must be an integer in/);
    reject({output: undefined}, /^fixture-stack output must be an object/);
    reject({periodAxis: undefined}, /^fixture-stack periodAxis must be a fixed period descriptor/);
    reject(
      {temporalContext: undefined},
      /^fixture-stack temporalContext must be a time context descriptor/
    );
    reject(
      {output: {...props.output, status: undefined} as unknown as GPUStationStackProps['output']},
      /^fixture-stack output.status must be an object containing invalidCount/
    );
    reject(
      {rollingMean: {...rollingMean, rows: undefined} as unknown as typeof rollingMean},
      /^fixture-stack rollingMean.rows must be an object with values and validity destinations/
    );
    reject(
      {stationCount: 0xfffffffe},
      /^fixture-stack stationCount \* periodAxis.count must be at most/
    );
    reject(
      {periodAxis: {...props.periodAxis, count: 0}},
      /^fixture-stack periodAxis.count must be an integer in/
    );
    reject(
      {periodAxis: {...props.periodAxis, width: 0n}},
      /^fixture-stack-period-index periods.width must be a positive integer/
    );
    reject(
      {periodAxis: {...props.periodAxis, origin: 1n << 63n}},
      /^fixture-stack-period-index periods.origin must be a signed Int64 bigint/
    );
    reject(
      {temporalContext: {...props.temporalContext, epoch: 1n}},
      /^fixture-stack-period-index needs times counted from the Unix epoch/
    );
    reject(
      {stationIds: view('uint32', 0)},
      /^fixture-stack stationIds length must be an integer in/
    );
    reject(
      {timestamps: view('uint32x2', ROW_COUNT - 1)},
      /^fixture-stack timestamps must have 4 rows/
    );
    reject({mask: view('uint32', ROW_COUNT + 1)}, /^fixture-stack mask must have 4 rows/);
    reject({values: view('float32', ROW_COUNT - 1)}, /^fixture-stack values must have 4 rows/);
    reject(
      {stationIds: view('float32', ROW_COUNT) as unknown as GPUStationStackProps['stationIds']},
      /^fixture-stack stationIds must be packed, uint32-aligned uint32 GPU data/
    );
    reject(
      {duplicateObservations: 'median' as 'mean'},
      /^fixture-stack duplicateObservations must be/
    );
    reject(
      {output: {...props.output, rowSlots: props.stationIds}},
      /^fixture-stack outputs must not share buffers with inputs: output.rowSlots conflicts with stationIds/
    );
    reject(
      {output: {...props.output, validity: props.output.validCount}},
      /^fixture-stack .*output\.(validity|validCount)/
    );
    reject(
      {output: {...props.output, values: view('float32', SLOT_COUNT - 1)}},
      /^fixture-stack output.values must have 6 rows/
    );
    reject(
      {output: {...props.output, status: {invalidCount: view('uint32', 2)}}},
      /^fixture-stack output.status.invalidCount must have 1 rows/
    );
    const unsupportedStatus = {...props.output.status, complete: view('uint32', 1)};
    reject(
      {output: {...props.output, status: unsupportedStatus}},
      /^fixture-stack .*output.status.complete/
    );
    reject(
      {rollingMean: {...rollingMean, windowLength: 129}},
      /^fixture-stack rollingMean.windowLength must be an integer in/
    );
    reject(
      {periodAxis: {...props.periodAxis, count: 257}},
      /^fixture-stack periodAxis.count with rollingMean must be at most 256/
    );
    reject(
      {
        rollingMean: {
          ...rollingMean,
          rows: {...rollingMean.rows, values: view('float32', SLOT_COUNT)}
        }
      },
      /^fixture-stack rollingMean.rows.values must have 4 rows/
    );
  } finally {
    device.destroy();
  }
});

it('allows disjoint outputs sharing a buffer only when their dispatch accesses are compatible', () => {
  const {device, graph, props, view} = createFixture();
  const backing = view('uint32', 2);
  const mean = graph.createDataView(backing.buffer, {format: 'float32', length: 1});
  const invalidCount = graph.createDataView(backing.buffer, {
    format: 'uint32',
    length: 1,
    byteOffset: 4
  });
  const packed: GPUStationStackProps = {
    ...props,
    stationCount: 1,
    periodAxis: {...props.periodAxis, count: 1},
    rollingMean: undefined,
    output: {
      values: mean,
      status: {invalidCount},
      rowSlots: props.output.rowSlots,
      validity: view('uint32', 1),
      validCount: view('uint32', 1)
    }
  };
  try {
    expect(addStationStackRecipe(graph, packed).outputs.values).toBe(mean);
    const mapperBacking = view('uint32', ROW_COUNT + 1);
    const rowSlots = graph.createDataView(mapperBacking.buffer, {
      format: 'uint32',
      length: ROW_COUNT
    });
    const mapperInvalidCount = graph.createDataView(mapperBacking.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: ROW_COUNT * 4
    });
    expect(() =>
      addStationStackRecipe(graph, {
        ...packed,
        id: 'fixture-mapper-alias',
        output: {...packed.output, rowSlots, status: {invalidCount: mapperInvalidCount}}
      })
    ).toThrow(
      /^fixture-mapper-alias output.rowSlots .*output.status.invalidCount .*aligned binding byte ranges must not overlap/
    );
    const validCount = graph.createDataView(backing.buffer, {format: 'uint32', length: 1});
    expect(() =>
      addStationStackRecipe(graph, {
        ...packed,
        id: 'fixture-mixed-access',
        output: {
          ...packed.output,
          validity: invalidCount,
          validCount,
          values: view('float32', 1),
          status: {invalidCount: view('uint32', 1)}
        }
      })
    ).toThrow(
      /^fixture-mixed-access output.validity must not share a buffer with read-only output.validCount/
    );
  } finally {
    device.destroy();
  }
});

it('validates the standalone melt and lag destinations', () => {
  const {device, props, view} = createFixture();
  try {
    const melt: GPUStationStackToRowsProps = {
      values: props.output.values,
      rowSlots: props.output.rowSlots,
      output: {values: view('float32', ROW_COUNT), validity: view('uint32', ROW_COUNT)}
    };
    expect(() => new GPUStationStackToRows({...melt, mask: view('uint32', ROW_COUNT)})).toThrow(
      /^station-stack-to-rows mask must have 6 rows/
    );
    expect(
      () =>
        new GPUStationStackToRows({
          ...melt,
          output: {...melt.output, validity: melt.rowSlots}
        })
    ).toThrow(/^station-stack-to-rows outputs must not share buffers with inputs/);
    expect(
      () =>
        new GPUStationStackToRows({
          ...melt,
          output: {...melt.output, values: view('float32', SLOT_COUNT)}
        })
    ).toThrow(/^station-stack-to-rows output.values must have 4 rows/);

    const lag: GPUStationStackLagDifferenceProps = {
      stationCount: 2,
      periodCount: 3,
      parameters: view('uint32', 1),
      values: props.output.values,
      output: {
        lag: view('float32', SLOT_COUNT),
        difference: view('float32', SLOT_COUNT),
        validity: view('uint32', SLOT_COUNT)
      }
    };
    expect(
      () =>
        new GPUStationStackToRows({
          ...melt,
          output: undefined
        } as unknown as GPUStationStackToRowsProps)
    ).toThrow(/^station-stack-to-rows output must be an object/);
    expect(
      () =>
        new GPUStationStackLagDifference({
          ...lag,
          output: undefined
        } as unknown as GPUStationStackLagDifferenceProps)
    ).toThrow(/^station-stack-lag-difference output must be an object/);
    expect(() => getGPUStationStackLagParameterValues(0, 3)).toThrow(
      /^getGPUStationStackLagParameterValues lag must be an integer in \[1, 3\]/
    );
    expect(() => getGPUStationStackLagParameterValues(4, 3)).toThrow(
      /^getGPUStationStackLagParameterValues lag must be an integer in \[1, 3\]/
    );
    expect(getGPUStationStackLagParameterValues(2, 3)).toEqual(new Uint32Array([2]));
    expect(() => new GPUStationStackLagDifference({...lag, parameters: view('uint32', 2)})).toThrow(
      /^station-stack-lag-difference parameters must have 1 rows/
    );
    expect(
      () => new GPUStationStackLagDifference({...lag, mask: view('uint32', ROW_COUNT)})
    ).toThrow(/^station-stack-lag-difference mask must have 6 rows/);
    expect(
      () =>
        new GPUStationStackLagDifference({
          ...lag,
          output: {...lag.output, difference: lag.values}
        })
    ).toThrow(/^station-stack-lag-difference outputs must not share buffers with inputs/);
    expect(
      () =>
        new GPUStationStackLagDifference({
          ...lag,
          output: {...lag.output, validity: view('uint32', ROW_COUNT)}
        })
    ).toThrow(/^station-stack-lag-difference output.validity must have 6 rows/);
  } finally {
    device.destroy();
  }
});

it('keeps float32 raster rolling as the default and validates the opt-in', () => {
  const {device, graph, props, view} = createFixture();
  const rolling: GPURasterRollingMeanProps = {
    cellCount: 2,
    chunkSliceCount: 3,
    windowLength: 3,
    values: view('float32', SLOT_COUNT),
    parameters: view('float32', GPU_RASTER_STREAMING_ACCUMULATOR_PARAMETER_LENGTH),
    ring: view('float32', SLOT_COUNT),
    seenCount: view('uint32', 2),
    output: view('float32', SLOT_COUNT)
  };
  try {
    const source = getParsedKernelSources(
      new GPURasterRollingMean(rolling).getCommandNodes(graph)
    ).get('raster-rolling-mean');
    expect(source).toContain('total += observation;');
    expect(source).toContain('mean = total / 3.0;');
    expect(source).not.toContain('getFiniteFixedPointMean');
    expect(
      () =>
        new GPURasterRollingMean({
          ...rolling,
          regularAccumulation: 'unsupported' as 'fixed-point'
        })
    ).toThrow(/^raster-rolling-mean regularAccumulation must be 'float32' or 'fixed-point'/);
    expect(
      () =>
        new GPURasterRollingMean({
          ...rolling,
          regularAccumulation: 'fixed-point',
          dateAxis: {acquisitionTimes: props.timestamps, temporalContext: props.temporalContext}
        })
    ).toThrow(/^raster-rolling-mean regularAccumulation must be omitted with dateAxis/);
  } finally {
    device.destroy();
  }
});

it.each([
  'mean',
  'last'
] as const)('declares bounded packed %s and rolling kernels', duplicateObservations => {
  const {device, graph, props} = createFixture();
  try {
    const nodes = captureGraphCommandNodes(graph, () => {
      addStationStackRecipe(graph, {...props, duplicateObservations});
    });
    const adapterIds = [
      'map-rows',
      'dense-validity',
      'rolling-parameters',
      'rolling-to-rows-publish'
    ];
    const sources = getParsedKernelSources(
      nodes.filter(node => adapterIds.some(suffix => node.id === `fixture-stack-${suffix}`))
    );
    expect(sources.size).toBe(adapterIds.length);
    expect(sources.get('fixture-stack-map-rows')).toContain('slot = station * 3u + period;');
    expect(sources.get('fixture-stack-map-rows')).toContain('atomicAdd(&invalidCount');
    expect(sources.get('fixture-stack-map-rows')).toContain('isFiniteValueBits(values[');
    expect(sources.get('fixture-stack-rolling-parameters')).toContain('= 3.0;');
    expect(sources.get('fixture-stack-rolling-to-rows-publish')).toContain('< 6u');
    for (const {source, id} of sources.configurations) {
      expect(getStorageBindingCount(source), id).toBeLessThanOrEqual(8);
      expect(source, id).not.toMatch(/\b(for|while|loop)\b/);
    }
    expect(nodes.some(node => node.id === 'fixture-stack-rolling-to-rows-gather-values')).toBe(
      true
    );
    const reductionNode =
      duplicateObservations === 'mean'
        ? 'fixture-stack-mean-means'
        : 'fixture-stack-endpoint-finish-values';
    expect(nodes.some(node => node.id === reductionNode)).toBe(true);
    const rollingNode = 'fixture-stack-rolling-mean';
    const consumerSources = getParsedKernelSources(
      nodes.filter(
        node =>
          node.id === rollingNode || (duplicateObservations === 'last' && node.id === reductionNode)
      )
    );
    expect(consumerSources.get(rollingNode)).toContain(
      'mean = getFiniteFixedPointMean(total, unitExponent, 2u);'
    );
    if (duplicateObservations === 'last') {
      expect(consumerSources.get(reductionNode)).toMatch(
        /if \(count == 0u\) \{\s*occupied\[[^\]]+\] = 0u;\s*firstOut\[[^\]]+\] = getNaN\(\);\s*lastOut\[[^\]]+\] = getNaN\(\);\s*return;\s*\}[\s\S]*firstOut\[[^\]]+\] = values\[/
      );
    }
  } finally {
    device.destroy();
  }
});
