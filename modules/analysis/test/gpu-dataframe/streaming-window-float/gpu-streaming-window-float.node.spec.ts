// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GET_ORDERED_KEY_FROM_BITS_WGSL,
  GET_ORDERED_KEY_WGSL,
  IS_FINITE_VALUE_BITS_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../../src/analysis-core/kernels/wgsl-common';
import {
  GPU_STREAMING_WINDOW_AGGREGATION_FLOAT_SUMMARY_WORD_COUNT,
  GPUStreamingWindowAggregation,
  type GPUStreamingWindowAggregationProps
} from '../../../src/dataframe-analysis/streaming-window/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  FLOAT_WINDOW_BATCH_CAPACITY,
  FLOAT_WINDOW_CAPACITY_FRAMES,
  FLOAT_WINDOW_FRAMES,
  FLOAT_WINDOW_GROUP_COUNT,
  FLOAT_WINDOW_RESIDENT_CAPACITY,
  FLOAT_WINDOW_SQUARE_OVERFLOW_RESET
} from './streaming-window-float-fixture';
import {getFloatBits, replayFloatWindows} from './streaming-window-float-oracle';

function createProps(graph: GPUCommandGraph): GPUStreamingWindowAggregationProps<'float32'> {
  function persistent<Format extends 'uint32' | 'uint32x3'>(
    id: string,
    format: Format,
    length: number
  ) {
    const handle = graph.importBuffer({
      id,
      usage: Buffer.STORAGE,
      byteLength: length * (format === 'uint32x3' ? 12 : 4)
    });
    return graph.createDataView(handle, {format, length});
  }
  return {
    groupCount: 2,
    batchRowCapacity: 3,
    residentRowCapacity: 4,
    temporalContext: {
      encoding: 'int64-words',
      unit: 'nanosecond',
      epoch: 'unix',
      axis: {kind: 'irregular'}
    },
    timestamps: createTransientView(graph, 'timestamps', 'uint32x2', 6),
    values: createTransientView(graph, 'values', 'float32', 6),
    batchRowCounts: createTransientView(graph, 'batch-counts', 'uint32', 2),
    mask: createTransientView(graph, 'mask', 'uint32', 6),
    parameters: createTransientView(graph, 'parameters', 'uint32', 5),
    state: {
      rows: persistent('rows', 'uint32x3', 8),
      summary: persistent(
        'summary',
        'uint32',
        2 * GPU_STREAMING_WINDOW_AGGREGATION_FLOAT_SUMMARY_WORD_COUNT
      ),
      window: persistent('window', 'uint32', 5)
    },
    output: {
      count: createTransientView(graph, 'count', 'uint32', 2),
      sum: createTransientView(graph, 'sum', 'float32', 2),
      sumOfSquares: createTransientView(graph, 'squares', 'float32', 2),
      minimum: createTransientView(graph, 'minimum', 'float32', 2),
      maximum: createTransientView(graph, 'maximum', 'float32', 2),
      validity: createTransientView(graph, 'validity', 'uint32', 2),
      status: {
        complete: createTransientView(graph, 'complete', 'uint32', 1),
        candidateOverflow: createTransientView(graph, 'candidate-overflow', 'uint32', 1),
        validity: createTransientView(graph, 'frame-validity', 'uint32', 1),
        sumOverflow: createTransientView(graph, 'sum-overflow', 'uint32', 1),
        invalidCount: createTransientView(graph, 'invalid-count', 'uint32', 1)
      }
    }
  };
}

it('checks float-specific summary, statistic and status ports at construction', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createProps(graph);
    const {output, state} = props;
    const strided = graph.createDataView(
      graph.createTransientBuffer({id: 'strided', byteLength: 48, usage: Buffer.STORAGE}),
      {format: 'float32', length: 6, byteStride: 8}
    );
    const unsupported = {...output.status, overflow: output.status.sumOverflow};
    const refusals: readonly [Partial<typeof props>, string][] = [
      [{groupCount: 65537}, 'groupCount must be an integer in [1, 65536]'],
      [{batchRowCapacity: 257}, 'batchRowCapacity must be an integer in [1, 256]'],
      [{residentRowCapacity: 0}, 'residentRowCapacity must be an integer in [1, 256]'],
      [{values: strided}, 'values must be packed, uint32-aligned float32 GPU data'],
      [{values: output.sum}, 'values must have 6 rows'],
      [
        {output: {...output, status: undefined as never}},
        'output.status must supply complete, candidateOverflow, validity, sumOverflow and invalidCount'
      ],
      [{state: {...state, summary: state.window}}, 'state.summary must have 14 rows'],
      [
        {state: {...state, summary: createTransientView(graph, 'wrong-summary', 'uint32', 14)}},
        'state.summary must use a persistent buffer'
      ],
      [
        {output: {...output, sum: output.count as never}},
        'output.sum must be packed, uint32-aligned float32 GPU data'
      ],
      [{output: {...output, sumOfSquares: props.values}}, 'output.sumOfSquares must have 2 rows'],
      [
        {output: {...output, minimum: output.count as never}},
        'output.minimum must be packed, uint32-aligned float32 GPU data'
      ],
      [
        {output: {...output, maximum: output.count as never}},
        'output.maximum must be packed, uint32-aligned float32 GPU data'
      ],
      [
        {output: {...output, status: {...output.status, sumOverflow: undefined as never}}},
        'output.status.sumOverflow must be one packed view; received undefined'
      ],
      [
        {output: {...output, status: {...output.status, sumOverflow: output.count}}},
        'output.status.sumOverflow must have 1 rows'
      ],
      [
        {output: {...output, status: {...output.status, sumOverflow: output.sum as never}}},
        'output.status.sumOverflow must be packed, uint32-aligned uint32 GPU data'
      ],
      [
        {output: {...output, status: {...output.status, invalidCount: undefined as never}}},
        'output.status.invalidCount must be one packed view; received undefined'
      ],
      [
        {output: {...output, status: {...output.status, invalidCount: output.sum as never}}},
        'output.status.invalidCount must be packed, uint32-aligned uint32 GPU data'
      ],
      [
        {output: {...output, status: {...output.status, invalidCount: output.count}}},
        'output.status.invalidCount must have 1 rows'
      ],
      [
        {
          output: {...output, status: {...output.status, invalidCount: output.status.sumOverflow}}
        },
        'output.status.sumOverflow chunk 0 and output.status.invalidCount chunk 0 aligned binding byte ranges must not overlap'
      ],
      [
        {output: {...output, status: unsupported}},
        'output.status.overflow has no writer; supported fields: complete, candidateOverflow, validity, sumOverflow, invalidCount'
      ]
    ];
    for (const [overrides, message] of refusals) {
      expect(() => new GPUStreamingWindowAggregation({...props, ...overrides}), message).toThrow(
        `streaming-window-aggregation ${message}`
      );
    }
  } finally {
    device.destroy();
  }
});

it('snapshots both float-only status views and gates persistent writes after preflight', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createProps(graph);
    const originalStatus = {...props.output.status};
    const contributor = new GPUStreamingWindowAggregation({...props, mask: undefined});
    props.output.status.sumOverflow = originalStatus.invalidCount;
    props.output.status.invalidCount = originalStatus.sumOverflow;
    expect(contributor.props.output.status).toEqual(originalStatus);
    const nodes = contributor.getCommandNodes(graph);
    const stages = ['prepare', 'preflight', 'update', 'commit-window', 'publish'];
    expect(nodes.map(node => node.id)).toEqual(stages.map(stage => `${contributor.id}-${stage}`));
    const sources = getParsedKernelSources(nodes);
    for (const {source} of sources.configurations) {
      expect(getStorageBindingCount(source)).toBeLessThanOrEqual(8);
      expect(source).not.toContain('batchMask');
    }
    const preflight = sources.get(`${contributor.id}-preflight`);
    expect(preflight).toContain('var<storage, read> inputValues: array<u32>');
    expect(preflight).toContain('var<storage, read> residentWords: array<u32>');
    expect(preflight).toContain('var<storage, read> summaryWords: array<u32>');
    expect(preflight).toContain('roundWindowAccumulator(&sumOfSquares)');
    expect(preflight).toContain(IS_FINITE_VALUE_BITS_WGSL.trim());
    expect(preflight).toContain(GET_ORDERED_KEY_FROM_BITS_WGSL.trim());
    expect(preflight).toContain('isFiniteValueBits(bits)');
    expect(preflight).toContain('getOrderedKeyFromBits(bits) <');
    const update = sources.get(`${contributor.id}-update`);
    expect(update).toContain('if (!canCommitFrame()) { return; }');
    expect(update).toContain(IS_FINITE_VALUE_BITS_WGSL.trim());
    expect(update).not.toContain('roundWindowAccumulator');
  } finally {
    device.destroy();
  }
});

it('shares the word predicates with the float-taking WGSL wrappers', () => {
  expect(IS_FINITE_VALUE_WGSL).toContain(IS_FINITE_VALUE_BITS_WGSL.trim());
  expect(IS_FINITE_VALUE_WGSL).toContain('return isFiniteValueBits(bitcast<u32>(value));');
  expect(GET_ORDERED_KEY_WGSL).toContain(GET_ORDERED_KEY_FROM_BITS_WGSL.trim());
  expect(GET_ORDERED_KEY_WGSL).toContain('return getOrderedKeyFromBits(bitcast<u32>(x));');
});

it('rejects two incoming rows when three survive and accepts the retry after one expires', () => {
  const [initial, refused, retried] = replayFloatWindows(
    FLOAT_WINDOW_CAPACITY_FRAMES,
    FLOAT_WINDOW_BATCH_CAPACITY,
    FLOAT_WINDOW_RESIDENT_CAPACITY
  );
  const lastGroup = FLOAT_WINDOW_GROUP_COUNT - 1;
  expect(initial.groups[lastGroup].count).toBe(3);
  expect(refused.status).toEqual({
    complete: 0,
    candidateOverflow: 1,
    validity: 1,
    sumOverflow: 0,
    invalidCount: 0
  });
  expect(refused.groups).toEqual(initial.groups);
  expect(retried.status).toMatchObject({complete: 1, candidateOverflow: 0});
  expect(retried.groups[0]).toMatchObject({count: 1, sum: getFloatBits(0.5)});
  expect(retried.groups[lastGroup]).toMatchObject({
    count: 4,
    sum: getFloatBits(10),
    sumOfSquares: getFloatBits(37.625),
    earliest: 10n
  });
});

it('distinguishes square overflow from capacity with one row and one resident slot', () => {
  const [refused] = replayFloatWindows(
    [FLOAT_WINDOW_SQUARE_OVERFLOW_RESET],
    FLOAT_WINDOW_BATCH_CAPACITY,
    1
  );
  expect(refused.status).toEqual({
    complete: 0,
    candidateOverflow: 0,
    validity: 1,
    sumOverflow: 1,
    invalidCount: 0
  });
  expect(refused.groups.every(group => group.count === 0)).toBe(true);
});

it('recomputes every accepted window with exact cancellation and ties-to-even', () => {
  const results = replayFloatWindows(
    FLOAT_WINDOW_FRAMES,
    FLOAT_WINDOW_BATCH_CAPACITY,
    FLOAT_WINDOW_RESIDENT_CAPACITY
  );
  const lastGroup = FLOAT_WINDOW_GROUP_COUNT - 1;
  expect(results[0].status).toMatchObject({complete: 0, validity: 0});
  expect(results[1].groups[0]).toMatchObject({
    count: 4,
    sum: getFloatBits(0.75),
    sumOfSquares: getFloatBits(2 ** 121),
    minimum: getFloatBits(-(2 ** 60)),
    maximum: getFloatBits(2 ** 60),
    earliest: -1n
  });
  expect(results[1].groups[lastGroup]).toMatchObject({count: 2, minimum: 0x80000000, maximum: 0});
  expect(results[1].status).toMatchObject({complete: 1, invalidCount: 3});
  expect(results[2].groups[0]).toMatchObject({
    count: 3,
    sum: getFloatBits(0.5),
    sumOfSquares: getFloatBits(0.625)
  });
  expect(results[3].groups).toEqual(results[2].groups);
  expect(results[3].status).toMatchObject({complete: 0, validity: 1, candidateOverflow: 1});
  expect(results[4].groups[0]).toMatchObject({count: 4, sum: getFloatBits(0.375)});
  expect(results[4].groups[1].sum).toBe(0x3f800000);
  expect(results[4].groups[2].sum).toBe(0xbf800001);
  expect(results[4].groups[lastGroup].sumOfSquares).toBe(1);
  expect(results[5].groups).toEqual(results[4].groups);
  expect(results[5].status).toMatchObject({
    complete: 0,
    validity: 1,
    candidateOverflow: 0,
    sumOverflow: 1
  });
  expect(results[6].groups[0]).toMatchObject({
    count: 2,
    sum: 0,
    sumOfSquares: getFloatBits(0.03125)
  });
  expect(results[7].groups[0]).toMatchObject({count: 1, sum: 0x80000001, sumOfSquares: 0});
  expect(results[7].groups[lastGroup].sumOfSquares).toBe(0);
  expect(results[8].status).toMatchObject({complete: 0, validity: 0, invalidCount: 1});
  expect(results[12].groups).toEqual(results[7].groups);
  expect(results[13].groups[0]).toMatchObject({count: 2, sum: getFloatBits(2.75)});
  expect(results[14].groups[0]).toMatchObject({count: 1, sum: getFloatBits(4.25)});
  expect(results[17].groups[0].sumOfSquares).toBe(0x7f7fffff);
  expect(results[18].status).toMatchObject({complete: 0, validity: 1, sumOverflow: 1});
  expect(results[18].groups).toEqual(results[17].groups);
});
