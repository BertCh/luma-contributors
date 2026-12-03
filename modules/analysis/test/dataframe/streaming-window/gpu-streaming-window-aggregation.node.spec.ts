// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getGPUStreamingWindowAggregationParameterValues,
  GPUStreamingWindowAggregation,
  GPU_STREAMING_WINDOW_AGGREGATION_PARAMETER_LENGTH,
  GPU_STREAMING_WINDOW_AGGREGATION_SUMMARY_WORD_COUNT,
  type GPUStreamingWindowAggregationProps
} from '../../../src/dataframe-analysis/streaming-window/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  BATCH_CAPACITY,
  GROUP_COUNT,
  RESIDENT_CAPACITY,
  STREAMING_WINDOW_FRAMES
} from './streaming-window-fixtures';
import {replayStreamingWindowOracle} from './streaming-window-oracle';

function createProps(
  graph: GPUCommandGraph,
  groupCount = 2,
  batchRowCapacity = 3,
  residentRowCapacity = 4
): GPUStreamingWindowAggregationProps {
  const batchLength = groupCount * batchRowCapacity;
  const residentLength = groupCount * residentRowCapacity;
  const summaryLength = groupCount * GPU_STREAMING_WINDOW_AGGREGATION_SUMMARY_WORD_COUNT;
  const persistentRows = graph.importBuffer({
    id: 'resident',
    byteLength: residentLength * 12,
    usage: Buffer.STORAGE
  });
  const persistentSummary = graph.importBuffer({
    id: 'summary',
    byteLength: summaryLength * 4,
    usage: Buffer.STORAGE
  });
  const persistentWindow = graph.importBuffer({
    id: 'window',
    byteLength: GPU_STREAMING_WINDOW_AGGREGATION_PARAMETER_LENGTH * 4,
    usage: Buffer.STORAGE
  });
  return {
    groupCount,
    batchRowCapacity,
    residentRowCapacity,
    temporalContext: {
      encoding: 'int64-words',
      epoch: 'unix',
      unit: 'millisecond',
      axis: {kind: 'irregular'}
    },
    timestamps: createTransientView(graph, 'time', 'uint32x2', batchLength),
    values: createTransientView(graph, 'values', 'sint32', batchLength),
    batchRowCounts: createTransientView(graph, 'batch-counts', 'uint32', groupCount),
    mask: createTransientView(graph, 'mask', 'uint32', batchLength),
    parameters: createTransientView(
      graph,
      'parameters',
      'uint32',
      GPU_STREAMING_WINDOW_AGGREGATION_PARAMETER_LENGTH
    ),
    state: {
      rows: graph.createDataView(persistentRows, {format: 'uint32x3', length: residentLength}),
      summary: graph.createDataView(persistentSummary, {
        format: 'uint32',
        length: summaryLength
      }),
      window: graph.createDataView(persistentWindow, {
        format: 'uint32',
        length: GPU_STREAMING_WINDOW_AGGREGATION_PARAMETER_LENGTH
      })
    },
    output: {
      count: createTransientView(graph, 'count', 'uint32', groupCount),
      sum: createTransientView(graph, 'sum', 'uint32x3', groupCount),
      sumOfSquares: createTransientView(graph, 'squares', 'uint32x3', groupCount),
      minimum: createTransientView(graph, 'minimum', 'sint32', groupCount),
      maximum: createTransientView(graph, 'maximum', 'sint32', groupCount),
      validity: createTransientView(graph, 'validity', 'uint32', groupCount),
      status: {
        complete: createTransientView(graph, 'complete', 'uint32', 1),
        candidateOverflow: createTransientView(graph, 'candidate-overflow', 'uint32', 1),
        validity: createTransientView(graph, 'status-validity', 'uint32', 1)
      }
    }
  };
}

it('packs signed-low-first inclusive endpoints without modifying the destination on refusal', () => {
  const destination = new Uint32Array(6).fill(42);
  expect(
    getGPUStreamingWindowAggregationParameterValues(
      {start: -2n, end: 1n << 40n, reset: true},
      destination
    )
  ).toBe(destination);
  expect([...destination]).toEqual([0xfffffffe, 0xffffffff, 0, 256, 1, 42]);
  const original = destination.slice();
  const settings = {start: 0n, end: 1n};
  for (const [patch, message] of [
    [{start: -(1n << 63n) - 1n}, 'start must be a signed Int64 bigint'],
    [{end: 1n << 63n}, 'end must be a signed Int64 bigint'],
    [{start: 2n}, 'end must be greater than or equal to start'],
    [{reset: 2 as unknown as boolean}, 'reset must be boolean']
  ] as const) {
    expect(() =>
      getGPUStreamingWindowAggregationParameterValues({...settings, ...patch}, destination)
    ).toThrow(`streaming-window-aggregation ${message}`);
    expect(destination).toEqual(original);
  }
  expect(() =>
    getGPUStreamingWindowAggregationParameterValues(settings, destination.subarray(0, 4))
  ).toThrow('streaming-window-aggregation destination must have at least 5 uint32 elements');
});

it('rejects out-of-range capacities, malformed ports and aliases during construction', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createProps(graph);
    const construct = (overrides: Partial<GPUStreamingWindowAggregationProps>) =>
      new GPUStreamingWindowAggregation({...props, ...overrides});
    const malformedStatus = {...props.output.status, iterationCount: props.output.status.complete};
    const legacyStatus = {...props.output.status, overflow: props.output.status.complete};
    const stridedTime = graph.createDataView(
      graph.createTransientBuffer({id: 'strided', usage: Buffer.STORAGE, byteLength: 96}),
      {format: 'uint32x2', length: 6, byteStride: 16}
    );
    const refusals: readonly [Partial<GPUStreamingWindowAggregationProps>, string][] = [
      [{groupCount: 65537}, 'groupCount must be an integer in [1, 65536]'],
      [{batchRowCapacity: 0}, 'batchRowCapacity must be an integer in [1, 256]'],
      [{residentRowCapacity: 257}, 'residentRowCapacity must be an integer in [1, 256]'],
      [{temporalContext: undefined}, 'temporalContext must describe Int64 times'],
      [
        {temporalContext: {...props.temporalContext, encoding: 'double-single'}},
        'does not support double-single times; it reads int64-words'
      ],
      [{state: undefined}, 'state must supply persistent rows, summary and window'],
      [{output: undefined}, 'output must supply the statistics and status views'],
      [
        {output: {...props.output, status: undefined as never}},
        'output.status must supply complete, candidateOverflow and validity'
      ],
      [
        {output: {...props.output, status: malformedStatus}},
        'output.status.iterationCount has no writer; supported fields: complete, candidateOverflow, validity'
      ],
      [
        {output: {...props.output, status: legacyStatus}},
        'output.status.overflow has no writer; supported fields: complete, candidateOverflow, validity'
      ],
      [{timestamps: stridedTime}, 'timestamps must be packed, uint32-aligned uint32x2 GPU data'],
      [{values: props.mask as never}, 'values must be packed, uint32-aligned sint32 GPU data'],
      [{batchRowCounts: props.mask}, 'batchRowCounts must have 2 rows'],
      [{mask: props.batchRowCounts}, 'mask must have 6 rows'],
      [{parameters: props.batchRowCounts}, 'parameters must have 5 rows'],
      [
        {
          state: {
            ...props.state,
            rows: createTransientView(graph, 'temporary-resident', 'uint32x3', 8)
          }
        },
        'state.rows must use a persistent buffer'
      ],
      [{state: {...props.state, summary: props.batchRowCounts}}, 'state.summary must have 22 rows'],
      [
        {state: {...props.state, window: props.parameters}},
        'state.window must use a persistent buffer'
      ],
      [{output: {...props.output, sum: props.state.rows}}, 'output.sum must have 2 rows'],
      [{output: {...props.output, validity: props.mask!}}, 'output.validity must have 2 rows'],
      [
        {output: {...props.output, status: {...props.output.status, complete: props.output.count}}},
        'output.status.complete must have 1 rows'
      ],
      [
        {output: {...props.output, count: props.batchRowCounts}},
        'outputs must not share buffers with inputs: output.count conflicts with batchRowCounts'
      ],
      [
        {output: {...props.output, validity: props.output.count}},
        'output.count chunk 0 and output.validity chunk 0 aligned binding byte ranges must not overlap'
      ]
    ];
    for (const [overrides, message] of refusals) {
      expect(() => construct(overrides), message).toThrow(
        `streaming-window-aggregation ${message}`
      );
    }
    const contributor = construct({});
    expect(() => contributor.getCommandNodes(new GPUCommandGraph(device))).toThrow(
      'streaming-window-aggregation views must belong to the target graph'
    );
  } finally {
    device.destroy();
  }
});

it('refuses a destination installed by a supported status getter', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createProps(graph);
    const iterationCount = createTransientView(graph, 'iteration-count', 'uint32', 1);
    const status = {
      candidateOverflow: props.output.status.candidateOverflow,
      validity: props.output.status.validity,
      get complete() {
        Object.defineProperty(this, 'iterationCount', {value: iterationCount});
        return props.output.status.complete;
      }
    };
    expect(
      () => new GPUStreamingWindowAggregation({...props, output: {...props.output, status}})
    ).toThrow('streaming-window-aggregation output.status.iterationCount was added or removed');
  } finally {
    device.destroy();
  }
});

it('accepts plain status metadata and snapshots the writable ports', () => {
  const device = createNullWebGPUDevice();
  try {
    const props = createProps(new GPUCommandGraph(device));
    const status = {...props.output.status, label: 'live'};
    const contributor = new GPUStreamingWindowAggregation({
      ...props,
      output: {...props.output, status}
    });
    expect(contributor.props.output.status).toEqual(props.output.status);
  } finally {
    device.destroy();
  }
});

it('snapshots caller view maps and declares a fixed five-stage graph within the binding cap', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createProps(graph);
    const originalComplete = props.output.status.complete;
    const contributor = new GPUStreamingWindowAggregation(props);
    props.residentRowCapacity = 1;
    props.output.status.complete = props.output.status.candidateOverflow;
    props.state.window = props.parameters;
    expect(contributor.props.output.status.complete).toBe(originalComplete);
    expect(contributor.props.state.window).not.toBe(props.parameters);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.map(node => node.id)).toEqual([
      'streaming-window-aggregation-prepare',
      'streaming-window-aggregation-preflight',
      'streaming-window-aggregation-update',
      'streaming-window-aggregation-commit-window',
      'streaming-window-aggregation-publish'
    ]);
    const sources = getParsedKernelSources(nodes);
    expect(sources.size).toBe(5);
    for (const {source} of sources.configurations) {
      expect(getStorageBindingCount(source)).toBeLessThanOrEqual(8);
    }
    const update = 'streaming-window-aggregation-update';
    expect(sources.constantsById.get(update)).toMatchObject({
      BATCH_ROW_CAPACITY: 3,
      RESIDENT_ROW_CAPACITY: 4
    });
    expect(sources.get(update)).toContain('negateFixedPoint(toSquareSumWords(value))');
    expect(sources.get(update)).toContain('if (!expires && batchCount == 0u)');

    const unmaskedGraph = new GPUCommandGraph(device);
    const unmasked = new GPUStreamingWindowAggregation({
      ...createProps(unmaskedGraph),
      mask: undefined
    });
    const unmaskedSources = getParsedKernelSources(unmasked.getCommandNodes(unmaskedGraph));
    expect(unmaskedSources.get(update)).not.toContain('batchMask');
  } finally {
    device.destroy();
  }
});

it('declares legal group workgroups for 129 groups on a 128-invocation device', () => {
  const device = createNullWebGPUDevice();
  try {
    Object.assign(device.limits, {
      maxComputeWorkgroupSizeX: 128,
      maxComputeInvocationsPerWorkgroup: 128
    });
    const graph = new GPUCommandGraph(device);
    const contributor = new GPUStreamingWindowAggregation(createProps(graph, 129, 1, 1));
    const sources = getParsedKernelSources(contributor.getCommandNodes(graph));
    expect(sources.get('streaming-window-aggregation-prepare')).toContain('@workgroup_size(2)');
    expect(sources.get('streaming-window-aggregation-commit-window')).toContain(
      '@workgroup_size(2)'
    );
    for (const pass of ['preflight', 'update', 'publish']) {
      const name = `streaming-window-aggregation-${pass}`;
      expect(sources.get(name)).toContain('@workgroup_size(128)');
      expect(sources.constantsById.get(name)).toMatchObject({
        INVOCATION_COUNT: 129,
        WGSL_KERNEL_DISPATCH_X: 2
      });
    }
  } finally {
    device.destroy();
  }
});

it('rebuilds the statistics independently with signed and wide integer results', () => {
  const results = replayStreamingWindowOracle(
    STREAMING_WINDOW_FRAMES,
    GROUP_COUNT,
    BATCH_CAPACITY,
    RESIDENT_CAPACITY
  );
  expect(results[0].status).toEqual({complete: 0, validity: 0, candidateOverflow: 0});
  expect(results[2].groups[1]).toEqual({
    count: 3,
    sum: 11n,
    sumOfSquares: 153n,
    minimum: -5,
    maximum: 8,
    validity: 1
  });
  expect(results[3].groups[1]).toEqual({
    count: 1,
    sum: -5n,
    sumOfSquares: 25n,
    minimum: -5,
    maximum: -5,
    validity: 1
  });
  expect(results[4].status).toEqual({complete: 0, validity: 1, candidateOverflow: 1});
  expect(results[4].groups).toEqual(results[3].groups);
  expect(results[5].groups[2]).toEqual({
    count: 4,
    sum: -(1n << 33n),
    sumOfSquares: 1n << 64n,
    minimum: -(2 ** 31),
    maximum: -(2 ** 31),
    validity: 1
  });
  expect(results[6].groups.map(({count, sum}) => [count, sum])).toEqual([
    [1, -(1n << 31n)],
    [0, 0n],
    [3, -3n * (1n << 31n)]
  ]);
  for (const rejected of results.slice(7, 13)) {
    expect(rejected.status).toEqual({complete: 0, validity: 0, candidateOverflow: 0});
    expect(rejected.groups).toEqual(results[6].groups);
  }
  expect(results[13].groups.map(({count, validity}) => [count, validity])).toEqual([
    [0, 0],
    [1, 1],
    [0, 0]
  ]);
  expect(results[14].groups.map(({count}) => count)).toEqual([0, 0, 0]);
  expect(results[16].groups[0]).toEqual({
    count: 1,
    sum: 4n,
    sumOfSquares: 16n,
    minimum: 4,
    maximum: 4,
    validity: 1
  });
  expect(results[17].status).toEqual({complete: 0, validity: 0, candidateOverflow: 1});
  expect(results[17].groups).toEqual(results[16].groups);
});
