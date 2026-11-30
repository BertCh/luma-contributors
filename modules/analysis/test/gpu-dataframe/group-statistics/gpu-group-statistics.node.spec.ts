// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ComputePipeline} from '@luma.gl/core';
import {
  addGPUCommandNodes,
  createTransientView,
  GPUCommandGraph,
  GraphVectorView
} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {createGroupStatisticsKernelNode} from '../../../src/dataframe-analysis/group-statistics/group-statistics-kernel';
import {
  GPUGroupStatistics,
  type GPUGroupStatistic,
  type GPUGroupStatisticsProps
} from '../../../src/dataframe-analysis/group-statistics/index';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  computeColumnStatistics,
  computeGroupStatisticsOnCPU,
  interpolateQuantile
} from './group-statistics-oracle';

let serial = 0;

it('destroys the runtime uniform when pipeline construction throws', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const createBuffer = device.createBuffer.bind(device);
  const destroyUniform = vi.fn();
  vi.spyOn(device, 'createBuffer').mockImplementation(props => {
    const buffer = createBuffer(props);
    if ('id' in props && props.id === 'failing-group-kernel-parameters') {
      const destroy = buffer.destroy.bind(buffer);
      vi.spyOn(buffer, 'destroy').mockImplementation(() => {
        destroyUniform();
        destroy();
      });
    }
    return buffer;
  });
  const pipelineError = new Error('injected group pipeline failure');
  vi.spyOn(device, 'createComputePipeline').mockImplementation(() => {
    throw pipelineError;
  });
  addGPUCommandNodes(graph, [
    createGroupStatisticsKernelNode(graph, {
      id: 'failing-group-kernel',
      operation: 'GPUGroupStatistics',
      bindings: [],
      invocationCount: 1,
      body: ''
    })
  ]);
  try {
    expect(() => graph.compile()).toThrow(pipelineError);
    expect(destroyUniform).toHaveBeenCalledTimes(1);
  } finally {
    device.destroy();
    vi.restoreAllMocks();
  }
});

function createProps(
  graph: GPUCommandGraph,
  overrides: Partial<GPUGroupStatisticsProps> = {},
  statistics: readonly GPUGroupStatistic[] = ['count', 'mean']
): GPUGroupStatisticsProps {
  const view = <Format extends 'uint32' | 'float32' | 'uint32x2'>(format: Format, length: number) =>
    createTransientView(graph, `view-${serial++}`, format, length);
  return {
    keys: view('uint32', 10),
    columns: [
      {
        values: view('float32', 10),
        statistics,
        output: {counts: view('uint32', 4), means: view('float32', 4)}
      }
    ],
    output: {
      keys: view('uint32', 4),
      counts: view('uint32', 4),
      status: {count: view('uint32', 1), overflow: view('uint32', 1)}
    },
    ...overrides
  };
}

it.each([512, 513])('unique-only count keeps the exact workload for %i rows', rowCount => {
  const device = createNullWebGPUDevice();
  Object.defineProperty(device, 'props', {
    value: {...device.props, _cacheShaders: false, _cachePipelines: false}
  });
  const createPipeline = vi
    .spyOn(device, 'createComputePipeline')
    .mockImplementation(({id}) => ({id, destroy() {}}) as ComputePipeline);
  const graph = new GPUCommandGraph(device);
  const capacity = 256;
  const output = createTransientView(graph, 'offset-counts', 'uint32', capacity + 64);
  const callerView = graph.createDataView(output.buffer, {format: 'uint32', length: 1});
  const uniqueCounts = graph.createDataView(output.buffer, {
    format: 'uint32',
    length: capacity,
    byteOffset: 256
  });
  const contributor = new GPUGroupStatistics({
    id: 'distinct',
    keys: createTransientView(graph, 'keys', 'uint32', rowCount),
    columns: [
      {
        values: createTransientView(graph, 'values', 'float32', rowCount),
        statistics: ['uniqueCount'],
        output: {uniqueCounts}
      }
    ],
    output: {
      keys: createTransientView(graph, 'keys-output', 'uint32', capacity),
      counts: createTransientView(graph, 'counts-output', 'uint32', capacity),
      status: {
        count: createTransientView(graph, 'count', 'uint32', 1),
        overflow: createTransientView(graph, 'overflow', 'uint32', 1)
      }
    }
  });
  try {
    const nodes = contributor.getCommandNodes(graph);
    const find = (name: string) => nodes.find(node => node.id === `distinct-c0-${name}`);
    expect(find('run-clear')?.workload).toMatchObject({
      operation: 'GPUGroupStatistics',
      variant: 'run-clear',
      maximumInvocationCount: capacity
    });
    expect(find('count-runs')?.workload).toMatchObject({
      operation: 'GPUGroupStatistics',
      variant: 'count-runs',
      maximumInvocationCount: rowCount
    });
    graph.addComputePass({
      id: 'caller',
      dependsOn: ['distinct-c0-run-clear'],
      resources: [{buffer: callerView, usage: 'storage-read'}],
      compile: () => ({encode: () => {}})
    });
    addGPUCommandNodes(graph, nodes);
    const compiled = graph.compile();
    try {
      const order = compiled.preflight.nodes.map(node => node.id);
      expect(order.indexOf('distinct-c0-run-clear')).toBeLessThan(order.indexOf('caller'));
      expect(order.indexOf('caller')).toBeLessThan(order.indexOf('distinct-c0-finish-unique'));
    } finally {
      compiled.destroy();
    }
    expect(
      createPipeline.mock.calls
        .map(([props]) => props.id)
        .filter(id => id && /distinct-c0-(run-clear|count-runs)/.test(id))
    ).toEqual(['distinct-c0-run-clear', 'distinct-c0-count-runs']);
  } finally {
    createPipeline.mockRestore();
    device.destroy();
  }
});

function expectThrows(
  overrides: (graph: GPUCommandGraph) => Partial<GPUGroupStatisticsProps>,
  message: RegExp,
  statistics?: readonly GPUGroupStatistic[]
): void {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  expect(() => new GPUGroupStatistics(createProps(graph, overrides(graph), statistics))).toThrow(
    message
  );
  device.destroy();
}

it('oracle: textbook statistics of 1, 2, 3, 4', () => {
  const sample = computeColumnStatistics([1, 2, 3, 4], {
    variance: 'sample',
    fractions: [0, 0.25, 1],
    sumScale: 65536
  });
  expect(sample.count).toBe(4);
  expect(sample.sum).toBe(10n * 65536n);
  expect(sample.mean).toBe(2.5);
  expect(sample.variance).toBeCloseTo(5 / 3, 12);
  expect(sample.skewness).toBeCloseTo(0, 12);
  expect(sample.kurtosis).toBeCloseTo(-1.36, 12);
  expect(sample.median).toBe(2.5);
  expect(sample.percentiles).toEqual([1, 1.75, 4]);
  expect([sample.minimum, sample.maximum, sample.uniqueCount]).toEqual([1, 4, 4]);
  const population = computeColumnStatistics([1, 2, 3, 4], {
    variance: 'population',
    fractions: [],
    sumScale: 65536
  });
  expect(population.variance).toBeCloseTo(1.25, 12);
  expect(population.standardDeviation).toBeCloseTo(Math.sqrt(1.25), 12);
});

it('oracle: non-finite values, -0, ties, empty and single-value groups', () => {
  const options = {
    variance: 'sample' as const,
    fractions: [0.5],
    sumScale: 65536
  };
  // The mode of {3, 1, 1, 3, 2} ties between 1 and 3 and resolves to the smallest value.
  const tie = computeColumnStatistics([3, 1, NaN, 1, 3, Infinity, 2], options);
  expect([tie.count, tie.mode, tie.uniqueCount]).toEqual([5, 1, 3]);
  const zero = computeColumnStatistics([-0, 0, -0], options);
  expect(Object.is(zero.minimum, 0)).toBe(true);
  expect(zero.uniqueCount).toBe(1);
  expect(Object.is(zero.median, 0)).toBe(true);
  const empty = computeColumnStatistics([NaN, -Infinity], options);
  expect(empty.count).toBe(0);
  expect(empty.sum).toBe(0n);
  expect(Number.isNaN(empty.mean) && Number.isNaN(empty.median) && Number.isNaN(empty.mode)).toBe(
    true
  );
  const single = computeColumnStatistics([7], options);
  expect(Number.isNaN(single.variance)).toBe(true);
  expect(single.median).toBe(7);
  expect(Number.isNaN(single.skewness)).toBe(true);
  // B-14: a fraction outside [0, 1] is NaN (was clamped), as in GPUColumnQuantiles.
  expect(Number.isNaN(interpolateQuantile([1, 2], 5))).toBe(true);
  expect(Number.isNaN(interpolateQuantile([1, 2], -1))).toBe(true);
  expect(Number.isNaN(interpolateQuantile([1, 2], NaN))).toBe(true);
});

it('oracle: keys, masks, reserved keys, capacity and z-scores', () => {
  const result = computeGroupStatisticsOnCPU({
    keys: [5n, 2n, 5n, 0xffffffffn, 2n, 9n, 5n],
    keyBits: 32,
    mask: Uint32Array.from([1, 1, 1, 1, 1, 0, 1]),
    columns: [Float32Array.from([1, 10, 3, 99, 20, 7, NaN])],
    variance: 'sample',
    fractions: [],
    sumScale: 65536,
    capacity: 1
  });
  expect(result.requiredCount).toBe(2);
  expect(result.groups.map(group => [group.key, group.count])).toEqual([[2n, 2]]);
  expect(result.groups[0].columns[0].mean).toBe(15);
  // Group 2 has values 10 and 20: sd = sqrt(50), z = +-1/sqrt(2).
  expect(result.zScores[0][1]).toBeCloseTo(-Math.SQRT1_2, 12);
  expect(result.zScores[0][4]).toBeCloseTo(Math.SQRT1_2, 12);
  // Rows of the dropped group 5, the reserved key and the masked row stay NaN.
  expect([0, 2, 3, 5, 6].every(row => Number.isNaN(result.zScores[0][row]))).toBe(true);
  const wide = computeGroupStatisticsOnCPU({
    keys: [(1n << 32n) | 3n, 3n, 0xffffffffffffffffn],
    keyBits: 64,
    columns: [Float32Array.from([1, 2, 3])],
    variance: 'population',
    fractions: [],
    sumScale: 65536,
    capacity: 4
  });
  expect(wide.groups.map(group => group.key)).toEqual([3n, (1n << 32n) | 3n]);
});

it('GPUGroupStatistics validates props', () => {
  const view = <Format extends 'uint32' | 'float32' | 'uint32x2'>(
    graph: GPUCommandGraph,
    format: Format,
    length: number
  ) => createTransientView(graph, `v-${serial++}`, format, length);
  expectThrows(graph => ({keys: view(graph, 'float32', 10) as never}), /keys/);
  for (const rowCount of [0, 2 ** 31 + 1]) {
    expectThrows(
      graph => ({keys: view(graph, 'uint32', rowCount), columns: []}),
      /group-statistics keys.length must be an integer in \[1, 2147483648\]/
    );
  }
  expectThrows(graph => ({mask: view(graph, 'uint32', 9)}), /mask must have the same length/);
  expectThrows(() => ({variance: 'bogus' as never}), /variance/);
  expectThrows(() => ({sumScale: 0}), /sumScale/);
  expectThrows(
    graph => ({
      output: {
        keys: view(graph, 'uint32x2', 4),
        counts: view(graph, 'uint32', 4),
        status: {count: view(graph, 'uint32', 1), overflow: view(graph, 'uint32', 1)}
      }
    }),
    /output.keys/
  );
  expectThrows(
    graph => ({
      output: {
        keys: view(graph, 'uint32', 4),
        counts: view(graph, 'uint32', 3),
        status: {count: view(graph, 'uint32', 1), overflow: view(graph, 'uint32', 1)}
      }
    }),
    /same length as output.keys/
  );
  expectThrows(
    graph => ({
      output: {
        keys: view(graph, 'uint32', 4),
        counts: view(graph, 'uint32', 4),
        status: {count: view(graph, 'uint32', 0), overflow: view(graph, 'uint32', 1)}
      }
    }),
    /one uint32 row/
  );
  expectThrows(
    graph => ({
      columns: [
        {
          values: view(graph, 'float32', 9),
          statistics: ['count'],
          output: {counts: view(graph, 'uint32', 4)}
        }
      ]
    }),
    /values must have the same length/
  );
  expectThrows(
    graph => ({
      columns: [
        {
          values: view(graph, 'float32', 10),
          statistics: ['mean'],
          output: {counts: view(graph, 'uint32', 4)}
        }
      ]
    }),
    /output.counts requires statistic 'count'|statistic 'mean' needs output.means/
  );
  expectThrows(
    graph => ({
      columns: [
        {
          values: view(graph, 'float32', 10),
          statistics: ['median'],
          output: {}
        }
      ]
    }),
    /statistic 'median' needs output.medians/
  );
  expectThrows(
    graph => ({
      columns: [
        {
          values: view(graph, 'float32', 10),
          statistics: ['zScore'],
          output: {zScores: view(graph, 'float32', 4)}
        }
      ]
    }),
    /zScores must have the same length as keys/
  );
  expectThrows(
    graph => ({
      columns: [
        {
          values: view(graph, 'float32', 10),
          statistics: ['percentiles'],
          output: {quantiles: view(graph, 'float32', 8)}
        }
      ]
    }),
    /needs the probabilities view/
  );
  expectThrows(
    graph => ({
      probabilities: view(graph, 'float32', 3),
      columns: [
        {
          values: view(graph, 'float32', 10),
          statistics: ['percentiles'],
          output: {quantiles: view(graph, 'float32', 8)}
        }
      ]
    }),
    /capacity|output.keys.length \* probabilities.length/
  );
  expectThrows(graph => ({probabilities: view(graph, 'float32', 3)}), /only used by/);
  expectThrows(
    graph => ({
      columns: Array.from({length: 5}, () => ({
        values: view(graph, 'float32', 10),
        statistics: ['count'] as const,
        output: {counts: view(graph, 'uint32', 4)}
      }))
    }),
    /at most 4 columns/
  );
  // Outputs must not alias inputs.
  expectThrows(graph => {
    const keys = view(graph, 'uint32', 10);
    return {
      keys,
      output: {
        keys: view(graph, 'uint32', 4),
        counts: view(graph, 'uint32', 4),
        status: {count: keys, overflow: view(graph, 'uint32', 1)}
      }
    };
  }, /must not share buffers/);
});

it('GPUGroupStatistics emits deterministic nodes for every statistic', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const view = <Format extends 'uint32' | 'float32' | 'uint32x2'>(format: Format, length: number) =>
    createTransientView(graph, `all-${serial++}`, format, length);
  const props: GPUGroupStatisticsProps = {
    id: 'stats',
    keys: view('uint32x2', 12),
    mask: view('uint32', 12),
    probabilities: view('float32', 3),
    columns: [
      {
        values: view('float32', 12),
        statistics: [
          'count',
          'sum',
          'mean',
          'minimum',
          'maximum',
          'variance',
          'standardDeviation',
          'skewness',
          'kurtosis',
          'median',
          'percentiles',
          'mode',
          'uniqueCount',
          'zScore'
        ],
        output: {
          counts: view('uint32', 5),
          sums: view('uint32x2', 5),
          sumValues: view('float32', 5),
          means: view('float32', 5),
          minimums: view('float32', 5),
          maximums: view('float32', 5),
          variances: view('float32', 5),
          standardDeviations: view('float32', 5),
          skewness: view('float32', 5),
          kurtosis: view('float32', 5),
          medians: view('float32', 5),
          quantiles: view('float32', 15),
          modes: view('float32', 5),
          uniqueCounts: view('uint32', 5),
          zScores: view('float32', 12)
        }
      },
      {
        values: view('float32', 12),
        statistics: ['mode'],
        output: {modes: view('float32', 5)}
      }
    ],
    output: {
      keys: view('uint32x2', 5),
      counts: view('uint32', 5),
      status: {
        count: view('uint32', 1),
        overflow: view('uint32', 1),
        requiredCount: view('uint32', 1)
      }
    }
  };
  const contributor = new GPUGroupStatistics(props);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  const ids = nodes.map(node => node.id);
  expect(new Set(ids).size).toBe(ids.length);
  expect(ids.every(id => id.startsWith('stats-'))).toBe(true);
  for (const step of [
    'stats-prepare',
    'stats-publish',
    'stats-c0-moments',
    'stats-c0-z-scores',
    'stats-c0-medians',
    'stats-c0-percentiles',
    'stats-c0-mode-runs',
    'stats-c0-finish-unique',
    'stats-c1-finish-modes'
  ]) {
    expect(ids, step).toContain(step);
  }
  // 64-bit keys use two key sorts per chain.
  expect(ids.filter(id => id.includes('-order-pass-1-sort')).length).toBeGreaterThan(0);
  // A second call on a second graph with the same props gives the same IDs.
  const graph2 = new GPUCommandGraph(device);
  const props2 = createProps(graph2, {id: 'stats'}, ['count', 'mean']);
  const first = new GPUGroupStatistics(props2).getCommandNodes(graph2).map(node => node.id);
  const graph3 = new GPUCommandGraph(device);
  const props3 = createProps(graph3, {id: 'stats'}, ['count', 'mean']);
  const second = new GPUGroupStatistics(props3).getCommandNodes(graph3).map(node => node.id);
  expect(second).toEqual(first);
  // Order statistics are skipped when no column asks for them.
  expect(first.some(id => id.includes('sort-value'))).toBe(false);
  device.destroy();
});

it('GPUGroupStatistics bounds moment work by rows rather than group capacity', () => {
  const device = createNullWebGPUDevice();
  try {
    for (const rowCount of [1, 257, 2 ** 20 + 2]) {
      const graph = new GPUCommandGraph(device);
      const view = <Format extends 'uint32' | 'float32'>(format: Format, length: number) =>
        createTransientView(graph, `tree-${serial++}`, format, length);
      const capacity = 8192;
      const contributor = new GPUGroupStatistics(
        createProps(graph, {
          keys: view('uint32', rowCount),
          columns: [
            {
              values: view('float32', rowCount),
              statistics: ['variance'],
              output: {variances: view('float32', capacity)}
            }
          ],
          output: {
            keys: view('uint32', capacity),
            counts: view('uint32', capacity),
            status: {count: view('uint32', 1), overflow: view('uint32', 1)}
          }
        })
      );
      const nodes = contributor.getCommandNodes(graph);
      const merges = nodes.filter(node => node.id.includes('-moment-merge-'));
      expect(merges.length).toBe(Math.ceil(Math.log2(rowCount)));
      const mergeInvocations = merges.reduce(
        (total, node) => total + (node.workload?.maximumInvocationCount ?? Infinity),
        0
      );
      expect(mergeInvocations).toBeLessThan(2 * rowCount);
      const publish = nodes.find(node => node.id.endsWith('-moments'));
      expect(publish?.workload?.maximumInvocationCount).toBe(rowCount);
      expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    }
  } finally {
    device.destroy();
  }
});

it('GPUGroupStatistics refuses row scratch above the device binding limit before adding nodes', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const rowCount = Math.floor(device.limits.maxStorageBufferBindingSize / 4) + 1;
    const props = createProps(graph);
    const contributor = new GPUGroupStatistics({
      ...props,
      keys: createTransientView(graph, 'too-many-keys', 'uint32', rowCount),
      scratchMode: 'packed',
      columns: []
    });
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      /group-statistics keys.length row scratch needs .* bytes in one binding \(limit .*\); reduce keys.length/
    );
  } finally {
    device.destroy();
  }
});

it('NAM-01 and ERG-104 resolve canonical ports without duplicate writes', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'uint32' | 'float32' | 'uint32x2'>(format: Format, length: number) =>
    createTransientView(graph, `alias-${serial++}`, format, length);
  try {
    const probabilities = view('float32', 1);
    const quantiles = view('float32', 2);
    const sumOverflow = view('uint32', 1);
    const props = {
      keys: view('uint32', 3),
      probabilities,
      scaleMode: 'per-group' as const,
      columns: [
        {
          values: view('float32', 3),
          statistics: ['percentiles', 'sum'] as const,
          output: {quantiles, sums: view('uint32x2', 2), status: {sumOverflow}}
        }
      ],
      output: {
        keys: view('uint32', 2),
        counts: view('uint32', 2),
        status: {count: view('uint32', 1), overflow: view('uint32', 1)}
      }
    };
    const producer = new GPUGroupStatistics(props);
    expect((producer.props as GPUGroupStatisticsProps).probabilities).toBe(probabilities);
    const capturedOutput = (producer.props as GPUGroupStatisticsProps).columns[0].output;
    expect(capturedOutput.quantiles).toBe(quantiles);
    expect(capturedOutput.status?.sumOverflow).toBe(sumOverflow);
    expect(capturedOutput).not.toHaveProperty('sumOverflow');
    const legacyColumn = {
      ...props.columns[0],
      output: {...props.columns[0].output, status: undefined, sumOverflow}
    };
    expect(() => new GPUGroupStatistics({...props, columns: [legacyColumn]})).toThrow(
      /sumOverflow was removed.*status\.sumOverflow/
    );
    const retiredInput = {...props, percentiles: probabilities};
    expect(() => new GPUGroupStatistics(retiredInput as GPUGroupStatisticsProps)).toThrow(
      /percentiles was removed.*probabilities/
    );
    expect(
      () =>
        new GPUGroupStatistics({
          ...props,
          columns: [
            {
              ...props.columns[0],
              output: {...props.columns[0].output, percentiles: view('float32', 2)}
            }
          ]
        })
    ).toThrow(/output\.percentiles was removed.*output\.quantiles/);
    expect(
      () => new GPUGroupStatistics({...props, probabilities: view('uint32', 1) as never})
    ).toThrow(/float32/);
    const chunkedProbabilities = new GraphVectorView({
      id: 'probability-chunks',
      name: 'probabilities',
      format: 'float32',
      length: 1,
      valueLength: 1,
      stride: 1,
      byteStride: 4,
      rowByteLength: 4,
      data: [probabilities]
    });
    expect(
      () => new GPUGroupStatistics({...props, probabilities: chunkedProbabilities as never})
    ).toThrow(/packed/);
    expect(
      () =>
        new GPUGroupStatistics({
          ...props,
          columns: [
            {
              ...props.columns[0],
              output: {
                ...props.columns[0].output,
                quantiles: new GraphVectorView({
                  id: 'quantile-chunks',
                  name: 'quantiles',
                  format: 'float32',
                  length: 2,
                  valueLength: 2,
                  stride: 1,
                  byteStride: 4,
                  rowByteLength: 4,
                  data: [quantiles]
                }) as never
              }
            }
          ]
        })
    ).toThrow(/packed/);
    // Runtime validation also catches keys supplied through untyped object spreads.
    expect(() => new GPUGroupStatistics({...props, optoin: true} as never)).toThrow(/optoin/);
    expect(() => producer.getCommandNodes(graph)).not.toThrow();
  } finally {
    device.destroy();
  }
});
