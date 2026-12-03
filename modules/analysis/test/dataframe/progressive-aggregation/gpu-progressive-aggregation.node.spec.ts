// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ComputePipeline} from '@luma.gl/core';
import {addGPUCommandNodes, createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {WgslExec, WgslParser} from 'wgsl_reflect';
import {
  GPUProgressiveAggregation,
  getGPUProgressiveAggregationBatchParameterValues,
  getGPUProgressiveAggregationParameterValues,
  type GPUProgressiveAggregationOutput,
  type GPUProgressiveAggregationProps,
  type GPUProgressiveAggregationSettings,
  type GPUProgressiveAggregationState
} from '../../../src/dataframe-analysis/progressive-aggregation/index';
import {
  createNullWebGPUDevice,
  getStorageBindingCount,
  getWorkgroupMemoryBytes,
  recordComputePipelines
} from '../../utils/gpu-contributor-test-utils';
import {
  computePrefixReference,
  POPULATION,
  shuffledRows,
  type PopulationRow
} from './progressive-aggregation-oracle';

const SETTINGS: GPUProgressiveAggregationSettings = {
  valueRange: [-4, 4],
  confidence: 0.95,
  binCount: 2
};

function createTestProps(graph: GPUCommandGraph, rowCount = 4): GPUProgressiveAggregationProps {
  let sequence = 0;
  const integers = (length: number) =>
    createTransientView(graph, `integer-${sequence++}`, 'uint32', length);
  const floats = (length: number) =>
    createTransientView(graph, `float-${sequence++}`, 'float32', length);
  return {
    id: 'sample',
    populationRowCount: 8,
    rowOrder: 'uniform-random',
    rowOffset: integers(1),
    groupCount: 4,
    binCount: 2,
    keys: integers(rowCount),
    values: floats(rowCount),
    parameters: integers(4),
    state: {
      progress: integers(2),
      count: integers(4),
      fixedPointSum: integers(32),
      histogram: integers(8)
    },
    output: {
      rowCount: integers(1),
      coverage: floats(1),
      count: floats(4),
      sum: floats(4),
      mean: floats(4),
      validity: integers(4),
      countErrorBound: floats(4),
      sumErrorBound: floats(4),
      meanErrorBound: floats(4),
      histogram: floats(8),
      histogramErrorBound: floats(8),
      status: {complete: integers(1), approximation: integers(1), invalidCount: integers(1)}
    }
  };
}

it.each([
  [
    'populationRowCount',
    2 ** 24 + 1,
    /sample populationRowCount must be an integer in \[0, 16777216\]/
  ],
  ['groupCount', 0, /sample groupCount must be an integer in \[1, 1048576\]/],
  ['binCount', 257, /sample binCount must be an integer in \[1, 256\]/],
  ['populationRowCount', 3, /sample keys.length must be an integer in \[0, 3\]/]
] as const)('validates %s = %i at construction', (name, value, message) => {
  const device = createNullWebGPUDevice();
  try {
    const props = createTestProps(new GPUCommandGraph(device));
    expect(() => new GPUProgressiveAggregation({...props, [name]: value})).toThrow(message);
    expect(
      () => new GPUProgressiveAggregation({...props, groupCount: 2 ** 20, binCount: 5})
    ).toThrow(/sample groupCount \* binCount must be an integer in \[1, 4194304\]/);
  } finally {
    device.destroy();
  }
});

it('refuses missing, wrong format, strided, aliased and incorrectly sized ports', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createTestProps(graph);
    const {keys, values, state, output} = props;
    expect(
      () =>
        new GPUProgressiveAggregation({
          ...props,
          rowOrder: undefined as unknown as typeof props.rowOrder
        })
    ).toThrow("sample rowOrder must be 'uniform-random'");
    expect(
      () => new GPUProgressiveAggregation({...props, state: undefined as unknown as typeof state})
    ).toThrow('sample state must be a map of packed views');
    expect(
      () => new GPUProgressiveAggregation({...props, output: undefined as unknown as typeof output})
    ).toThrow('sample output must be a map of packed views');
    expect(
      () =>
        new GPUProgressiveAggregation({
          ...props,
          output: {...output, status: undefined as unknown as typeof output.status}
        })
    ).toThrow('sample output.status must be a map of one-row uint32 views');
    const short = createTransientView(graph, 'short', 'float32', 1);
    const shortInteger = createTransientView(graph, 'short-integer', 'uint32', 1);
    const wide = createTransientView(graph, 'wide', 'float32', 8);
    const strided = graph.createDataView(wide.buffer, {
      format: 'float32',
      length: 4,
      byteStride: 8
    });
    expect(
      () => new GPUProgressiveAggregation({...props, keys: undefined as unknown as typeof keys})
    ).toThrow(/sample keys must be one packed view/);
    expect(
      () => new GPUProgressiveAggregation({...props, values: keys as unknown as typeof values})
    ).toThrow(/sample values must be packed/);
    expect(() => new GPUProgressiveAggregation({...props, values: strided})).toThrow(
      /sample values must be packed/
    );
    expect(() => new GPUProgressiveAggregation({...props, values: short})).toThrow(
      /sample values must have 4 rows/
    );
    expect(() => new GPUProgressiveAggregation({...props, parameters: shortInteger})).toThrow(
      /sample parameters must have 4 rows/
    );
    expect(() => new GPUProgressiveAggregation({...props, rowOffset: keys})).toThrow(
      /sample rowOffset must have 1 rows/
    );
    for (const [name, expected] of Object.entries({
      progress: 2,
      count: 4,
      fixedPointSum: 32,
      histogram: 8
    })) {
      expect(
        () => new GPUProgressiveAggregation({...props, state: {...state, [name]: shortInteger}})
      ).toThrow(new RegExp(`sample state\\.${name} must have ${expected} rows`));
    }
    for (const [name, expected] of Object.entries({
      rowCount: 1,
      coverage: 1,
      count: 4,
      sum: 4,
      mean: 4,
      validity: 4,
      countErrorBound: 4,
      sumErrorBound: 4,
      meanErrorBound: 4,
      histogram: 8,
      histogramErrorBound: 8
    })) {
      const current = output[name as Exclude<keyof GPUProgressiveAggregationOutput, 'status'>];
      const wrongLength = createTransientView(graph, `bad-${name}`, current.format, 0);
      expect(
        () => new GPUProgressiveAggregation({...props, output: {...output, [name]: wrongLength}})
      ).toThrow(new RegExp(`sample output\\.${name} must have ${expected} rows`));
    }
    for (const field of ['complete', 'approximation', 'invalidCount'] as const) {
      expect(
        () =>
          new GPUProgressiveAggregation({
            ...props,
            output: {...output, status: {...output.status, [field]: keys}}
          })
      ).toThrow(new RegExp(`sample output\\.status\\.${field} must have 1 rows`));
    }
    const overflow = shortInteger;
    const unsupportedStatus = {...output.status, overflow};
    expect(
      () =>
        new GPUProgressiveAggregation({...props, output: {...output, status: unsupportedStatus}})
    ).toThrow(/sample output.status.overflow has no writer/);
    expect(() => new GPUProgressiveAggregation({...props, state: {...state, count: keys}})).toThrow(
      /sample outputs must not share buffers with inputs: state.count conflicts with keys/
    );
    expect(
      () => new GPUProgressiveAggregation({...props, output: {...output, mean: output.sum}})
    ).toThrow(/sample .*output\.(sum|mean)/);
  } finally {
    device.destroy();
  }
});

it('packs rounded bin edges and refuses invalid bounds, confidence and collapsed bins', () => {
  const pack = getGPUProgressiveAggregationParameterValues;
  const parameters = pack(SETTINGS);
  const decodeEdges = (words: Uint32Array) => {
    const bits = words.slice(1).map(key => (key >>> 31 === 0 ? ~key : key ^ 0x80000000));
    return Array.from(new Float32Array(bits.buffer));
  };
  expect(decodeEdges(parameters)).toEqual([-4, 0, 4]);
  expect(new Float32Array(parameters.buffer)[0]).toBeCloseTo(Math.log(40) / 2, 6);
  expect(decodeEdges(pack({...SETTINGS, valueRange: [0, 0], binCount: 1}))).toEqual([0, 0]);
  expect(decodeEdges(pack({...SETTINGS, valueRange: [-1, 48], binCount: 49}))).toEqual(
    Array.from({length: 50}, (_, index) => index - 1)
  );
  expect(decodeEdges(pack({...SETTINGS, valueRange: [0, 2 ** -148], binCount: 2}))).toEqual([
    0,
    2 ** -149,
    2 ** -148
  ]);
  const message = 'getGPUProgressiveAggregationParameterValues';
  for (const confidence of [0, 1, Number.NaN]) {
    expect(() => pack({...SETTINGS, confidence})).toThrow(
      `${message} confidence must be strictly between 0 and 1`
    );
  }
  expect(() =>
    pack({...SETTINGS, valueRange: [0] as unknown as readonly [number, number]})
  ).toThrow(`${message} valueRange must have two endpoints`);
  expect(() => pack({...SETTINGS, valueRange: [Number.NEGATIVE_INFINITY, 4]})).toThrow(
    `${message} valueRange[0] must be a finite number`
  );
  expect(() => pack({...SETTINGS, valueRange: [0, 2 ** 65]})).toThrow(
    `${message} valueRange[1] must be a finite number`
  );
  expect(() => pack({...SETTINGS, valueRange: [1, 1 + 2 ** -25]})).toThrow(
    `${message} valueRange endpoints must increase in float32`
  );
  expect(() => pack({...SETTINGS, valueRange: [1, 1 + 2 ** -23]})).toThrow(
    `${message} valueRange and binCount must produce distinct float32 edges`
  );
  expect(() => pack({...SETTINGS, binCount: 0})).toThrow(
    `${message} binCount must be an integer in [1, 256]`
  );
});

it.each([
  0, 4
])('declares bounded passes for a %i-row batch and snapshots props and port maps', rowCount => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createTestProps(graph, rowCount);
    const originalStatus = props.output.status;
    const contributor = new GPUProgressiveAggregation(props);
    props.rowOffset = props.state.count;
    props.output.status = {...originalStatus, complete: props.state.count};
    props.state = {progress: props.state.count} as GPUProgressiveAggregationState;
    const nodes = contributor.getCommandNodes(graph);
    const pipelines = recordComputePipelines(nodes);
    expect(nodes.length).toBe(contributor.estimatedCommandNodeCount);
    expect(pipelines).toHaveLength(rowCount > 0 ? 10 : 4);
    for (const pipeline of pipelines) {
      expect(getStorageBindingCount(pipeline.source)).toBeLessThanOrEqual(8);
      expect(getWorkgroupMemoryBytes(pipeline.source, pipeline.constants)).toBeLessThanOrEqual(
        16384
      );
    }
    const progress = pipelines.find(pipeline => pipeline.id === 'sample-progress');
    expect(progress?.constants).not.toHaveProperty('ROW_OFFSET');
    expect(progress?.constants).toMatchObject(
      rowCount > 0
        ? {MAXIMUM_ROW_OFFSET: 8 - rowCount, BATCH_ROW_COUNT: rowCount}
        : {POPULATION_ROW_COUNT: 8}
    );
    expect(progress?.source.includes('batchOffset[batchOffsetOffset]')).toBe(rowCount > 0);
    const classify = pipelines.find(pipeline => pipeline.id === 'sample-classify');
    if (rowCount > 0) {
      expect(classify?.source).toContain('upperBoundHistogramEdges(2u, BIN_COUNT + 1u');
      expect(classify?.source).toContain(
        'if (!isNextBatch(atomicLoad(&progress[progressOffset])))'
      );
      expect(classify?.constants).not.toHaveProperty('ROW_OFFSET');
      expect(pipelines.map(pipeline => pipeline.id)).toContain('sample-histogram-clear');
    } else {
      expect(classify).toBeUndefined();
    }
    addGPUCommandNodes(graph, nodes);
    Object.defineProperty(device, 'props', {
      value: {...device.props, _cacheShaders: false, _cachePipelines: false}
    });
    const pipelineStub = vi
      .spyOn(device, 'createComputePipeline')
      .mockImplementation(({id}) => ({id, destroy() {}}) as ComputePipeline);
    try {
      const compiled = graph.compile();
      try {
        const ordered = compiled.preflight.nodes.map(node => node.id);
        expect(ordered.indexOf('sample-progress')).toBeLessThan(
          ordered.indexOf('sample-group-estimates')
        );
        if (rowCount > 0) {
          expect(ordered.indexOf('sample-classify')).toBeLessThan(
            ordered.indexOf('sample-progress')
          );
          expect(ordered.indexOf('sample-merge')).toBeLessThan(
            ordered.indexOf('sample-group-estimates')
          );
          expect(ordered.indexOf('sample-merge')).toBeLessThan(
            ordered.indexOf('sample-histogram-estimates')
          );
        }
      } finally {
        compiled.destroy();
      }
    } finally {
      pipelineStub.mockRestore();
    }
  } finally {
    device.destroy();
  }
});

it('refuses views imported from the wrong graph before declaring work', () => {
  const device = createNullWebGPUDevice();
  try {
    const contributor = new GPUProgressiveAggregation(createTestProps(new GPUCommandGraph(device)));
    expect(() => contributor.getCommandNodes(new GPUCommandGraph(device))).toThrow(
      'sample views must belong to the target graph'
    );
  } finally {
    device.destroy();
  }
});

it('checks the declared length and extent of the batch offset before packing', () => {
  const pack = getGPUProgressiveAggregationBatchParameterValues;
  const prefix = 'getGPUProgressiveAggregationBatchParameterValues';
  expect(pack(4, 4, 8)).toEqual(Uint32Array.of(4));
  expect(pack(8, 0, 8)).toEqual(Uint32Array.of(8));
  expect(() => pack(0, 0, -1)).toThrow(
    `${prefix} populationRowCount must be an integer in [0, 16777216]`
  );
  expect(() => pack(0, 9, 8)).toThrow(`${prefix} batchRowCount must be an integer in [0, 8]`);
  for (const offset of [-1, 5, 1.5]) {
    expect(() => pack(offset, 4, 8)).toThrow(`${prefix} rowOffset must be an integer in [0, 4]`);
  }
});

it('skips backing-word binding checks for empty inputs while retaining their graph membership check', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createTestProps(graph, 0);
    const storageWords = [
      createTransientView(graph, 'tail-key-word', 'uint32', 1),
      createTransientView(graph, 'tail-value-word', 'float32', 1)
    ] as const;
    props.keys = graph.createDataView(storageWords[0].buffer, {
      format: 'uint32',
      length: 0,
      byteOffset: 4
    });
    props.values = graph.createDataView(storageWords[1].buffer, {
      format: 'float32',
      length: 0,
      byteOffset: 4
    });
    expect(new GPUProgressiveAggregation(props).getCommandNodes(graph)).toHaveLength(4);
    const foreign = createTransientView(new GPUCommandGraph(device), 'foreign-tail', 'float32', 0);
    expect(() =>
      new GPUProgressiveAggregation({...props, values: foreign}).getCommandNodes(graph)
    ).toThrow('sample views must belong to the target graph');
  } finally {
    device.destroy();
  }
});

it('rounds exact rational fixture sums and means once, including ties and subnormals', () => {
  const rows: PopulationRow[] = [
    [0, 1],
    [0, 2 ** -24],
    [0, 2 ** -54]
  ];
  const result = computePrefixReference(rows, rows.length, 1, [0, 1], SETTINGS.confidence);
  expect(result.sum).toEqual([1 + 2 ** -23]);
  expect(computePrefixReference(rows.slice(0, 2), 2, 1, [0, 1], SETTINGS.confidence).sum).toEqual([
    1
  ]);
  const terms: PopulationRow[] = [
    [0, 1],
    [0, 1],
    [0, 9 * 2 ** -24]
  ];
  expect(computePrefixReference(terms, 3, 1, [0, 1], SETTINGS.confidence).mean).toEqual([
    0.6666668653488159
  ]);
  const smallest = 2 ** -149;
  const subnormals: PopulationRow[] = [
    [0, -smallest],
    [0, -2 * smallest]
  ];
  expect(
    computePrefixReference(subnormals, 2, 1, [-2 * smallest, 0], SETTINGS.confidence).mean
  ).toEqual([-2 * smallest]);
});

it('publishes the once-rounded scaled sum and marks unseen means unavailable in the generated WGSL', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const contributor = new GPUProgressiveAggregation({
      ...createTestProps(graph, 2),
      populationRowCount: 3
    });
    const pipeline = recordComputePipelines(contributor.getCommandNodes(graph)).find(
      ({id}) => id === 'sample-group-estimates'
    );
    if (!pipeline) throw new Error('Expected the group estimates kernel');

    // Group 0 observed 1 and 1 + 2^-23. Encode their sum in the state's units of 2^-149.
    const observedSum = (1n << 150n) + (1n << 126n);
    const sumWords = new Uint32Array(32);
    for (let word = 0; word < 8; word++) {
      sumWords[word] = Number((observedSum >> BigInt(32 * word)) & 0xffffffffn);
    }
    const sum = new Float32Array(4);
    const mean = new Float32Array(4);
    const validity = new Uint32Array(4);
    new WgslExec(new WgslParser().parse(pipeline.source)).dispatchWorkgroups(
      pipeline.entryPoint,
      1,
      {
        0: {
          0: Uint32Array.of(2, 0),
          1: Uint32Array.of(2, 0, 0, 0),
          2: sumWords,
          3: new Float32Array(4),
          4: sum,
          5: mean,
          6: validity
        }
      },
      {constants: pipeline.constants}
    );
    expect(Array.from(sum)).toEqual([3 + 2 ** -22, 0, 0, 0]);
    expect(Array.from(mean)).toEqual([1, NaN, NaN, NaN]);
    expect(Array.from(validity)).toEqual([1, 0, 0, 0]);
  } finally {
    device.destroy();
  }
});

it('preflights binding limits with actionable device errors', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const contributor = new GPUProgressiveAggregation(createTestProps(graph));
    Object.assign(device.limits, {maxStorageBuffersPerShaderStage: 7});
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      'sample storage buffers per shader stage must be at most 7'
    );
    Object.assign(device.limits, {
      maxStorageBuffersPerShaderStage: 8,
      maxStorageBufferBindingSize: 8
    });
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      'sample keys chunk 0 needs 16 bytes in one binding (limit 8)'
    );
  } finally {
    device.destroy();
  }
});

it('reference distinguishes extrapolated group totals from sample totals and tests empty groups and exact endpoints', () => {
  const partial = computePrefixReference(POPULATION, 4, 4, [-4, 0, 4], SETTINGS.confidence);
  expect(partial.count).toEqual([6, 2, 0, 0]);
  expect(partial.sum).toEqual([-12, 8, 0, 0]);
  expect(partial.mean).toEqual([-2, 4, NaN, NaN]);
  expect(partial.histogram).toEqual([4, 2, 0, 2, 0, 0, 0, 0]);
  expect(partial.validity).toEqual([1, 1, 0, 0]);
  const complete = computePrefixReference(POPULATION, 8, 4, [-4, 0, 4], SETTINGS.confidence);
  expect(complete.count).toEqual([4, 2, 2, 0]);
  expect(complete.sum).toEqual([-2, 6, 0, 0]);
  expect(complete.mean).toEqual([-0.5, 3, 0, NaN]);
  expect(complete.histogram).toEqual([2, 2, 0, 2, 1, 1, 0, 0]);
  expect(complete.countErrorBound).toEqual([0, 0, 0, 0]);
  expect(complete.sumErrorBound).toEqual([0, 0, 0, 0]);
  expect(complete.meanErrorBound).toEqual([0, 0, 0, 0]);
  expect(complete.histogramErrorBound).toEqual(new Array<number>(8).fill(0));
});

it('checks the CPU reference over 512 seeded permutations with finite-population tightening', () => {
  const population: PopulationRow[] = Array.from({length: 512}, (_, index) => [
    index < 300 ? 0 : index < 480 ? 1 : 2,
    index < 300 ? ((index * 11) % 17) - 8 : ((index * 13) % 12) - 3
  ]);
  const edges = [-8, -4, 0, 4, 8];
  const checkpoints = [0, 48, 128, 256, 384, 496, 512];
  const truth = computePrefixReference(
    population,
    population.length,
    4,
    edges,
    SETTINGS.confidence
  );
  const estimateNames = ['count', 'sum', 'mean', 'histogram'] as const;
  let coveredPermutations = 0;
  for (let seed = 1; seed <= 512; seed++) {
    const order = shuffledRows(population, Math.imul(seed, 0x9e3779b9));
    let allCovered = true;
    let previous = computePrefixReference(order, 0, 4, edges, SETTINGS.confidence);
    for (const prefixCount of checkpoints.slice(1)) {
      const estimate = computePrefixReference(order, prefixCount, 4, edges, SETTINGS.confidence);
      for (const name of estimateNames) {
        const radius = estimate[`${name}ErrorBound`];
        const priorRadius = previous[`${name}ErrorBound`];
        for (let index = 0; index < radius.length; index++) {
          if (radius[index] > priorRadius[index])
            throw new Error(`nonmonotonic ${name} at seed ${seed}`);
          if (name === 'mean' && !estimate.validity[index]) continue;
          if (!(Math.abs(estimate[name][index] - truth[name][index]) <= radius[index]))
            allCovered = false;
        }
      }
      if (prefixCount === 256) expect(estimate.countErrorBound[0]).toBeLessThan(128);
      previous = estimate;
    }
    if (allCovered) coveredPermutations++;
  }
  expect(coveredPermutations / 512).toBeGreaterThanOrEqual(SETTINGS.confidence);
});
