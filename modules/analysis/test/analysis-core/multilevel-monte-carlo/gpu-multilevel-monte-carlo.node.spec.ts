// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  getGPUMultilevelMonteCarloParameterValues,
  GPUMultilevelMonteCarlo,
  type GPUMultilevelMonteCarloProps
} from '../../../src/analysis-core/multilevel-monte-carlo/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  allocateSamples,
  computeMonteCarloReference,
  fitControlCoefficient,
  summarizeSamples
} from './multilevel-monte-carlo-oracle';

const MODEL_WGSL = /* wgsl */ `
fn evaluateMonteCarloModel(level: u32, key: MultilevelMonteCarloKey) -> f32 {
  let draw = counterRandomUniform(multilevelMonteCarloRandomKey(key, 0u, 0u));
  return draw + f32(level);
}
`;

function createFixture(device: ReturnType<typeof createNullWebGPUDevice>) {
  const graph = new GPUCommandGraph(device);
  const floats = (name: string, length: number) =>
    createTransientView(graph, name, 'float32', length);
  const words = (name: string, length: number) =>
    createTransientView(graph, name, 'uint32', length);
  const props = {
    levelCount: 2,
    pilotSampleCount: 65,
    maximumSampleCount: 4097,
    modelWGSL: MODEL_WGSL,
    parameters: words('parameters', 6),
    modelParameters: floats('model-parameters', 4),
    output: {
      mean: floats('mean', 2),
      variance: floats('variance', 2),
      pilotVariance: floats('pilot-variance', 2),
      sampleCount: words('sample-count', 2),
      estimate: floats('estimate', 1),
      estimatedMSE: floats('estimated-mse', 1),
      estimatedCost: floats('estimated-cost', 1),
      controlCoefficient: floats('control-coefficient', 1),
      validity: words('validity', 1),
      status: {invalidCount: words('invalid-count', 1), approximation: words('approximation', 1)}
    }
  } satisfies GPUMultilevelMonteCarloProps;
  return {graph, props, floats, words};
}

it('uses N - 1, preserves the signed control coefficient, and solves both allocation bounds', () => {
  const moments = summarizeSamples([-1, 3, 5]);
  expect(moments.mean).toBeCloseTo(7 / 3, 14);
  expect(moments.variance).toBeCloseTo(28 / 3, 14);
  expect(fitControlCoefficient([1, 2, 3], [9, 7, 5])).toBe(-2);
  expect(fitControlCoefficient([2, 2, 2], [9, 7, 5])).toBe(0);
  expect(allocateSamples([4, 1], [1, 4], 0.105, 100)).toEqual([77, 20]);
  expect(allocateSamples([36, 4], [1, 4], 0.5, 100)).toEqual([100, 29]);
  expect(allocateSamples([1, 1], [1, 10000], 0.6, 500)).toEqual([10, 2]);
  expect(allocateSamples([36, 4, 0], [1, 4, 4], 0.1, 100)).toEqual([100, 100, 2]);
  expect(allocateSamples([0, 0], [1, 4], 0.1, 100)).toEqual([2, 2]);
});

it('telescopes a deterministic hierarchy and accounts for pilot and paired evaluation costs', () => {
  const common = {
    costs: [1, 4, 9],
    pilotSampleCount: 3,
    maximumSampleCount: 10,
    targetMSE: 0.01,
    scenarioOffset: 22,
    model: (level: number) => [2, 5, 4][level]
  };
  const result = computeMonteCarloReference(common);
  expect(result).toEqual({
    mean: [2, 3, -1],
    variance: [0, 0, 0],
    pilotVariance: [0, 0, 0],
    sampleCount: [2, 2, 2],
    estimate: 4,
    estimatedMSE: 0,
    estimatedCost: 95,
    controlCoefficient: 0
  });
  const withControl = computeMonteCarloReference({
    ...common,
    costs: [1, 4],
    pilotSampleCount: 4,
    coarseMean: 2.5,
    model: (level, _scenario, path) => (level === 0 ? 2 + (path % 2) : 7 - 2 * (path % 2))
  });
  expect(withControl.estimate).toBeCloseTo(6, 14);
  expect(withControl.estimatedMSE).toBeCloseTo(0, 14);
  expect(withControl.estimatedCost).toBe(30);
});

it('packs exact uint32 addresses and checks the finite float32 parameter ranges', () => {
  const options = {
    seed: 0xffffffff,
    scenarioOffset: 17,
    targetMSE: 0.125,
    coarseMean: -2,
    costs: [1, 9]
  };
  const words = getGPUMultilevelMonteCarloParameterValues(options);
  expect(Array.from(words.slice(0, 2))).toEqual([0xffffffff, 17]);
  expect(Array.from(new Float32Array(words.buffer).slice(2))).toEqual([0.125, -2, 1, 9]);
  const withoutOptional = getGPUMultilevelMonteCarloParameterValues({
    seed: 0,
    targetMSE: 1,
    costs: [1]
  });
  expect(withoutOptional[1]).toBe(0);
  expect(new Float32Array(withoutOptional.buffer)[3]).toBeNaN();
  for (const [patch, message] of [
    [{seed: -1}, /seed must be an integer in \[0, 4294967295\]/],
    [{scenarioOffset: 0xffffffff}, /scenarioOffset must be an integer in \[0, 4294967280\]/],
    [{targetMSE: 0}, /targetMSE must be a finite number in/],
    [{targetMSE: Infinity}, /targetMSE must be a finite number in/],
    [{coarseMean: 1e100}, /coarseMean must be a finite number in/],
    [{costs: null!}, /costs must be an array with 1 to 8 model costs/],
    [{costs: []}, /costs.length must be an integer in \[1, 8\]/],
    [{costs: [1, -1]}, /costs\[1\] must be a finite number in/],
    [{costs: [1e20]}, /costs\[0\] must be a finite number in/]
  ] as const) {
    expect(() => getGPUMultilevelMonteCarloParameterValues({...options, ...patch})).toThrow(
      new RegExp(`^multilevel-monte-carlo ${message.source}`)
    );
  }
});

it('checks topology, formats, lengths, named status and writable aliasing at construction', () => {
  const device = createNullWebGPUDevice();
  try {
    const {graph, props, floats, words} = createFixture(device);
    const oneFloat = floats('one-float', 1);
    const oneWord = words('one-word', 1);
    const twoWords = words('two-words', 2);
    const twoFloats = floats('two-floats', 2);
    const withoutStorage = graph.createDataView(
      graph.importBuffer({id: 'no-storage', byteLength: 24, usage: Buffer.COPY_DST}),
      {format: 'uint32', length: 6}
    );
    const invalidProps: [Partial<GPUMultilevelMonteCarloProps>, RegExp][] = [
      [{method: 'fine' as never}, /method must be/],
      [{levelCount: 9}, /levelCount must be an integer in \[1, 8\]/],
      [
        {method: 'control-variate', levelCount: 1},
        /levelCount for control-variate must be an integer in \[2, 2\]/
      ],
      [{pilotSampleCount: 1}, /pilotSampleCount must be an integer in \[2, 262144\]/],
      [{maximumSampleCount: 262145}, /maximumSampleCount must be an integer in \[2, 262144\]/],
      [{modelWGSL: `/* ${MODEL_WGSL} */`}, /modelWGSL must define evaluateMonteCarloModel/],
      [{output: undefined!}, /output must provide the named result views/],
      [
        {output: {...props.output, status: undefined!}},
        /output.status must provide invalidCount and approximation/
      ],
      [{parameters: twoWords}, /parameters must have 6 rows/],
      [{parameters: oneFloat as never}, /parameters must be packed, uint32-aligned uint32/],
      [
        {modelParameters: oneWord as never},
        /modelParameters must be packed, uint32-aligned float32/
      ],
      [{modelParameters: floats('empty-model', 0)}, /modelParameters.length must be an integer in/],
      [{parameters: withoutStorage}, /parameters buffer usage must include Buffer.STORAGE/],
      [{output: {...props.output, validity: twoWords}}, /output.validity must have 1 rows/],
      [
        {output: {...props.output, validity: oneFloat as never}},
        /output.validity must be packed, uint32-aligned uint32/
      ],
      [
        {output: {...props.output, mean: twoFloats, variance: twoFloats}},
        /output.mean.*output.variance.*must not overlap/
      ],
      [
        {modelParameters: oneFloat, output: {...props.output, estimate: oneFloat}},
        /outputs must not share buffers with inputs.*output.estimate.*modelParameters/
      ]
    ];
    for (const field of ['mean', 'variance', 'pilotVariance'] as const) {
      invalidProps.push(
        [
          {output: {...props.output, [field]: oneFloat}},
          new RegExp(`output.${field} must have 2 rows`)
        ],
        [
          {output: {...props.output, [field]: twoWords}},
          new RegExp(`output.${field} must be packed, uint32-aligned float32`)
        ]
      );
    }
    invalidProps.push(
      [{output: {...props.output, sampleCount: oneWord}}, /output.sampleCount must have 2 rows/],
      [
        {output: {...props.output, sampleCount: twoFloats as never}},
        /output.sampleCount must be packed, uint32-aligned uint32/
      ]
    );
    for (const field of [
      'estimate',
      'estimatedMSE',
      'estimatedCost',
      'controlCoefficient'
    ] as const) {
      invalidProps.push(
        [
          {output: {...props.output, [field]: twoFloats}},
          new RegExp(`output.${field} must have 1 rows`)
        ],
        [
          {output: {...props.output, [field]: oneWord}},
          new RegExp(`output.${field} must be packed, uint32-aligned float32`)
        ]
      );
    }
    for (const field of ['invalidCount', 'approximation'] as const) {
      invalidProps.push(
        [
          {output: {...props.output, status: {...props.output.status, [field]: twoWords}}},
          new RegExp(`output.status.${field} must have 1 rows`)
        ],
        [
          {output: {...props.output, status: {...props.output.status, [field]: oneFloat}}},
          new RegExp(`output.status.${field} must be packed, uint32-aligned uint32`)
        ]
      );
    }
    const status = {...props.output.status, complete: oneWord};
    invalidProps.push([
      {output: {...props.output, status}},
      /output.status.complete has no writer/
    ]);
    for (const [patch, message] of invalidProps) {
      expect(() => new GPUMultilevelMonteCarlo({...props, ...patch})).toThrow(
        new RegExp(`^multilevel-monte-carlo ${message.source}`)
      );
    }
    const otherGraph = new GPUCommandGraph(device);
    expect(() => new GPUMultilevelMonteCarlo(props).getCommandNodes(otherGraph)).toThrow(
      'multilevel-monte-carlo views must belong to the target graph'
    );
  } finally {
    device.destroy();
  }
});

it('snapshots shapes and status bindings, and emits bounded reductions and one indirect sample pass per term', () => {
  const device = createNullWebGPUDevice();
  try {
    const {graph, props, words} = createFixture(device);
    const invalidCount = props.output.status.invalidCount;
    const runner = new GPUMultilevelMonteCarlo(props);
    props.output.status.invalidCount = words('replacement-status', 1);
    props.maximumSampleCount = 2;
    props.modelWGSL = '';
    recordWGSLKernelNodes(graph);
    const nodes = runner.getCommandNodes(graph);
    const sources = getParsedKernelSources(nodes);
    const prefix = 'multilevel-monte-carlo';
    const pilot = `${prefix}-pilot-term-1-sample`;
    const production = `${prefix}-production-term-1-sample`;
    expect(nodes).toHaveLength(17);
    expect(nodes).toHaveLength(runner.estimatedCommandNodeCount);
    expect(sources.constantsById.get(pilot)).toMatchObject({
      TERM: 1,
      PHASE: 0,
      INVOCATION_COUNT: 65
    });
    expect(sources.constantsById.get(production)).toMatchObject({
      TERM: 1,
      PHASE: 1,
      INVOCATION_COUNT: 4097
    });
    expect(sources.get(pilot)).toContain('evaluateMonteCarloModel(level - 1u, key)');
    expect(sources.get(pilot)).toContain('workgroupBarrier()');
    expect(sources.get(pilot)).not.toContain('allocation[allocationOffset]');
    const productionNode = nodes.find(node => node.id === production);
    expect(productionNode).toMatchObject({condition: {source: 'gpu', mode: 'indirect'}});
    expect(sources.constantsById.get(`${prefix}-production-term-1-fold-4096`)).toMatchObject({
      PATHS_PER_PARTIAL: 4096,
      INVOCATION_COUNT: 2
    });
    for (const {id, source} of sources.configurations) {
      expect(getStorageBindingCount(source), id).toBeLessThanOrEqual(8);
    }
    const summary = getWGSLKernelNodeRecord(graph, `${prefix}-publish-summary`);
    expect(summary?.bindings.find(binding => binding.name === 'invalidCountOutput')?.view).toBe(
      invalidCount
    );
  } finally {
    device.destroy();
  }
});

it('requires a single graph handle for disjoint writable views of the same imported buffer', () => {
  const device = createNullWebGPUDevice();
  const descriptor = {byteLength: 512, usage: Buffer.STORAGE};
  const buffer = device.createBuffer(descriptor);
  try {
    const {graph, props} = createFixture(device);
    const firstHandle = graph.importBuffer({id: 'shared-status', ...descriptor}, buffer);
    const secondHandle = graph.importBuffer({id: 'aliased-status', ...descriptor}, buffer);
    const invalidCount = graph.createDataView(firstHandle, {format: 'uint32', length: 1});
    const approximation = graph.createDataView(secondHandle, {
      format: 'uint32',
      length: 1,
      byteOffset: 256
    });
    expect(
      () =>
        new GPUMultilevelMonteCarlo({
          ...props,
          output: {...props.output, status: {invalidCount, approximation}}
        })
    ).toThrow(
      'multilevel-monte-carlo output.status.approximation and output.status.invalidCount must use one graph handle for the same writable physical buffer'
    );
  } finally {
    buffer.destroy();
    device.destroy();
  }
});

it('allows disjoint words across publication dispatches and rejects co-bound aligned ranges', () => {
  const device = createNullWebGPUDevice();
  try {
    const {graph, props, floats, words} = createFixture(device);
    const shared = floats('shared-output', 2);
    const mean = graph.createDataView(shared.buffer, {format: 'float32', length: 1});
    const estimate = graph.createDataView(shared.buffer, {
      format: 'float32',
      length: 1,
      byteOffset: Float32Array.BYTES_PER_ELEMENT
    });
    const output = {
      ...props.output,
      mean,
      estimate,
      variance: floats('one-variance', 1),
      pilotVariance: floats('one-pilot-variance', 1),
      sampleCount: words('one-sample-count', 1)
    };
    const singleLevel = {
      ...props,
      levelCount: 1,
      parameters: words('one-level-settings', 5),
      output
    };
    expect(() => graph.add(new GPUMultilevelMonteCarlo(singleLevel))).not.toThrow();
    expect(
      () =>
        new GPUMultilevelMonteCarlo({
          ...singleLevel,
          output: {...output, estimate: mean}
        })
    ).toThrow(/output\.mean.*output\.estimate.*logical byte ranges must not overlap/);
    expect(
      () =>
        new GPUMultilevelMonteCarlo({
          ...singleLevel,
          output: {...output, variance: estimate, estimate: props.output.estimate}
        })
    ).toThrow(/output\.mean.*output\.variance.*aligned binding byte ranges must not overlap/);
  } finally {
    device.destroy();
  }
});

it('declares disjoint control fitting and validation ranges within the pilot budget', () => {
  const device = createNullWebGPUDevice();
  try {
    const {graph, props, floats, words} = createFixture(device);
    const output = {
      ...props.output,
      mean: floats('control-mean', 1),
      variance: floats('control-variance', 1),
      pilotVariance: floats('control-pilot-variance', 1),
      sampleCount: words('control-sample-count', 1)
    };
    const contributor = new GPUMultilevelMonteCarlo({
      ...props,
      method: 'control-variate',
      pilotSampleCount: 131,
      output
    });
    const nodes = contributor.getCommandNodes(graph);
    const sources = getParsedKernelSources(nodes);
    const prefix = 'multilevel-monte-carlo';
    expect(nodes).toHaveLength(14);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    expect(sources.constantsById.get(`${prefix}-control-fit-term-0-sample`)).toMatchObject({
      PHASE: 0,
      FIRST_PATH: 0,
      INVOCATION_COUNT: 65
    });
    expect(sources.constantsById.get(`${prefix}-pilot-term-0-sample`)).toMatchObject({
      PHASE: 0,
      FIRST_PATH: 65,
      INVOCATION_COUNT: 66
    });
    expect(sources.constantsById.get(`${prefix}-production-term-0-sample`)).toMatchObject({
      PHASE: 1,
      FIRST_PATH: 0
    });
  } finally {
    device.destroy();
  }
});
