// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUSegregationChange,
  type GPUSegregationChangeProps
} from '../../../src/gpu-spatial-analysis/segregation-change/gpu-segregation-change';
import {getGPUSegregationChangeValueCount} from '../../../src/gpu-spatial-analysis/segregation-change/segregation-change-layout';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  BASELINE_POPULATION,
  computeBinaryDissimilarity,
  enumerateAllocations,
  FINAL_POPULATION,
  replayPersonAllocation
} from './person-allocation-oracle';

it('enumerates labelled assignments and compares inclusive and strict absolute tails', () => {
  const baseline = enumerateAllocations(BASELINE_POPULATION, 2);
  const final = enumerateAllocations(FINAL_POPULATION, 2);
  expect(baseline).toHaveLength(6);
  expect(final).toHaveLength(24);
  // The single baseline minority has one isolated slot and two mixed slots. In the final
  // table there are two segregated and four mixed choices of where to place the first group.
  const differences = baseline.flatMap(first =>
    final.map(last => computeBinaryDissimilarity(last) - computeBinaryDissimilarity(first))
  );
  const observed =
    computeBinaryDissimilarity(FINAL_POPULATION) - computeBinaryDissimilarity(BASELINE_POPULATION);
  expect(observed).toBe(0.5);
  const frequencies = [-1, -0.5, 0, 0.5].map(
    value => differences.filter(draw => draw === value).length
  );
  expect(frequencies).toEqual([32, 64, 16, 32]);
  const inclusive = differences.filter(draw => Math.abs(draw) >= Math.abs(observed)).length;
  const strict = differences.filter(draw => Math.abs(draw) > Math.abs(observed)).length;
  expect(inclusive / differences.length).toBe(8 / 9);
  expect(strict / differences.length).toBe(2 / 9);
  for (let replicate = 0; replicate < 24; replicate++) {
    expect(baseline).toContainEqual(
      replayPersonAllocation(BASELINE_POPULATION, 2, 913, replicate, 0)
    );
    expect(final).toContainEqual(replayPersonAllocation(FINAL_POPULATION, 2, 913, replicate, 1));
  }
});

function createFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let ordinal = 0;
  const view = <Format extends 'float32' | 'float32x4' | 'uint32'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `person-allocation-fixture-${ordinal++}`, format, length);
  const valueCount = getGPUSegregationChangeValueCount('global', 2, 2);
  const population = view('float32', 4);
  const options = {model: 'person-allocation', seed: 913, replicates: 2} as const;
  const allocation = {
    seed: view('uint32', 1),
    drawCount: view('uint32', 1),
    marginIssues: view('uint32', 2),
    validity: view('uint32', 4)
  };
  const inference = {
    distribution: view('float32', 2 * valueCount),
    pValue: view('float32', valueCount),
    validCount: view('uint32', valueCount),
    extremeCount: view('uint32', valueCount),
    personAllocation: allocation
  };
  const props: GPUSegregationChangeProps = {
    id: 'person-null',
    groupCount: 2,
    supportId: 'two-units',
    counterfactualMethod: 'supplied',
    populations: [population, population, population, population],
    randomization: options,
    output: {
      indices: view('float32', 4 * valueCount),
      validity: view('uint32', 4 * valueCount),
      decomposition: view('float32x4', valueCount),
      status: {complete: view('uint32', 1)},
      randomization: inference
    }
  };
  return {device, graph, view, props, options, inference, allocation};
}

it('requires the allocation diagnostics and their packed, distinct caller destinations', () => {
  const {device, graph, view, props, options, inference, allocation} = createFixture();
  const allocationPath = 'output.randomization.personAllocation';
  const withAllocation = (personAllocation: unknown) => ({
    output: {...props.output, randomization: {...inference, personAllocation}}
  });
  const mismatchedLayout = graph.createDataView(allocation.seed.buffer, {
    format: 'float32',
    length: 1
  });
  const largerPopulation = view('float32', 2 * 1025);
  try {
    const refusals: [object, string][] = [
      [withAllocation(undefined), `${allocationPath} must be supplied exactly`],
      [withAllocation(null), `${allocationPath} must be supplied exactly`],
      [
        {randomization: {...options, model: 'pooled-row-permutation'}},
        `${allocationPath} must be supplied exactly`
      ],
      [
        {randomization: {...options, swaps: view('uint32', 4)}},
        'randomization.swaps requires the paired-support-label-exchange model'
      ],
      [
        {randomization: {...options, seed: undefined}},
        'randomization.seed is required when swaps are absent'
      ],
      [
        {populations: Array(4).fill(largerPopulation)},
        'unitCount for randomization.model person-allocation must be at most 1024'
      ],
      [
        withAllocation({...allocation, seed: mismatchedLayout}),
        `${allocationPath}.seed must be packed`
      ],
      [
        withAllocation({...allocation, drawCount: view('uint32', 2)}),
        `${allocationPath}.drawCount must have 1 rows`
      ],
      [
        withAllocation({...allocation, marginIssues: view('uint32', 1)}),
        `${allocationPath}.marginIssues must have 2 rows`
      ],
      [
        withAllocation({...allocation, validity: view('uint32', 3)}),
        `${allocationPath}.validity must have 4 rows`
      ],
      [
        withAllocation({...allocation, overflow: view('uint32', 1)}),
        `${allocationPath}.overflow has no writer`
      ],
      [
        {randomization: {...options, seed: allocation.seed}},
        'outputs must not share buffers with inputs'
      ],
      [
        withAllocation({...allocation, drawCount: allocation.seed}),
        'logical byte ranges must not overlap'
      ]
    ];
    for (const [override, reason] of refusals) {
      expect(() => Reflect.construct(GPUSegregationChange, [{...props, ...override}])).toThrow(
        new RegExp(`^person-null .*${reason.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}`)
      );
    }
  } finally {
    device.destroy();
  }
});

it('snapshots report views, prepares margins once and bounds the counter-addressed draws', () => {
  const {device, graph, props, options, allocation, view} = createFixture();
  try {
    const mutableOptions = {...options, replicates: 2};
    const change = new GPUSegregationChange({...props, randomization: mutableOptions});
    mutableOptions.replicates = 10;
    const originalValidity = allocation.validity;
    allocation.validity = view('uint32', 20);
    expect(change.props.output.randomization?.personAllocation?.validity).toBe(originalValidity);
    const nodes = change.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(change.estimatedCommandNodeCount);
    const kernels = getGPUCommandNodeKernelSources(nodes);
    const prepare = kernels.filter(kernel => kernel.source.includes('fn getObservedCountBits'));
    expect(prepare).toHaveLength(1);
    expect(prepare[0].constants['REPLICATES']).toBe(2);
    expect(prepare[0].source).toContain('baseline: array<u32>');
    expect(prepare[0].source).toContain('finalPopulation: array<u32>');
    expect(prepare[0].source).toMatch(/magnitude < 0x00800000u[\s\S]*bitcast<f32>\(observedBits\)/);
    const draws = kernels.filter(kernel => kernel.source.includes('fn getUniformTicket'));
    expect(draws.map(kernel => kernel.constants['REPLICATE'])).toEqual([0, 1]);
    for (const {source} of draws) {
      expect(source).toContain(
        'getPersonAllocationWord(seedWord, endpoint, slot, REPLICATE, attempt)'
      );
      expect(source).toContain('word >= rejectBelow');
      expect(source).toContain('remainingGroups[group] -= 1u');
    }
  } finally {
    device.destroy();
  }
});

it('rejects separate graph imports whose input and report seeds share a native handle', () => {
  const {device, graph, props, options, inference, allocation} = createFixture();
  const descriptor = {byteLength: 4, usage: Buffer.STORAGE};
  const inputBuffer = device.createBuffer(descriptor);
  const outputBuffer = device.createBuffer(descriptor);
  try {
    const nativeHandle = {};
    Object.defineProperty(inputBuffer, 'handle', {value: nativeHandle, writable: true});
    Object.defineProperty(outputBuffer, 'handle', {value: nativeHandle, writable: true});
    const seed = importGraphBuffer(graph, 'live-seed', inputBuffer, 'uint32', 1);
    const usedSeed = importGraphBuffer(graph, 'used-seed', outputBuffer, 'uint32', 1);
    expect(
      () =>
        new GPUSegregationChange({
          ...props,
          randomization: {...options, seed},
          output: {
            ...props.output,
            randomization: {...inference, personAllocation: {...allocation, seed: usedSeed}}
          }
        })
    ).toThrow(
      /^person-null outputs must not share buffers with inputs: output\.randomization\.personAllocation\.seed conflicts with randomization\.seed$/
    );
  } finally {
    outputBuffer.destroy();
    inputBuffer.destroy();
    device.destroy();
  }
});
