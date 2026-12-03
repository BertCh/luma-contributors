// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUSegregationChange,
  getGPUSegregationChangeValueCount,
  type GPUSegregationChangeProps
} from '../../../src/gpu-spatial-analysis/segregation-change/index';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  BINARY_DISSIMILARITY_COLUMN,
  BINARY_POPULATIONS,
  computeSegregationChangeReference,
  getPairedOrder,
  getPooledOrders,
  PAIRED_SWAPS
} from './segregation-change-reference';

function makeFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let ordinal = 0;
  const view = <Format extends 'float32' | 'float32x4' | 'uint32'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `fixture-${ordinal++}`, format, length);
  const valueCount = getGPUSegregationChangeValueCount('global', 3, 2);
  const populations = [
    view('float32', 6),
    view('float32', 6),
    view('float32', 6),
    view('float32', 6)
  ] as const;
  const props: GPUSegregationChangeProps = {
    populations,
    groupCount: 2,
    supportId: 'three-units',
    counterfactualMethod: 'four-explicit-tables',
    randomization: {model: 'paired-support-label-exchange', replicates: 2, seed: 0},
    output: {
      indices: view('float32', 4 * valueCount),
      validity: view('uint32', 4 * valueCount),
      decomposition: view('float32x4', valueCount),
      status: {complete: view('uint32', 1), approximation: view('uint32', 1)},
      randomization: {
        distribution: view('float32', 2 * valueCount),
        pValue: view('float32', valueCount),
        validCount: view('uint32', valueCount),
        extremeCount: view('uint32', valueCount)
      }
    }
  };
  return {device, graph, view, valueCount, props};
}

it('refuses invalid limits, layouts, option combinations, status destinations and aliases', () => {
  const {device, graph, view, valueCount, props} = makeFixture();
  const {populations, output, randomization} = props;
  try {
    const weights = {
      offsets: view('uint32', 4),
      neighbors: view('uint32', 1),
      weights: view('float32', 1)
    };
    const packedOutputs = view('uint32', 8 * valueCount);
    const packedIndices = graph.createDataView(packedOutputs.buffer, {
      format: 'float32',
      length: 4 * valueCount
    });
    const packedValidity = graph.createDataView(packedOutputs.buffer, {
      format: 'uint32',
      length: 4 * valueCount,
      byteOffset: 4 * Float32Array.BYTES_PER_ELEMENT * valueCount
    });
    const aliasedParameters = graph.createDataView(output.indices.buffer, {
      format: 'float32',
      length: 2
    });
    const cases: [object, string][] = [
      [{groupCount: 17}, 'groupCount must be an integer in [2, 16]'],
      [{scope: 'unknown'}, 'scope must be global'],
      [{spatialForm: 'unknown'}, 'spatialForm must be environment or smoothed-population'],
      [{supportId: ' '}, 'supportId must be a nonempty string'],
      [{counterfactualMethod: ''}, 'counterfactualMethod must be a nonempty string'],
      [{selfWeight: Infinity}, 'selfWeight must round to a finite nonnegative float32'],
      [
        {atkinsonInequalityAversion: 1},
        'atkinsonInequalityAversion must round to a float32 in (0, 1)'
      ],
      [{parameters: view('float32', 1)}, 'parameters must have 2 rows'],
      [{populations: []}, 'populations must have four entries'],
      [
        {populations: [view('uint32', 6), ...populations.slice(1)]},
        'populations[0] must be packed'
      ],
      [
        {populations: [view('float32', 3), ...populations.slice(1)]},
        'populations[0].length / groupCount must be an integer in [1, 65536]'
      ],
      [
        {populations: [view('float32', 131074), ...populations.slice(1)]},
        'populations[0].length / groupCount must be an integer in [1, 65536]'
      ],
      [
        {populations: [...populations.slice(0, 3), view('float32', 3)]},
        'populations[3] must have 6 rows'
      ],
      [{scales: false}, 'scales must be an array'],
      [{scales: []}, 'scales.length must be an integer in [1, 16]'],
      [{scales: [false]}, 'scales[0] must be CSR weights or null'],
      [{scales: [{...weights, offsets: view('uint32', 3)}]}, 'scales[0] must have exactly 3 rows'],
      [
        {scales: [{...weights, status: {complete: view('uint32', 1)}}]},
        'scales[0].status.complete is unsupported'
      ],
      [{randomization: null}, 'randomization must be an options object'],
      [
        {randomization: {...randomization, replicates: 129}},
        'randomization.replicates must be an integer in [1, 128]'
      ],
      [
        {randomization: {...randomization, model: 'unknown'}},
        'randomization.model must be paired-support-label-exchange or pooled-row-permutation'
      ],
      [
        {
          randomization: {
            ...randomization,
            model: 'pooled-row-permutation',
            swaps: view('uint32', 6)
          }
        },
        'randomization.swaps requires the paired-support-label-exchange model'
      ],
      [
        {randomization: {...randomization, swaps: view('uint32', 6)}},
        'randomization.swaps and randomization.seed are mutually exclusive'
      ],
      [
        {randomization: {...randomization, seed: undefined}},
        'randomization.seed is required when swaps are absent'
      ],
      [
        {randomization: {...randomization, seed: -1}},
        'randomization.seed must be an integer in [0, 4294967295]'
      ],
      [
        {randomization: {...randomization, seed: view('uint32', 2)}},
        'randomization.seed must have 1 rows'
      ],
      [
        {randomization: {...randomization, seed: undefined, swaps: view('uint32', 5)}},
        'randomization.swaps must have 6 rows'
      ],
      [
        {
          randomization: {...randomization, replicates: 128},
          scales: Array.from({length: 16}, () => null)
        },
        'estimated command node count'
      ],
      [{output: null}, 'output must contain caller-owned result views'],
      [{output: {...output, status: null}}, 'output.status must contain complete'],
      [
        {output: {...output, status: {...output.status, overflow: view('uint32', 1)}}},
        'output.status.overflow has no writer'
      ],
      [
        {output: {...output, randomization: undefined}},
        'output.randomization must be supplied exactly when randomization is supplied'
      ],
      [
        {randomization: undefined},
        'output.randomization must be supplied exactly when randomization is supplied'
      ],
      [
        {output: {...output, indices: view('float32', 1)}},
        `output.indices must have ${4 * valueCount} rows`
      ],
      [
        {output: {...output, validity: view('float32', 4 * valueCount)}},
        'output.validity must be packed'
      ],
      [
        {output: {...output, decomposition: view('float32', valueCount)}},
        'output.decomposition must be packed'
      ],
      [
        {output: {...output, status: {...output.status, complete: view('uint32', 2)}}},
        'output.status.complete must have 1 rows'
      ],
      [
        {output: {...output, status: {...output.status, approximation: view('uint32', 2)}}},
        'output.status.approximation must have 1 rows'
      ],
      [
        {
          output: {
            ...output,
            randomization: {...output.randomization, distribution: view('float32', valueCount)}
          }
        },
        'output.randomization.distribution must have 26 rows'
      ],
      [
        {
          output: {
            ...output,
            randomization: {...output.randomization, pValue: view('uint32', valueCount)}
          }
        },
        'output.randomization.pValue must be packed'
      ],
      [
        {
          output: {
            ...output,
            randomization: {...output.randomization, validCount: view('uint32', 1)}
          }
        },
        'output.randomization.validCount must have 13 rows'
      ],
      [
        {
          output: {
            ...output,
            randomization: {...output.randomization, extremeCount: view('uint32', 1)}
          }
        },
        'output.randomization.extremeCount must have 13 rows'
      ],
      [{parameters: aliasedParameters}, 'output.indices conflicts with parameters'],
      [
        {
          output: {
            ...output,
            status: {complete: output.status.complete, approximation: output.status.complete}
          }
        },
        'logical byte ranges must not overlap'
      ],
      [
        {output: {...output, indices: packedIndices, validity: packedValidity}},
        'aligned binding byte ranges must not overlap'
      ]
    ];
    for (const [overrides, message] of cases) {
      expect(() => Reflect.construct(GPUSegregationChange, [{...props, ...overrides}])).toThrow(
        new RegExp(`^GPUSegregationChange .*${message.replace(/[.*+?^$${}()|[\]\\]/g, '\\$&')}`)
      );
    }
  } finally {
    device.destroy();
  }
});

it('retains the validated ports and declares bounded graph work with a cooperative pooled shuffle', () => {
  const {device, graph, props, view} = makeFixture();
  try {
    const options = {model: 'pooled-row-permutation', seed: 13, replicates: 2} as const;
    const mutableOptions = {...options};
    const changed = new GPUSegregationChange({...props, randomization: mutableOptions});
    Object.assign(mutableOptions, {replicates: 200});
    const nodes = changed.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(changed.estimatedCommandNodeCount);
    expect(changed.props.randomization?.replicates).toBe(2);
    const kernels = getGPUCommandNodeKernelSources(nodes);
    expect(kernels.some(kernel => kernel.operation === 'GPUSegregation')).toBe(true);
    const draws = kernels.filter(kernel => kernel.source.includes('fn getSourceCount'));
    expect(draws.map(draw => draw.constants['REPLICATE'])).toEqual([0, 1]);
    for (const {source} of draws) {
      const barrier = source.indexOf('workgroupBarrier();');
      expect(barrier).toBeGreaterThan(-1);
      expect(source.indexOf('if (index >= INVOCATION_COUNT)')).toBeGreaterThan(barrier);
      expect(source).toContain('getSwapOrNotPermutationIndex(index + UNIT_COUNT, pooledCount)');
    }
    const collectors = kernels.filter(kernel => kernel.source.includes('abs(difference)'));
    expect(collectors).toHaveLength(2);
    for (const {source} of collectors) {
      expect(source).toContain('abs(difference) >= abs(observed)');
    }
    const inferenceStages = kernels.filter(kernel =>
      kernel.source.includes('let observed = getObservedChange(index);')
    );
    expect(inferenceStages).toHaveLength(3);
    for (const {source} of inferenceStages) {
      const guard = source.indexOf('if (!isFiniteValue(firstValue) || !isFiniteValue(lastValue))');
      expect(guard).toBeGreaterThan(-1);
      expect(source.indexOf('return lastValue - firstValue;')).toBeGreaterThan(guard);
    }
    const otherGraph = new GPUCommandGraph(device);
    expect(() => changed.getCommandNodes(otherGraph)).toThrow(
      /^GPUSegregationChange views must belong to the target graph/
    );
    const noInference = new GPUSegregationChange({
      ...props,
      id: 'decomposition-only',
      randomization: undefined,
      output: {
        ...props.output,
        randomization: undefined,
        status: {complete: view('uint32', 1), approximation: view('uint32', 1)}
      }
    });
    const noInferenceNodes = noInference.getCommandNodes(graph);
    expect(noInferenceNodes.length).toBeLessThanOrEqual(noInference.estimatedCommandNodeCount);
    expect(noInferenceNodes.some(node => node.id === 'decomposition-only-shapley')).toBe(true);
    expect(noInferenceNodes.some(node => node.id.includes('-draw-'))).toBe(false);
  } finally {
    device.destroy();
  }
});

it('averages both factor orders and counts absolute ties and partial paired exchanges', () => {
  const reference = computeSegregationChangeReference({
    populations: BINARY_POPULATIONS,
    groupCount: 2,
    orders: PAIRED_SWAPS.map(getPairedOrder)
  });
  const column = BINARY_DISSIMILARITY_COLUMN;
  const stride = getGPUSegregationChangeValueCount('global', 3, 2);
  // Each row has 10 people, and every observed table has 15 people from either group.
  const scenarioDissimilarity = [0, 4 / 15, 2 / 15, 8 / 15];
  for (const [scenario, value] of scenarioDissimilarity.entries()) {
    expect(reference.indices[scenario * stride + column]).toBeCloseTo(value, 12);
  }
  const decomposition = reference.decomposition.slice(column * 4, column * 4 + 4);
  for (const [component, value] of [8 / 15, 1 / 3, 1 / 5, 0].entries()) {
    expect(decomposition[component]).toBeCloseTo(value, 12);
  }
  // The third swap moves unit zero, leaving group totals of (19, 11) and (11, 19).
  // Their D values are respectively 80/209 and 50/209. The fourth swap reverses them.
  for (const [replicate, value] of [8 / 15, -8 / 15, -30 / 209, 30 / 209].entries()) {
    expect(reference.distribution[replicate * stride + column]).toBeCloseTo(value, 12);
  }
  expect(reference.validCount[column]).toBe(4);
  expect(reference.extremeCount[column]).toBe(2);
  expect(reference.pValue[column]).toBe(3 / 5);
  expect(getPairedOrder([0, 2, 0])).toBeNull();
});

it('keeps a finite zero draw below a small positive observed change', () => {
  const population = 2 ** 20;
  const baseline = [population, population, population, population];
  const finalPopulation = [population + 1, population - 1, population - 1, population + 1];
  const reference = computeSegregationChangeReference({
    populations: [baseline, baseline, finalPopulation, finalPopulation],
    groupCount: 2,
    orders: [getPairedOrder([1, 0])]
  });
  const column = BINARY_DISSIMILARITY_COLUMN;
  expect(reference.distribution[column]).toBeCloseTo(0, 12);
  expect(reference.extremeCount[column]).toBe(0);
  expect(reference.validCount[column]).toBe(1);
  expect(reference.pValue[column]).toBe(1 / 2);
});

it('pools whole rows without replacement across both periods and support units', () => {
  const orders = getPooledOrders(36431, 4, 4);
  const sourceUnits = new Set<number>();
  let crossesPeriods = false;
  for (const order of orders) {
    expect(Array.from(order ?? []).sort((first, second) => first - second)).toEqual([
      0, 1, 2, 3, 4, 5, 6, 7
    ]);
    for (const [destination, source] of Array.from(order ?? []).entries()) {
      if (destination % 4 !== source % 4) sourceUnits.add(source % 4);
      crossesPeriods ||= destination < 4 && source >= 4;
    }
  }
  expect(sourceUnits.size).toBeGreaterThan(0);
  expect(crossesPeriods).toBe(true);
});

it('hand-scores a pooled assignment that crosses periods and changes unit slots', () => {
  const baseline = [3, 1, 1, 1];
  const finalPopulation = [4, 0, 0, 2];
  const reference = computeSegregationChangeReference({
    populations: [baseline, baseline, finalPopulation, finalPopulation],
    groupCount: 2,
    orders: [[3, 0, 2, 1]]
  });
  // First [0,2; 3,1] gives D = 2/3. Last [4,0; 1,1] gives D = 4/5.
  expect(reference.distribution[BINARY_DISSIMILARITY_COLUMN]).toBeCloseTo(2 / 15, 12);
});

it('keeps the Monte Carlo calculation distinct from exhaustive assignment counting', () => {
  const baseline = [1, 1, 1, 1];
  const finalPopulation = [2, 0, 0, 2];
  const populations = [baseline, baseline, finalPopulation, finalPopulation];
  const exhaustive = computeSegregationChangeReference({
    populations,
    groupCount: 2,
    orders: [
      [0, 0],
      [0, 1],
      [1, 0],
      [1, 1]
    ].map(getPairedOrder)
  });
  const repeated = computeSegregationChangeReference({
    populations,
    groupCount: 2,
    orders: [
      [1, 0],
      [1, 0]
    ].map(getPairedOrder)
  });
  const column = BINARY_DISSIMILARITY_COLUMN;
  expect(exhaustive.extremeCount[column]).toBe(2);
  expect(exhaustive.validCount[column]).toBe(4);
  expect(exhaustive.extremeCount[column] / 4).toBe(1 / 2);
  expect(exhaustive.pValue[column]).toBe(3 / 5);
  expect(repeated.pValue[column]).toBe(1 / 3);
});
