// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getGPUCategoricalInferenceParameterValues,
  GPUColocationQuotientInference,
  GPULocalCategoryConfiguration
} from '../../../src/gpu-spatial-analysis/categorical-association/inference/index';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  COLOCATION_CHANCE_ZERO_FIXTURE,
  COLOCATION_FIXTURE,
  COLOCATION_NEAR_TIE_FIXTURE,
  COLOCATION_NEAR_TIE_RANDOMIZATION,
  LICD_FIXTURE,
  RANDOMIZATION,
  referenceColocationInference,
  referenceLocalConfiguration,
  twoSidedProbability
} from './categorical-inference-oracle';

it('uses the induced local configuration and keeps the triangular category layout', () => {
  const {csr, categories, categoryCount} = LICD_FIXTURE;
  const rows = referenceLocalConfiguration(csr, categories, categoryCount, RANDOMIZATION);
  expect(rows.map(row => row.valid)).toEqual([1, 1, 0, 0]);
  expect(rows[0].joins).toEqual([1, 3, 0, 0, 0, 0]);
  // E00 = E11 = 2/3 and E01 = 8/3 for four edges and a 2:2 window.
  expect(rows[0].chiSquare).toBeCloseTo(7 / 8, 12);
  expect(rows[0].joinPValues[3]).toBeNaN();
  expect(rows[1].joinPValues[1]).toBe(1);
  expect(rows[2].pValue).toBeNaN();
});

it('doubles the inclusive smaller tail with the add-one correction', () => {
  expect(twoSidedProbability(2, [0, 0, 1, 1, 1, 2, 2])).toBe(0.75);
  expect(twoSidedProbability(2, [0, 0, 0])).toBe(0.5);
  expect(twoSidedProbability(2, [2, 2, 2])).toBe(1);
  expect(twoSidedProbability(2, [])).toBeNaN();
});

it('distinguishes chance zero, undefined global source groups, and valid local draws', () => {
  const {csr, categories, categoryCount} = COLOCATION_FIXTURE;
  const result = referenceColocationInference(csr, categories, categoryCount, RANDOMIZATION);
  expect(result.global[6]).toBeNaN(); // The sole observed category 2 row is isolated.
  expect(result.validPermutationCounts[6]).toBe(0);
  expect(result.local[16]).toBeNaN(); // The missing focal row stays missing.
  const singleton = COLOCATION_CHANCE_ZERO_FIXTURE;
  const chance = referenceColocationInference(
    singleton.csr,
    singleton.categories,
    singleton.categoryCount,
    RANDOMIZATION
  );
  expect(chance.local[4]).toBe(1); // The sole B row has an outgoing link to A.
  expect(chance.local[5]).toBeNaN(); // B cannot see its own mark under the null.
  const homogeneous = referenceColocationInference(
    {offsets: [0, 1, 2], neighbors: [1, 0], weights: [3, 7]},
    [0, 0],
    1,
    RANDOMIZATION
  );
  expect(homogeneous.global).toEqual([1]);
  expect(homogeneous.local).toEqual([1, 1]);
});

it('resolves the conditional global tail when the two weighted shares differ by one float32 step', () => {
  const {csr, categories, categoryCount} = COLOCATION_NEAR_TIE_FIXTURE;
  const total = csr.weights.reduce((sum, weight) => sum + weight, 0);
  const shares = csr.weights.map(weight => weight / total);
  expect(shares.filter(share => share >= shares[0]).length / shares.length).toBe(1 / 16);
  expect(new Set(shares.map(share => Math.round(share * 2 ** 25))).size).toBe(1);
  const expected = referenceColocationInference(
    csr,
    categories,
    categoryCount,
    COLOCATION_NEAR_TIE_RANDOMIZATION
  );
  expect(expected.validPermutationCounts[1]).toBeGreaterThan(1);
  expect(expected.global[1]).toBeLessThan(1);
});

it('validates categorical view layouts, row and permutation caps, and scope selection', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'uint32' | 'float32'>(format: Format, length: number) =>
    createTransientView(graph, `categorical-view-${serial++}`, format, length);
  try {
    const props = {
      weights: {
        offsets: view('uint32', 5),
        neighbors: view('uint32', 4),
        weights: view('float32', 4)
      },
      categories: view('uint32', 4),
      parameters: view('uint32', 2),
      categoryCount: 3,
      permutationCount: 9
    };
    const localOutput = {
      joinCounts: view('uint32', 24),
      joinPValues: view('float32', 24),
      pValues: view('float32', 4)
    };
    const colocationOutput = {globalPValues: view('float32', 9), localPValues: view('float32', 12)};
    const createLocal = (
      overrides: Partial<ConstructorParameters<typeof GPULocalCategoryConfiguration>[0]>
    ) => new GPULocalCategoryConfiguration({...props, output: localOutput, ...overrides});
    const createColocation = (
      overrides: Partial<ConstructorParameters<typeof GPUColocationQuotientInference>[0]>
    ) => new GPUColocationQuotientInference({...props, output: colocationOutput, ...overrides});
    expect(() => createLocal({weights: {...props.weights, offsets: view('uint32', 34)}})).toThrow(
      /GPULocalCategoryConfiguration weights row count must be an integer in \[1, 32\]/
    );
    expect(() =>
      createColocation({weights: {...props.weights, offsets: view('uint32', 66)}})
    ).toThrow(/GPUColocationQuotientInference weights row count must be an integer in \[1, 64\]/);
    expect(() => createLocal({categoryCount: 9})).toThrow(
      /GPULocalCategoryConfiguration categoryCount must be an integer in \[1, 8\]/
    );
    expect(() => createLocal({permutationCount: 0})).toThrow(
      /GPULocalCategoryConfiguration permutationCount must be an integer in \[1, 255\]/
    );
    expect(() => createColocation({permutationCount: 256})).toThrow(
      /GPUColocationQuotientInference permutationCount must be an integer in \[1, 255\]/
    );
    expect(() => createLocal({categories: view('uint32', 3)})).toThrow(
      /GPULocalCategoryConfiguration categories must have 4 rows/
    );
    expect(() => createLocal({parameters: view('uint32', 3)})).toThrow(
      /GPULocalCategoryConfiguration parameters must have 2 rows/
    );
    expect(() => createLocal({output: {...localOutput, joinCounts: view('uint32', 23)}})).toThrow(
      /GPULocalCategoryConfiguration output.joinCounts must have 24 rows/
    );
    expect(() => createLocal({output: {...localOutput, pValues: view('float32', 3)}})).toThrow(
      /GPULocalCategoryConfiguration output.pValues must have 4 rows/
    );
    expect(() => createLocal({output: {...localOutput, validity: props.categories}})).toThrow(
      /GPULocalCategoryConfiguration outputs must not share buffers with inputs/
    );
    expect(() =>
      createLocal({
        weights: {...props.weights, distances: localOutput.pValues}
      })
    ).toThrow(/GPULocalCategoryConfiguration outputs must not share buffers with inputs/);
    expect(() => createLocal({output: {...localOutput, chiSquare: localOutput.pValues}})).toThrow(
      /GPULocalCategoryConfiguration.*overlap/
    );
    expect(() => createColocation({output: {}})).toThrow(
      /GPUColocationQuotientInference output must supply at least one/
    );
    expect(() =>
      createColocation({
        output: {
          localPValues: colocationOutput.localPValues,
          globalValidPermutationCounts: view('uint32', 9)
        }
      })
    ).toThrow(/GPUColocationQuotientInference output.globalValidPermutationCounts requires/);
    expect(() => createColocation({output: {globalPValues: view('float32', 8)}})).toThrow(
      /GPUColocationQuotientInference output.globalPValues must have 9 rows/
    );
    expect(() =>
      createColocation({
        weights: {...props.weights, status: {requiredCount: view('uint32', 1)}}
      })
    ).toThrow(/GPUColocationQuotientInference weights.status.requiredCount requires/);
    const distances = view('float32', 2);
    expect(() =>
      createColocation({
        weights: {
          offsets: view('uint32', 3),
          neighbors: view('uint32', 2),
          weights: view('float32', 2),
          distances
        },
        categories: view('uint32', 2),
        categoryCount: 1,
        output: {localPValues: distances}
      })
    ).toThrow(/GPUColocationQuotientInference outputs must not share buffers with inputs/);
    expect(() => getGPUCategoricalInferenceParameterValues(-1)).toThrow(
      /categorical-inference seed must be an integer/
    );
    expect(() => getGPUCategoricalInferenceParameterValues(1, 2 ** 32)).toThrow(
      /categorical-inference scenario must be an integer/
    );

    const {source: configuration} = getGPUCommandNodeKernelSources(
      createLocal({})
        .getCommandNodes(graph)
        .filter(node => node.id.endsWith('-configuration'))
    )[0];
    expect(configuration).toContain('adjacency[min(left, right)]');
    expect(configuration).toContain('shuffleCategories(&permuted, windowCount');
    const kernels = getGPUCommandNodeKernelSources(createColocation({}).getCommandNodes(graph));
    expect(
      kernels.find(kernel => kernel.source.includes('let cell = 0x80000100u + focal;'))
    ).toBeDefined();
    expect(
      kernels.find(kernel => kernel.source.includes('multiplyShareByCount(draw, observedCount)'))
    ).toBeDefined();
    expect(
      kernels.find(kernel => kernel.source.includes('addFixedPoint(shareSums[pair], share)'))
    ).toBeDefined();
  } finally {
    device.destroy();
  }
});
