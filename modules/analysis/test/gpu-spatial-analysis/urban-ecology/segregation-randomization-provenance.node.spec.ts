// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {addSegregationDecompositionRecipe} from '../../../src/gpu-spatial-analysis/landscape-ecology/segregation-decomposition';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';

it('records the swap mask for supplied randomization and the Philox seed for generated swaps', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const population = createTransientView(graph, 'population', 'float32x2', 2);
    const firstMask = createTransientView(graph, 'first-mask', 'uint32', 2);
    const secondMask = createTransientView(graph, 'second-mask', 'uint32', 2);
    const props = {
      populations: [population, population, population, population] as const,
      supportId: 'common',
      counterfactualMethod: 'supplied'
    };
    const metadata = {
      replicates: 1,
      nullModel: 'paired-support-label-exchange',
      pValue: 'two-sided-plus-one'
    };
    const first = addSegregationDecompositionRecipe(graph, {
      ...props,
      id: 'supplied-with-legacy-seed',
      randomization: {replicates: 1, seed: 123, swaps: firstMask}
    }).provenance.randomization;
    expect({
      ...first,
      swaps: first?.source === 'supplied' && first.swaps === firstMask
    }).toStrictEqual({
      ...metadata,
      source: 'supplied',
      swaps: true
    });

    const second = addSegregationDecompositionRecipe(graph, {
      ...props,
      id: 'supplied-without-seed',
      randomization: {replicates: 1, swaps: secondMask}
    }).provenance.randomization;
    expect(second?.source === 'supplied' && second.swaps === secondMask).toBe(true);

    const thirdMask = createTransientView(graph, 'third-mask', 'uint32', 2);
    const guardedRandomization = {replicates: 1, swaps: thirdMask} as {
      replicates: number;
      swaps: typeof thirdMask;
      seed?: number;
    };
    Object.defineProperty(guardedRandomization, 'seed', {
      enumerable: true,
      get() {
        throw new Error('seed must not be read when swaps are supplied');
      }
    });
    const third = addSegregationDecompositionRecipe(graph, {
      ...props,
      id: 'supplied-with-throwing-seed',
      randomization: guardedRandomization
    }).provenance.randomization;
    expect(third?.source === 'supplied' && third.swaps === thirdMask).toBe(true);

    const generated = addSegregationDecompositionRecipe(graph, {
      ...props,
      id: 'generated',
      randomization: {replicates: 1, seed: 0}
    }).provenance.randomization;
    expect(generated).toStrictEqual({
      ...metadata,
      source: 'generated',
      generator: 'Philox4x32-10',
      seed: 0
    });
    expect(() =>
      addSegregationDecompositionRecipe(graph, {
        ...props,
        id: 'generated-without-seed',
        // @ts-expect-error Generated swaps require a seed. Check the JavaScript guard too.
        randomization: {replicates: 1}
      })
    ).toThrow(/generated-without-seed.*randomization\.seed must be an integer/);
  } finally {
    device.destroy();
  }
});
