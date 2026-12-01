// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, test, vi} from 'vitest';
import {createNullWebGPUDevice} from '../../analysis/src/testing/gpu-contributor-test-utils';
import {
  addWeightedQuantileLISA,
  type WeightedQuantileLISAProps
} from '../src/analysis/weighted-quantile-lisa';

test('Quantile LISA rejects overlapping diagnostic destinations before adding graph work', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const add = vi.spyOn(graph, 'add');
  let serial = 0;
  const view = <Format extends 'uint32' | 'float32'>(format: Format, length: number) =>
    createTransientView(graph, `quantile-overlap-${serial++}`, format, length);
  const source = {datasetId: 'quantile-overlap', revision: 1};
  const sharedDiagnostic = view('uint32', 1);
  const props: WeightedQuantileLISAProps = {
    source,
    population: 'all',
    values: view('float32', 3),
    mask: view('uint32', 3),
    settings: {
      quantileCount: 2,
      selectedQuantile: 2,
      permutationCount: 9,
      seed: 1,
      significanceLevel: 0.05,
      multipleTesting: 'none',
      islands: 'exclude',
      quantileMethod: 'type-5',
      alternative: 'greater'
    },
    topology: {
      source,
      mask: view('uint32', 3),
      maximumNeighbors: 1,
      status: {
        overflow: view('uint32', 1),
        requiredCount: view('uint32', 1),
        invalidCount: view('uint32', 1)
      },
      weights: {
        offsets: view('uint32', 4),
        neighbors: view('uint32', 3),
        weights: view('float32', 3),
        information: {rowCount: 3, transform: 'binary', hasSelfWeights: false, symmetric: false}
      }
    }
  };
  try {
    expect(() =>
      addWeightedQuantileLISA(graph, {
        ...props,
        outputs: {status: {weightsOverflow: sharedDiagnostic, candidateOverflow: sharedDiagnostic}}
      })
    ).toThrow(/status\.weightsOverflow.*status\.candidateOverflow.*must not overlap/);
    expect(add).not.toHaveBeenCalled();
  } finally {
    device.destroy();
  }
});
