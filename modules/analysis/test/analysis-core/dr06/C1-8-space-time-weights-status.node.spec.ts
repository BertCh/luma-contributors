// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, expectTypeOf, it} from 'vitest';
import type {GPUSpatialContext} from '../../../src/analysis-core/contracts/spatial-context';
import {GPUContinuousSpatialSampleOperation} from '../../../src/gpu-spatial-analysis/point-process/gpu-continuous-spatial-sample-operation';
import {GPUSpatialBalancedSampleOperation} from '../../../src/gpu-spatial-analysis/point-process/gpu-spatial-balanced-sample-operation';
import {GPUKnoxTest} from '../../../src/gpu-spatial-analysis/space-time-tests/gpu-knox-test';
import {
  GPU_NEAR_REPEAT_CELL_SUMMARY_LENGTH,
  GPUNearRepeatKnox
} from '../../../src/gpu-spatial-analysis/space-time-tests/gpu-near-repeat-knox';
import {
  GPU_SPACE_TIME_PARAMETER_LENGTH,
  GPU_SPACE_TIME_SUMMARY_LENGTH
} from '../../../src/gpu-spatial-analysis/space-time-tests/space-time-parameters';
import {snapshotVecchiaLossProps} from '../../../src/gpu-spatial-analysis/spatial-interpolation/vecchia-neighborhood-status';
import {snapshotInterpolationConstructionProps} from '../../../src/gpu-spatial-analysis/spatial-interpolation/interpolation-construction-snapshot';
import {BALANCED_PROPS} from '../../gpu-spatial-analysis/point-process/balanced-sample-output-oracles-fixture';
import {CONTINUOUS_PROPS} from '../../gpu-spatial-analysis/point-process/continuous-sample-output-oracles-fixture';
import {constructSamplingContributor} from '../../gpu-spatial-analysis/point-process/validation-sampling-operation-test-utils';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';

for (const Contributor of [GPUKnoxTest, GPUNearRepeatKnox]) {
  it.each([
    // The shared space-time snapshot or the weights-loss collector may reject first; both name the port.
    ['complete', 1, /(?:pairs|weights)\.status\.complete requires a completeness-aware consumer/],
    ['unresolvedCount', 2, /unresolvedCount must contain one uint32 row/]
  ] as const)('%s reaches validation on ' + Contributor.name, (field, length, message) => {
    const device = createNullWebGPUDevice();
    try {
      const graph = new GPUCommandGraph(device);
      const props = {
        pairs: {
          offsets: createTransientView(graph, 'offsets', 'uint32', 4),
          neighbors: createTransientView(graph, 'neighbors', 'uint32', 3),
          weights: createTransientView(graph, 'weights', 'float32', 3),
          distances: createTransientView(graph, 'distances', 'float32', 3),
          status: {[field]: createTransientView(graph, field, 'uint32', length)}
        },
        times: createTransientView(graph, 'times', 'float32', 3),
        parameters: createTransientView(
          graph,
          'parameters',
          'uint32',
          GPU_SPACE_TIME_PARAMETER_LENGTH
        ),
        maximumPermutations: 1,
        distanceEdges: [0, 1],
        timeEdges: [0, 1],
        output: {
          statistics: createTransientView(graph, 'statistics', 'uint32', 2),
          counts: createTransientView(graph, 'counts', 'uint32', 2),
          summary: createTransientView(
            graph,
            'summary',
            'float32',
            Contributor === GPUKnoxTest
              ? GPU_SPACE_TIME_SUMMARY_LENGTH
              : GPU_NEAR_REPEAT_CELL_SUMMARY_LENGTH
          )
        }
      };
      expect(() => new Contributor(props).getCommandNodes(graph)).toThrow(message);
    } finally {
      device.destroy();
    }
  });
}

it('continuous sampling validates the spatial context captured at operation construction', () => {
  const spatialContext: GPUSpatialContext = {coordinateSpace: 'planar', metric: 'none'};
  const operation = new GPUContinuousSpatialSampleOperation({...CONTINUOUS_PROPS, spatialContext});
  spatialContext.coordinateSpace = 'topology-only';
  expect(() =>
    constructSamplingContributor(operation, {positions: {format: 'float32x2', length: 2}})
  ).not.toThrow();
});

it('balanced sampling validates the spatial context captured at operation construction', () => {
  const spatialContext: GPUSpatialContext = {coordinateSpace: 'planar', metric: 'none'};
  const operation = new GPUSpatialBalancedSampleOperation({...BALANCED_PROPS, spatialContext});
  spatialContext.coordinateSpace = 'topology-only';
  expect(() =>
    constructSamplingContributor(operation, {
      positions: {format: 'float32x2', length: 2},
      frameIds: {format: 'uint32', length: 2},
      strata: {format: 'uint32', length: 2}
    })
  ).not.toThrow();
});

it('resolves Vecchia output after spreading the callback result', () => {
  let outputReads = 0;
  const snapshot = snapshotVecchiaLossProps({output: {}}, () => ({
    id: 'vecchia',
    positions: 'positions',
    get output() {
      outputReads++;
      return {summary: `destination-${outputReads}`};
    }
  }));
  expect(outputReads).toBe(2);
  expect(snapshot.output.summary).toBe('destination-2');
});

it('projects rewritten interpolation metadata and normalized neighborhood views', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const offsets = createTransientView(graph, 'offsets', 'uint32', 2);
    const neighbors = createTransientView(graph, 'neighbors', 'uint32', 1);
    const tag = Symbol('caller metadata');
    const snapshot = snapshotInterpolationConstructionProps(
      {
        covariance: {range: 1, [tag]: 2},
        neighborhoodWeights: {offsets, neighbors},
        neighborhoods: undefined
      },
      ['covariance', 'neighborhoodWeights', 'neighborhoods'],
      []
    );
    expectTypeOf<keyof typeof snapshot.covariance>().toEqualTypeOf<'range'>();
    expectTypeOf(snapshot.neighborhoods.format).toEqualTypeOf<'uint32'>();
    expect(snapshot.covariance).toEqual({range: 1});
    expect(snapshot.neighborhoods).toBe(neighbors);
    expect(snapshot.neighborhoodOffsets).toBe(offsets);
    expect(snapshotInterpolationConstructionProps.length).toBe(3);
  } finally {
    device.destroy();
  }
});
