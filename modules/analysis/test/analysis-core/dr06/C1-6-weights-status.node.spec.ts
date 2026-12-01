// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {GPUParameterBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {addSpaceTimeHotSpotsRecipe} from '../../../src/gpu-spatial-analysis/recipes/space-time-hot-spots-recipe';
import {GPUNearestFeatureWeights} from '../../../src/gpu-spatial-analysis/spatial-join/gpu-nearest-feature-weights';
import {GPUSpatialPredicateJoin} from '../../../src/gpu-spatial-analysis/spatial-join/gpu-spatial-predicate-join';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';

it.each([
  'complete',
  'unresolvedCount'
] as const)('rejects an unwritten %s destination on both join weight producers', field => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const scalar = (name: string) => createTransientView(graph, name, 'uint32', 1);
    const destination = scalar(field);
    let reads = 0;
    const status = Object.defineProperty({overflow: scalar('overflow')}, field, {
      get() {
        reads++;
        return destination;
      }
    });
    const weights = {
      offsets: createTransientView(graph, 'offsets', 'uint32', 2),
      neighbors: scalar('neighbors'),
      weights: createTransientView(graph, 'weights', 'float32', 1),
      status
    };

    expect(
      () =>
        new GPUNearestFeatureWeights({
          slotCapacity: 1,
          neighborRows: scalar('neighbor-rows'),
          neighborCounts: scalar('neighbor-counts'),
          output: weights
        })
    ).toThrow(`output.status.${field} is unsupported`);
    expect(reads).toBe(1);

    expect(
      () =>
        new GPUSpatialPredicateJoin({
          left: {kind: 'points', positions: createTransientView(graph, 'left', 'float32x2', 1)},
          right: {kind: 'points', positions: createTransientView(graph, 'right', 'float32x2', 1)},
          predicate: 'intersects',
          candidateCapacity: 1,
          output: {weights, status: {overflow: scalar('join-overflow')}}
        })
    ).toThrow(`output.weights.status.${field} is unsupported`);
    expect(reads).toBe(2);
  } finally {
    device.destroy();
  }
});

it('forwards the unresolved count in the space-time recipe weights stage', () => {
  const device = createNullWebGPUDevice();
  const parameters = new GPUParameterBuffer(device, {
    id: 'parameters',
    format: 'float32',
    length: 64
  });
  try {
    const graph = new GPUCommandGraph(device);
    const unresolvedCount = createTransientView(graph, 'unresolved-count', 'uint32', 1);
    let reads = 0;
    class WeightsStatus {
      get unresolvedCount() {
        reads++;
        return unresolvedCount;
      }
    }
    const result = addSpaceTimeHotSpotsRecipe(graph, {
      timestamps: createTransientView(graph, 'timestamps', 'uint32x2', 1),
      calendarParameters: createTransientView(graph, 'calendar', 'sint32', 8),
      parameters,
      cells: {
        kind: 'ids',
        cellCount: 1,
        cellIds: createTransientView(graph, 'cells', 'uint32', 1),
        weights: {
          offsets: createTransientView(graph, 'offsets', 'uint32', 2),
          neighbors: createTransientView(graph, 'neighbors', 'uint32', 1),
          weights: createTransientView(graph, 'weights', 'float32', 1),
          status: new WeightsStatus()
        }
      },
      slices: {step: 'year', interval: 1, origin: {year: 2020}, count: 2},
      settings: {temporalWindow: 1}
    });
    expect(
      result.status.stages.find(stage => stage.stage === 'weights')?.status.unresolvedCount
    ).toBe(unresolvedCount);
    expect(reads).toBe(1);
  } finally {
    parameters.destroy();
    device.destroy();
  }
});
