// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {GPUParameterBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import type {GPUNeighborSearchOutput} from '../../../src/gpu-spatial-analysis/neighbor-search/gpu-neighbor-search';
import {addSpaceTimeHotSpotsRecipe} from '../../../src/gpu-spatial-analysis/recipes/space-time-hot-spots-recipe';
import {addSpatialRegressionRecipe} from '../../../src/gpu-spatial-analysis/recipes/spatial-regression-recipe';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';

function withRecipeInputs(
  check: (
    graph: GPUCommandGraph,
    parameters: GPUParameterBuffer<'float32'>,
    rowCount: number
  ) => void
) {
  const device = createNullWebGPUDevice();
  const parameters = new GPUParameterBuffer(device, {
    id: 'parameters',
    format: 'float32',
    length: 64
  });
  try {
    check(new GPUCommandGraph(device), parameters, 7);
  } finally {
    parameters.destroy();
    device.destroy();
  }
}

function createWeights(graph: GPUCommandGraph, rowCount: number) {
  return {
    offsets: createTransientView(graph, 'offsets', 'uint32', rowCount + 1),
    neighbors: createTransientView(graph, 'neighbors', 'uint32', rowCount),
    weights: createTransientView(graph, 'weights', 'float32', rowCount),
    neighborCounts: createTransientView(graph, 'neighbor-counts', 'uint32', rowCount),
    status: {overflow: createTransientView(graph, 'overflow', 'uint32', 1)}
  } satisfies GPUNeighborSearchOutput;
}

it('rejects residual Moran quadrants that alias the neighbor-search counts', () => {
  withRecipeInputs((graph, parameters, rowCount) => {
    const weights = createWeights(graph, rowCount);
    expect(() =>
      addSpatialRegressionRecipe(graph, {
        predictors: createTransientView(graph, 'predictors', 'float32', rowCount),
        response: createTransientView(graph, 'response', 'float32', rowCount),
        parameters,
        weights,
        output: {residualMoran: {quadrants: weights.neighborCounts}}
      })
    ).toThrow(/residual-moran.*outputs must not share buffers with inputs/);
  });
});

it('rejects hot-slice counts that alias the neighbor-search counts', () => {
  withRecipeInputs((graph, parameters, rowCount) => {
    const weights = createWeights(graph, rowCount);
    expect(() =>
      addSpaceTimeHotSpotsRecipe(graph, {
        timestamps: createTransientView(graph, 'timestamps', 'uint32x2', 1),
        calendarParameters: createTransientView(graph, 'calendar', 'sint32', 8),
        parameters,
        cells: {
          kind: 'ids',
          cellCount: rowCount,
          cellIds: createTransientView(graph, 'cell-ids', 'uint32', 1),
          weights
        },
        slices: {step: 'year', interval: 1, origin: {year: 2020}, count: 2},
        settings: {temporalWindow: 1},
        output: {hotSliceCount: weights.neighborCounts}
      })
    ).toThrow(/outputs must not share buffers with inputs/);
  });
});

it('rejects a non-scalar unresolved count in spatial regression weights', () => {
  withRecipeInputs((graph, parameters, rowCount) => {
    const weights = {
      offsets: createTransientView(graph, 'offsets', 'uint32', rowCount + 1),
      neighbors: createTransientView(graph, 'neighbors', 'uint32', rowCount),
      weights: createTransientView(graph, 'weights', 'float32', rowCount),
      status: {unresolvedCount: createTransientView(graph, 'unresolved-count', 'uint32', 2)}
    };
    expect(() =>
      addSpatialRegressionRecipe(graph, {
        predictors: createTransientView(graph, 'predictors', 'float32', rowCount),
        response: createTransientView(graph, 'response', 'float32', rowCount),
        parameters,
        weights
      })
    ).toThrow(/unresolvedCount must contain one uint32 row/);
  });
});
