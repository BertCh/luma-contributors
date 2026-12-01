// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, expectTypeOf, it} from 'vitest';
import {GPU_PLANAR_SPATIAL_CONTEXT} from '../../../src/analysis-core/contracts/spatial-context';
import {GPULocalCollinearity} from '../../../src/gpu-spatial-analysis/spatial-regression/gpu-local-collinearity';
import {snapshotRegressionConstructionPropsWithCompleteness} from '../../../src/gpu-spatial-analysis/spatial-regression/regression-certificate-snapshot';
import {snapshotRegressionWeights} from '../../../src/gpu-spatial-analysis/spatial-regression/regression-weights-snapshot';
import {
  GPUNeighborSearch,
  GPU_NEIGHBOR_SEARCH_PARAMETER_LENGTH
} from '../../../src/gpu-spatial-analysis/neighbor-search/index';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';

function createWeights(graph: GPUCommandGraph) {
  return {
    offsets: createTransientView(graph, 'offsets', 'uint32', 3),
    neighbors: createTransientView(graph, 'neighbors', 'uint32', 4),
    weights: createTransientView(graph, 'weights', 'float32', 4)
  };
}

it.each([
  'packed',
  'chunked'
] as const)('validates the captured neighbor counts and unresolved count on the %s regression route', topology => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const weights = createWeights(graph);
    const output = {
      varianceInflationFactors: createTransientView(graph, 'inflation', 'float32', 2),
      conditionNumbers: createTransientView(graph, 'condition', 'float32', 2),
      status: createTransientView(graph, 'status', 'uint32', 2)
    };
    const input = {
      predictors: createTransientView(graph, 'predictors', 'float32', 2),
      predictorCount: 1,
      output
    };
    const unresolvedCount = createTransientView(graph, 'unresolved', 'uint32', 1);
    const neighborCounts = createTransientView(graph, 'neighbor-counts', 'uint32', 2);
    const asTopology = (
      port: typeof weights & {
        neighborCounts: typeof neighborCounts;
        status: {unresolvedCount: typeof unresolvedCount};
      }
    ) =>
      topology === 'packed'
        ? port
        : {rowCount: 2, chunks: [{rowStart: 0, rowCount: 2, weights: port}]};
    const valid = {...weights, neighborCounts, status: {unresolvedCount}};
    expect(() => new GPULocalCollinearity({...input, weights: asTopology(valid)})).not.toThrow();

    expect(
      () =>
        new GPULocalCollinearity({
          ...input,
          weights: asTopology({...valid, neighborCounts: output.status})
        })
    ).toThrow(/outputs must not share buffers with inputs/);
    expect(
      () =>
        new GPULocalCollinearity({
          ...input,
          weights: asTopology({...valid, status: {unresolvedCount: neighborCounts}})
        })
    ).toThrow(/unresolvedCount must contain one uint32 row/);
  } finally {
    device.destroy();
  }
});

it('validates the row count on neighbor-search output metadata', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const input = {
      mode: 'knn',
      neighborCount: 1,
      positions: createTransientView(graph, 'positions', 'float32x2', 2),
      parameters: createTransientView(
        graph,
        'parameters',
        'float32',
        GPU_NEIGHBOR_SEARCH_PARAMETER_LENGTH
      ),
      gridSize: [1, 1]
    } as const;
    const output = {
      ...createWeights(graph),
      status: {overflow: createTransientView(graph, 'overflow', 'uint32', 1)},
      information: {rowCount: 2, transform: 'raw', symmetric: 'unknown'} as const,
      spatialContext: GPU_PLANAR_SPATIAL_CONTEXT
    };
    const contributor = new GPUNeighborSearch({...input, output});
    expect(contributor.props.output.information).toEqual(output.information);
    expect(contributor.props.output.spatialContext).toBe(GPU_PLANAR_SPATIAL_CONTEXT);
    expect(contributor.outputWeights.information?.provenance?.neighborCount).toBe(1);
    expect(
      () =>
        new GPUNeighborSearch({
          ...input,
          output: {...output, information: {...output.information, rowCount: 99}}
        })
    ).toThrow(/output\.information\.rowCount must equal the row count/);
  } finally {
    device.destroy();
  }
});

it.each([
  {fields: undefined},
  {fields: ['ignored'] as const}
])('projects the status selected by $fields', ({fields}) => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const code = createTransientView(graph, 'code', 'uint32', 1);
    const ignored = createTransientView(graph, 'ignored', 'uint32', 1);
    const result = snapshotRegressionConstructionPropsWithCompleteness(
      {weights: createWeights(graph), output: {status: {code, ignored}}},
      ['weights', 'output'],
      ['status'],
      'status-default',
      fields
    );
    expectTypeOf(result.output.status).toEqualTypeOf<
      Readonly<{code: typeof code}> | Readonly<{ignored: typeof ignored}>
    >();
    expect(result.output.status).toEqual(fields ? {ignored} : {code});
    expectTypeOf<
      Parameters<typeof snapshotRegressionWeights<{chunks: undefined}>>[0]
    >().toBeNever();
  } finally {
    device.destroy();
  }
});
