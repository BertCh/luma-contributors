// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {afterAll, expect, it} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {GPUGlobalKriging} from '../../../../src/gpu-spatial-analysis/spatial-interpolation/global-kriging/index';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../../utils/gpu-contributor-test-utils';
import {predictDenseOrdinaryKriging} from './ordinary-kriging-reference';

const device = createNullWebGPUDevice();
const covariance = {model: 'spherical', sill: 2, nugget: 0.5, range: 2} as const;
afterAll(() => device.destroy());

function createProps(graph: GPUCommandGraph, sampleCount = 2, queryCount = 2) {
  return {
    positions: createTransientView(graph, 'positions', 'float32x2', sampleCount),
    observations: createTransientView(graph, 'observations', 'float32x2', sampleCount),
    queries: createTransientView(graph, 'queries', 'float32x2', queryCount),
    samplePairCapacity: 4,
    queryPairCapacity: 4,
    covariance,
    maximumIterations: 2,
    output: {
      values: createTransientView(graph, 'predictions', 'float32', queryCount),
      validity: createTransientView(graph, 'validity', 'uint32', queryCount),
      residualSquared: createTransientView(graph, 'residual', 'float32', 1),
      status: {
        code: createTransientView(graph, 'code', 'uint32', 1),
        complete: createTransientView(graph, 'complete', 'uint32', 1),
        converged: createTransientView(graph, 'converged', 'uint32', 1),
        iterationLimitReached: createTransientView(graph, 'limit', 'uint32', 1),
        candidateOverflow: createTransientView(graph, 'overflow', 'uint32', 1)
      }
    }
  };
}

it('matches hand-derived ordinary predictions with heterogeneous observation error', () => {
  const result = predictDenseOrdinaryKriging({
    ...covariance,
    positions: [
      [0, 0],
      [0, 1],
      [0, 0],
      [0, -1]
    ],
    observations: [
      [7, 0.5],
      [3, 0],
      [999, 0],
      [999, -1]
    ],
    queries: [
      [0, 0],
      [0, -1],
      [0, 3],
      [100, 0],
      [NaN, 0]
    ],
    mask: [1, 2, 0, 1]
  });
  // A = [[3,5/8],[5/8,5/2]]. Subtracting the two training equations with
  // opposite coefficients gives (17/4) * firstCoefficient = 7 - 3.
  // The first equation then gives mean = 7 - (19/8) * (16/17) = 81/17.
  expect(result.mean).toBeCloseTo(81 / 17, 13);
  expect(result.predictions[0]).toBeCloseTo(111 / 17, 13);
  expect(result.predictions[1]).toBeCloseTo(91 / 17, 13);
  expect(result.predictions[2]).toBeCloseTo(81 / 17, 13);
  expect(result.predictions[3]).toBeCloseTo(81 / 17, 13);
  expect(result.predictions[4]).toBeNaN();
});

it('reproduces a constant on and off support and handles an empty admitted set', () => {
  const input = {
    ...covariance,
    positions: [
      [0, 0],
      [1, 0],
      [10, 0]
    ],
    observations: [
      [-6.25, 0.5],
      [-6.25, 0],
      [-6.25, 1]
    ],
    queries: [
      [0, 0],
      [0.5, 0],
      [100, 0]
    ]
  } as const;
  const result = predictDenseOrdinaryKriging(input);
  expect(result.mean).toBeCloseTo(-6.25, 13);
  for (const prediction of result.predictions) expect(prediction).toBeCloseTo(-6.25, 13);
  const empty = predictDenseOrdinaryKriging({...input, mask: [0, 0, 0]});
  expect(empty.mean).toBeNaN();
  for (const prediction of empty.predictions) expect(prediction).toBeNaN();
});

it('refuses unknown mean modes and contradictory ordinary settings at construction', () => {
  const graph = new GPUCommandGraph(device);
  const props = createProps(graph);
  expect(() => Reflect.construct(GPUGlobalKriging, [{...props, meanMode: 'estimated'}])).toThrow(
    /^global-kriging meanMode must be 'known' or 'ordinary'$/
  );
  expect(() => new GPUGlobalKriging({...props, meanMode: 'ordinary', mean: 0})).toThrow(
    /^global-kriging mean must be omitted when meanMode is 'ordinary'$/
  );
  expect(
    () =>
      new GPUGlobalKriging({
        ...props,
        output: {...props.output, mean: props.output.residualSquared}
      })
  ).toThrow(/^global-kriging output.mean requires meanMode 'ordinary'$/);
});

it('refuses wrong mean output formats, lengths and aliasing at construction', () => {
  const graph = new GPUCommandGraph(device);
  const props = {...createProps(graph), meanMode: 'ordinary'} as const;
  expect(() =>
    Reflect.construct(GPUGlobalKriging, [
      {
        ...props,
        output: {...props.output, mean: props.output.status.code}
      }
    ])
  ).toThrow(/^global-kriging output.mean must have format float32/);
  expect(
    () =>
      new GPUGlobalKriging({
        ...props,
        output: {...props.output, mean: props.output.values}
      })
  ).toThrow(/^global-kriging output.mean must have 1 rows/);
  expect(
    () =>
      new GPUGlobalKriging({
        ...props,
        output: {...props.output, mean: props.output.residualSquared}
      })
  ).toThrow(
    /^global-kriging output.residualSquared and output.mean logical byte ranges must not overlap$/
  );
  const inputAlias = graph.createDataView(props.observations.buffer, {
    format: 'float32',
    length: 1
  });
  expect(
    () =>
      new GPUGlobalKriging({
        ...props,
        output: {...props.output, mean: inputAlias}
      })
  ).toThrow(/^global-kriging outputs must not share buffers with inputs/);
});

it('captures ordinary mode and declares two gated solves, verified products, and a mean without queries', () => {
  const graph = new GPUCommandGraph(device);
  const original = createProps(graph, 2, 0);
  const queryWords = createTransientView(graph, 'empty-query-words', 'uint32', 64);
  const predictionWords = createTransientView(graph, 'empty-prediction-words', 'uint32', 64);
  const mean = createTransientView(graph, 'mean', 'float32', 1);
  const props = {
    ...original,
    meanMode: 'ordinary' as 'known' | 'ordinary',
    queries: graph.createDataView(queryWords.buffer, {
      format: 'float32x2',
      byteOffset: 256,
      length: 0
    }),
    output: {
      ...original.output,
      values: graph.createDataView(predictionWords.buffer, {
        format: 'float32',
        byteOffset: 256,
        length: 0
      }),
      validity: graph.createDataView(predictionWords.buffer, {
        format: 'uint32',
        byteOffset: 256,
        length: 0
      }),
      mean
    }
  };
  const contributor = new GPUGlobalKriging(props);
  props.meanMode = 'known';
  props.output.mean = props.output.residualSquared;
  recordWGSLKernelNodes(graph);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  for (const prefix of ['global-kriging', 'global-kriging-internal-ordinary']) {
    expect(
      nodes.some(
        node => node.id.startsWith(`${prefix}-pcg-iteration-1-`) && node.condition?.source === 'gpu'
      )
    ).toBe(true);
    expect(nodes.some(node => node.id.startsWith(`${prefix}-verify-product-`))).toBe(true);
  }
  expect(
    nodes.some(node =>
      node.id.startsWith('global-kriging-internal-ordinary-verify-constrained-product-')
    )
  ).toBe(true);
  expect(nodes.some(node => node.id.startsWith('global-kriging-query-support'))).toBe(false);
  const publication = getWGSLKernelNodeRecord(
    graph,
    'global-kriging-internal-ordinary-publish-mean'
  );
  expect(publication?.bindings.find(binding => binding.name === 'mean')?.view).toBe(mean);
  const [prepare] = getGPUCommandNodeKernelSources(
    nodes.filter(node => node.id === 'global-kriging-prepare-rows')
  );
  expect(prepare.source).toContain('let value = observation.x;');
  expect(prepare.source).not.toContain('params[paramsOffset + 1u]');
  const [constraint] = getGPUCommandNodeKernelSources(
    nodes.filter(
      node => node.id === 'global-kriging-internal-ordinary-combine-constrained-residual'
    )
  );
  expect(constraint.source).toContain('coefficientSum[coefficientSumOffset] / divisor');
  expect(constraint.source).toContain(
    'trainingResidual[trainingResidualOffset] + constraintError * constraintError'
  );
  const signedCheck = nodes.find(
    node => node.id === 'global-kriging-internal-ordinary-accumulate-signed-numerator'
  );
  expect(signedCheck?.condition?.source).toBe('gpu');
  const [classification] = getGPUCommandNodeKernelSources(
    nodes.filter(node => node.id === 'global-kriging-classify')
  );
  expect(classification.source).toContain('fn getNaN() -> f32');
  expect(classification.source).toContain('bitcast<u32>(getNaN())');
});

it('checks graph ownership even for unbound empty queries and prediction outputs', () => {
  const graph = new GPUCommandGraph(device);
  const foreignGraph = new GPUCommandGraph(device);
  const props = createProps(graph, 2, 0);
  const words = createTransientView(foreignGraph, 'foreign-words', 'uint32', 64);
  const options = {...props, meanMode: 'ordinary'} as const;
  const queries = foreignGraph.createDataView(words.buffer, {
    format: 'float32x2',
    byteOffset: 256,
    length: 0
  });
  const values = foreignGraph.createDataView(words.buffer, {
    format: 'float32',
    byteOffset: 256,
    length: 0
  });
  const validity = foreignGraph.createDataView(words.buffer, {
    format: 'uint32',
    byteOffset: 256,
    length: 0
  });
  for (const foreignProps of [
    {...options, queries},
    {...options, output: {...options.output, values}},
    {...options, output: {...options.output, validity}}
  ]) {
    expect(() => new GPUGlobalKriging(foreignProps).getCommandNodes(graph)).toThrow(
      /^global-kriging views must belong to the target graph$/
    );
  }
});

it('bounds command declaration at the maximum ordinary fit shape', () => {
  const graph = new GPUCommandGraph(device);
  const contributor = new GPUGlobalKriging({
    ...createProps(graph, 2048, 4096),
    meanMode: 'ordinary',
    samplePairCapacity: 131072,
    queryPairCapacity: 131072,
    maximumIterations: 128
  });
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  expect(
    nodes.some(
      node =>
        node.id.startsWith('global-kriging-internal-ordinary-pcg-iteration-127-') &&
        node.condition?.source === 'gpu'
    )
  ).toBe(true);
});

it('selects the same known-mean kernels when meanMode is omitted or explicit', () => {
  function declare(meanMode?: 'known') {
    const graph = new GPUCommandGraph(device);
    const props = {...createProps(graph), mean: 2 ** 25};
    return new GPUGlobalKriging(
      meanMode === undefined ? props : {...props, meanMode}
    ).getCommandNodes(graph);
  }
  const implicit = declare();
  const explicit = declare('known');
  expect(explicit.map(node => node.id)).toEqual(implicit.map(node => node.id));
  const getKernels = (nodes: typeof implicit) =>
    getGPUCommandNodeKernelSources(
      nodes.filter(node =>
        ['prepare-rows', 'classify', 'publish-status', 'publish-prediction'].includes(
          node.workload?.variant ?? ''
        )
      )
    ).map(({source}) => source);
  expect(getKernels(explicit)).toEqual(getKernels(implicit));
});
