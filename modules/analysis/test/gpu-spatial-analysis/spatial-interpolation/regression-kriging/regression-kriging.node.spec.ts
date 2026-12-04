// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {afterAll, expect, it} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  addRegressionKrigingRecipe,
  type GPURegressionKrigingRecipeProps
} from '../../../../src/gpu-spatial-analysis/spatial-interpolation/regression-kriging/index';
import {createNullWebGPUDevice} from '../../../utils/gpu-contributor-test-utils';
import {
  predictRegressionKrigingReference,
  PURE_TREND_LIMIT,
  PURE_TREND_SAMPLES,
  RAMP_FROZEN,
  RAMP_MODEL,
  RAMP_QUERIES,
  RAMP_SAMPLES
} from './regression-kriging-reference';

const device = createNullWebGPUDevice();
afterAll(() => device.destroy());

function makeProps(graph: GPUCommandGraph) {
  return {
    positions: createTransientView(graph, 'positions', 'float32x2', 4),
    queries: createTransientView(graph, 'queries', 'float32x2', 3),
    predictors: createTransientView(graph, 'predictors', 'float32', 4),
    queryPredictors: createTransientView(graph, 'query-predictors', 'float32', 3),
    observations: createTransientView(graph, 'response', 'float32', 4),
    mask: createTransientView(graph, 'mask', 'uint32', 4),
    predictorCount: 1,
    covariance: createTransientView(graph, 'parameters', 'float32', 8),
    gridSize: [2, 2],
    lagCount: 3,
    output: {
      values: createTransientView(graph, 'prediction', 'float32', 4),
      variance: createTransientView(graph, 'variance', 'float32', 4),
      validity: createTransientView(graph, 'validity', 'uint32', 4),
      fittedVariogram: createTransientView(graph, 'fitted-model', 'float32x4', 1),
      status: {code: createTransientView(graph, 'model-code', 'uint32', 1)}
    }
  } satisfies GPURegressionKrigingRecipeProps;
}

it('reproduces the fixed-trend prediction and variance for the hand-solvable ramp', () => {
  const result = predictRegressionKrigingReference(RAMP_SAMPLES, RAMP_QUERIES, RAMP_MODEL);
  for (const [index, expected] of RAMP_FROZEN.entries()) {
    expect(result[index].prediction).toBeCloseTo(expected.prediction, 12);
    expect(result[index].variance).toBeCloseTo(expected.variance, 12);
  }
  // The midpoint receives a negative correction and the extrapolated query a positive one.
  expect(result[1].prediction).toBeLessThan(5);
  expect(result[2].prediction).toBeGreaterThan(18);
  expect(result[1].variance).toBeGreaterThan(0);
  expect(result[1].variance).toBeLessThan(result[2].variance);
});

it('retains the nonconstant trend and scales the positive-sill variance with the sill', () => {
  const smallModel = {...RAMP_MODEL, sill: PURE_TREND_LIMIT.sill};
  const result = predictRegressionKrigingReference(
    [...PURE_TREND_SAMPLES, {position: [0.5, 0], predictor: 200, response: 999, keep: false}],
    [...RAMP_QUERIES, {position: [NaN, 0], predictor: 7}, {position: [0, 0], predictor: NaN}],
    smallModel
  );
  for (const [index, expected] of PURE_TREND_LIMIT.predictions.entries()) {
    expect(result[index].prediction).toBeCloseTo(expected, 12);
    expect(result[index].variance / smallModel.sill).toBeCloseTo(
      PURE_TREND_LIMIT.varianceOverSill[index],
      12
    );
  }
  for (const invalid of result.slice(3)) {
    expect(invalid.prediction).toBeNaN();
    expect(invalid.variance).toBeNaN();
  }
});

type Refusal = [
  string,
  (graph: GPUCommandGraph, props: ReturnType<typeof makeProps>) => object,
  RegExp
];
const refusals: Refusal[] = [
  [
    'missing output',
    () => ({output: undefined}),
    /^regression-kriging output must supply values, variance and validity/
  ],
  ['predictor cap', () => ({predictorCount: 16}), /^regression-kriging predictorCount.*\[1, 15\]/],
  [
    'too few samples',
    graph => ({
      positions: createTransientView(graph, 'few-samples', 'float32x2', 2)
    }),
    /^regression-kriging positions.length.*\[3, 16777214\]/
  ],
  [
    'empty queries',
    graph => ({
      queries: createTransientView(graph, 'empty-queries', 'float32x2', 0)
    }),
    /^regression-kriging queries.length.*\[1, 16777211\]/
  ],
  [
    'mispacked positions',
    graph => ({
      positions: createTransientView(graph, 'wrong-positions', 'float32x4', 4)
    }),
    /^regression-kriging positions.*float32x2/
  ],
  [
    'short predictors',
    (_graph, props) => ({
      predictors: props.queryPredictors
    }),
    /^regression-kriging predictors must have 4 rows/
  ],
  [
    'long query predictors',
    (_graph, props) => ({
      queryPredictors: props.predictors
    }),
    /^regression-kriging queryPredictors must have 3 rows/
  ],
  [
    'short response',
    (_graph, props) => ({
      observations: props.queryPredictors
    }),
    /^regression-kriging observations must have 4 rows/
  ],
  [
    'short mask',
    (_graph, props) => ({
      mask: props.output.status.code
    }),
    /^regression-kriging mask must have 4 rows/
  ],
  [
    'short parameters',
    (_graph, props) => ({
      covariance: props.observations
    }),
    /^regression-kriging covariance.length.*\[8,/
  ],
  ['lag cap', () => ({lagCount: 513}), /^regression-kriging lagCount.*\[1, 512\]/],
  [
    'grid shape',
    () => ({gridSize: [1]}),
    /^regression-kriging gridSize must supply exactly two dimensions/
  ],
  [
    'invalid grid size',
    () => ({gridSize: [0, 2]}),
    /^regression-kriging-empirical-variogram gridSize.*positive integers/
  ],
  [
    'range ladder cap',
    () => ({rangeSteps: 2}),
    /^regression-kriging-variogram-model-fit rangeSteps.*\[3, 1024\]/
  ],
  [
    'iteration cap',
    () => ({maximumIterations: 65}),
    /^regression-kriging-variogram-model-fit maximumIterations.*\[0, 64\]/
  ],
  [
    'model family',
    () => ({model: 'unsupported'}),
    /^regression-kriging-variogram-model-fit .*models member/
  ],
  [
    'fit weighting',
    () => ({weighting: 'unsupported'}),
    /^regression-kriging-variogram-model-fit .*weighting/
  ],
  [
    'neighbor cap',
    () => ({neighborCount: 33}),
    /^regression-kriging-residual-kriging neighborCount.*\[1, 32\]/
  ],
  [
    'geographic coordinates',
    () => ({spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}}),
    /^regression-kriging-empirical-variogram .*longitude-latitude/
  ],
  [
    'short output',
    (graph, props) => ({
      output: {
        ...props.output,
        values: createTransientView(graph, 'short-prediction', 'float32', 2)
      }
    }),
    /^regression-kriging output.values.length.*\[3,/
  ],
  [
    'wrong fitted-model layout',
    (_graph, props) => ({
      output: {...props.output, fittedVariogram: props.output.values}
    }),
    /^regression-kriging output.fittedVariogram.*float32x4/
  ],
  [
    'empty fitted-model destination',
    (graph, props) => ({
      output: {
        ...props.output,
        fittedVariogram: createTransientView(graph, 'empty-fit', 'float32x4', 0)
      }
    }),
    /^regression-kriging output.fittedVariogram.length.*\[1,/
  ],
  [
    'input alias',
    (_graph, props) => ({
      output: {...props.output, values: props.observations}
    }),
    /^regression-kriging outputs must not share buffers with inputs: output.values conflicts with observations/
  ],
  [
    'output alias',
    (_graph, props) => ({
      output: {...props.output, variance: props.output.values}
    }),
    /^regression-kriging output.values.*output.variance.*must not overlap/
  ],
  [
    'publish read/write alias at separate aligned offsets',
    (graph, props) => {
      const shared = createTransientView(graph, 'shared-publish', 'uint32', 68).buffer;
      return {
        output: {
          ...props.output,
          values: graph.createDataView(shared, {format: 'float32', length: 3, byteOffset: 256}),
          status: {code: graph.createDataView(shared, {format: 'uint32', length: 1})}
        }
      };
    },
    /^regression-kriging output.values storage-write and output.status.code storage-read must not share a physical buffer/
  ],
  [
    'model handoff read/write alias at separate aligned offsets',
    (graph, props) => {
      const shared = createTransientView(graph, 'shared-adapter', 'uint32', 68).buffer;
      return {
        output: {
          ...props.output,
          fittedVariogram: graph.createDataView(shared, {
            format: 'float32x4',
            length: 1,
            byteOffset: 256
          }),
          status: {code: graph.createDataView(shared, {format: 'uint32', length: 1})}
        }
      };
    },
    /^regression-kriging output.status.code storage-write and output.fittedVariogram storage-read must not share a physical buffer/
  ],
  [
    'nonscalar code',
    (_graph, props) => ({
      output: {...props.output, status: {code: props.mask}}
    }),
    /^regression-kriging output.status.code must have 1 rows/
  ],
  [
    'unsupported status field',
    (graph, props) => ({
      output: {
        ...props.output,
        status: {
          ...props.output.status,
          complete: createTransientView(graph, 'complete', 'uint32', 1)
        }
      }
    }),
    /^regression-kriging output.status.complete has no writer/
  ]
];

it.each(refusals)('refuses %s at recipe declaration', (_name, patch, message) => {
  const graph = new GPUCommandGraph(device);
  const props = makeProps(graph);
  const invalid = {...props, ...patch(graph, props)};
  expect(() => addRegressionKrigingRecipe(graph, invalid)).toThrow(message);
});

it('declares the sample prefix, query tail, conditional handoff and caller destinations', () => {
  const graph = new GPUCommandGraph(device);
  recordWGSLKernelNodes(graph);
  const props = makeProps(graph);
  const result = addRegressionKrigingRecipe(graph, {...props, model: 'gaussian', neighborCount: 2});
  expect(result.outputs.values).toBe(props.output.values);
  expect(result.outputs.fittedVariogram).toBe(props.output.fittedVariogram);
  expect(result.outputs.status.code).toBe(props.output.status.code);
  expect(result.intermediates.sampleResiduals.length).toBe(4);
  expect(result.intermediates.queryTrend.length).toBe(3);
  expect(result.intermediates.queryTrend.byteOffset).toBe(16);
  expect(result.status.stages.map(({stage}) => stage)).toEqual([
    'ordinary-least-squares',
    'empirical-variogram',
    'variogram-model-fit',
    'residual-model'
  ]);
  const pack = getWGSLKernelNodeRecord(graph, 'regression-kriging-pack-queries');
  expect(pack?.source).toContain('let row = 4u + index');
  expect(pack?.source).toContain('maskOut[maskOutOffset + row] = 0u');
  const adapter = getWGSLKernelNodeRecord(graph, 'regression-kriging-adapt-model');
  expect(adapter?.bindings).toHaveLength(7);
  expect(adapter?.source).toContain('localParameters[localParametersOffset + 4u] = f32(2u)');
  const lookup = getWGSLKernelNodeRecord(graph, 'regression-kriging-internal-sample-sites-lookup');
  expect(lookup?.bindings).toHaveLength(8);
  expect(lookup?.source).toContain('const trendOffset: u32 = 4u;');
  const publish = getWGSLKernelNodeRecord(graph, 'regression-kriging-publish');
  expect(publish?.bindings).toHaveLength(8);
  expect(publish?.source).toContain('let trendBase = trendOffset + 2u * index');
  expect(publish?.source).toContain('variance = kriging[krigingStart + 1u]');
});
