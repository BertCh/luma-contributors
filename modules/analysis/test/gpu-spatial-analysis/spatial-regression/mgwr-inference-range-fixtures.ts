// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {createCPUGraphMemory} from '../segment-intersection/wgsl-graph-executor';
import {GPUMultiscaleGeographicallyWeightedRegression} from '../../../src/gpu-spatial-analysis/spatial-regression/gpu-multiscale-geographically-weighted-regression';
import {createGWRReviewHarness} from './gwr-review-test-utils';

const OVERFLOW_MIDPOINT = 2 ** 128 - 2 ** 103;
const MIDPOINT_RESIDUALS = [8191, 91, 90].map(value => value * 2 ** 51);

export const SUMMARY_RANGE_CASES = [
  ...[
    {name: 'below overflow midpoint', perturbation: -(2 ** 34)},
    {name: 'at overflow midpoint', perturbation: 0},
    {name: 'above overflow midpoint', perturbation: 2 ** 34}
  ].map(({name, perturbation}) => {
    // 8191² + 91² + 90² = 2^26 - 2. The last perturbation is one stored float32 ULP.
    const response = [
      MIDPOINT_RESIDUALS[0],
      MIDPOINT_RESIDUALS[1],
      MIDPOINT_RESIDUALS[2] + perturbation
    ];
    const variance = response.reduce((sum, residual) => sum + residual ** 2, 0);
    return {name, response, variance, status: variance < OVERFLOW_MIDPOINT ? 0 : 2};
  }),
  {
    name: 'overflow midpoint approached from below by an exact residual',
    response: MIDPOINT_RESIDUALS,
    fitted: [1, 0, 0],
    // Exact squaring places this sum 36,888,984,547,791,732,735 below the midpoint.
    variance: 2 ** 128 - 2 ** 104,
    status: 0
  },
  {
    name: 'subnormal midpoint with a distant positive square',
    response: [2 ** -75, 2 ** -140, 0],
    variance: 2 ** -149,
    status: 0
  },
  {
    name: 'smallest subnormal variance',
    response: [2 ** -75, 2 ** -75, 0],
    variance: 2 ** -149,
    status: 0
  },
  {
    name: 'half the smallest subnormal variance',
    response: [2 ** -75, 0, 0],
    variance: 2 ** -150,
    status: 0
  },
  {
    name: 'just above the half-subnormal midpoint',
    // The second square moves the result above the midpoint by less than one
    // significand ULP, so rounding must also account for the second square.
    response: [2 ** -75, 2 ** -90, 0],
    variance: 2 ** -150 + 2 ** -180,
    status: 0
  }
];

export const STANDARD_ERROR_RANGE_CASES = [
  {
    name: 'large derivative',
    response: [2 ** -30, 0, 0],
    derivatives: [0, 2 ** 70, -(2 ** 69)],
    standardError: Math.sqrt(1.25) * 2 ** 40
  },
  {
    name: 'tiny derivative',
    response: [2 ** 40, 0, 0],
    derivatives: [0, 2 ** -80, 0],
    standardError: 2 ** -40
  },
  {
    name: 'subnormal variance',
    response: [2 ** -75, 2 ** -75, 0],
    derivatives: [0, 2 ** 4, 0],
    standardError: 2 ** -70.5
  }
];

export function createInferenceRangeFixture(
  device: Device,
  response: number[],
  derivatives: number[] = [0, 0, 0],
  fitted: number[] = [0, 0, 0]
) {
  const harness = createGWRReviewHarness(device);
  const {graph, record} = harness;
  const memory = createCPUGraphMemory();
  const port = <Format extends 'float32' | 'float32x2' | 'uint32'>(
    format: Format,
    values: ArrayLike<number>
  ) => {
    const view = harness.port(format, values);
    memory.write(view, format === 'uint32' ? Uint32Array.from(values) : Float32Array.from(values));
    return view;
  };
  const output = {
    coefficients: port('float32', new Float32Array(6)),
    fitted: port('float32', fitted),
    status: {codes: port('uint32', [0, 0, 0]), iterationCount: port('uint32', [1])}
  };
  const inference = {
    output: {
      standardErrors: port('float32', new Float32Array(6)),
      effectiveParameters: port('float32', [0, 0]),
      summary: port('float32', [0, 0, 0, 0]),
      status: port('uint32', [0])
    }
  };
  const contributor = new GPUMultiscaleGeographicallyWeightedRegression({
    positions: port('float32x2', new Float32Array(6)),
    predictors: port('float32', [0, 0, 0]),
    predictorCount: 1,
    response: port('float32', response),
    parameters: port('float32', [0, 1, 1]),
    maximumIterations: 1,
    output,
    inference
  });
  const nodes = contributor
    .getCommandNodes(graph)
    .filter(node => node.id.includes('-full-inference-'));
  const smoother = record(nodes[0]).bindings.find(binding => binding.name === 'smoother')!.view;
  // Use an observed trace of two (one residual degree of freedom). The slope derivatives
  // for the first focus can vary independently because the synthetic predictor is zero.
  const values = new Float32Array(18);
  values[0] = 1;
  values[8] = 1;
  derivatives.forEach((derivative, row) => {
    values[row * 2 + 1] = derivative;
  });
  const seed = createWGSLKernelNode(graph, {
    id: 'mgwr-inference-range-seed',
    operation: 'MGWRInferenceRangeFixture',
    invocationCount: values.length,
    bindings: [
      {name: 'values', view: port('float32', values), type: 'f32', access: 'read'},
      {name: 'smoother', view: smoother, type: 'f32', access: 'read_write'}
    ],
    body: 'smoother[smootherOffset + index] = values[valuesOffset + index];'
  });
  return {harness, memory, nodes: [seed, ...nodes], inference: inference.output};
}
