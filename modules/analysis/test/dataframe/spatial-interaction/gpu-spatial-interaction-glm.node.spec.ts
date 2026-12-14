// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPUSpatialInteractionGLM,
  getGPUSpatialInteractionGLMParameterValues,
  type GPUSpatialInteractionGLMProps
} from '../../../src/dataframe-analysis/spatial-interaction/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  fitInteractionGLMOnCPU,
  INTERACTION_CELLS,
  INTERACTION_OFFSETS
} from './spatial-interaction-glm-oracle';

function createFixture(pairCount = 4) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let sequence = 0;
  const view = <Format extends 'float32' | 'uint32'>(format: Format, length: number) =>
    createTransientView(graph, `interaction-view-${sequence++}`, format, length);
  const props: GPUSpatialInteractionGLMProps = {
    family: 'negative-binomial',
    flows: view('float32', pairCount),
    covariateCount: 2,
    covariates: view('float32', pairCount * 2),
    offset: view('float32', pairCount),
    pairState: view('uint32', pairCount),
    parameters: view('float32', 2),
    maximumIterations: 3,
    output: {
      predictions: view('float32', pairCount),
      coefficients: view('float32', 3),
      coefficientStandardErrors: view('float32', 3),
      validity: view('uint32', 1),
      status: {
        validCount: view('uint32', 1),
        invalidCount: view('uint32', 1),
        iterationCount: view('uint32', 1),
        converged: view('uint32', 1),
        iterationLimitReached: view('uint32', 1)
      }
    }
  };
  return {device, graph, props, view};
}

it('checks count, family, budget, and packed view limits during construction', () => {
  const {device, graph, props, view} = createFixture();
  const reject = (overrides: Partial<GPUSpatialInteractionGLMProps>, message: string) =>
    expect(() => new GPUSpatialInteractionGLM({...props, ...overrides})).toThrow(
      `spatial-interaction-glm ${message}`
    );
  try {
    reject({family: 'gaussian' as 'poisson'}, 'family must be poisson or negative-binomial');
    reject({covariateCount: 0}, 'covariateCount must be an integer in [1, 8]');
    reject({covariateCount: 9}, 'covariateCount must be an integer in [1, 8]');
    reject({maximumIterations: -1}, 'maximumIterations must be an integer in [0, 128]');
    reject({maximumIterations: 129}, 'maximumIterations must be an integer in [0, 128]');
    reject({output: undefined}, 'output must supply all result views');
    const emptyBuffer = graph.importBuffer({id: 'empty', byteLength: 4, usage: Buffer.STORAGE});
    reject(
      {flows: graph.createDataView(emptyBuffer, {format: 'float32', length: 0})},
      'flows.length must be an integer in [1, 1048576]'
    );
    reject({flows: view('float32', 1048577)}, 'flows.length must be an integer in [1, 1048576]');
    reject({covariates: view('float32', 7)}, 'covariates must have 8 rows');
    reject(
      {covariates: view('uint32', 8) as unknown as GraphDataView<'float32'>},
      'covariates must be packed'
    );
    reject({offset: view('float32', 3)}, 'offset must have 4 rows');
    reject({pairState: view('uint32', 3)}, 'pairState must have 4 rows');
    reject({parameters: view('float32', 1)}, 'parameters must have 2 rows');
    reject(
      {output: {...props.output, predictions: view('float32', 3)}},
      'output.predictions must have at least 4 rows'
    );
    reject(
      {output: {...props.output, coefficients: view('float32', 2)}},
      'output.coefficients must have at least 3 rows'
    );
    reject(
      {output: {...props.output, coefficientStandardErrors: view('float32', 2)}},
      'output.coefficientStandardErrors must have at least 3 rows'
    );
    reject(
      {output: {...props.output, validity: view('uint32', 2)}},
      'output.validity must have 1 rows'
    );
    reject(
      {output: {...props.output, status: {...props.output.status, converged: view('uint32', 2)}}},
      'output.status.converged must have 1 rows'
    );
    const status = {...props.output.status, complete: view('uint32', 1)};
    reject({output: {...props.output, status}}, 'output.status.complete has no writer');
    reject(
      {output: {...props.output, predictions: props.flows}},
      'outputs must not share buffers with inputs'
    );
    reject(
      {output: {...props.output, coefficientStandardErrors: props.output.coefficients}},
      'output.coefficients chunk 0 and output.coefficientStandardErrors chunk 0 logical byte ranges must not overlap'
    );
  } finally {
    device.destroy();
  }
});

it('identifies the contributor in both input and output format refusals', () => {
  const {device, props, view} = createFixture();
  try {
    const wrongCovariates = view('uint32', 8) as unknown as GraphDataView<'float32'>;
    const wrongValidity = view('float32', 1) as unknown as GraphDataView<'uint32'>;
    const identity = {
      id: 'custom-fit',
      contributor: 'GPUSpatialInteractionGLM',
      code: 'VIEW_FORMAT'
    };
    expect(
      () => new GPUSpatialInteractionGLM({...props, id: identity.id, covariates: wrongCovariates})
    ).toThrow(expect.objectContaining({...identity, path: 'covariates'}));
    expect(
      () =>
        new GPUSpatialInteractionGLM({
          ...props,
          id: identity.id,
          output: {...props.output, validity: wrongValidity}
        })
    ).toThrow(expect.objectContaining({...identity, path: 'output.validity'}));
  } finally {
    device.destroy();
  }
});

it('accepts disjoint outputs in separate dispatches and rejects co-bound aligned overlaps', () => {
  const {device, graph, props} = createFixture();
  try {
    const buffer = graph.importBuffer({id: 'shared-output', byteLength: 28, usage: Buffer.STORAGE});
    const coefficients = graph.createDataView(buffer, {format: 'float32', length: 3});
    const predictions = graph.createDataView(buffer, {
      format: 'float32',
      length: 4,
      byteOffset: 12
    });
    expect(
      () =>
        new GPUSpatialInteractionGLM({
          ...props,
          output: {...props.output, coefficients, predictions}
        })
    ).not.toThrow();

    const coefficientStandardErrors = graph.createDataView(buffer, {
      format: 'float32',
      length: 3,
      byteOffset: 12
    });
    expect(
      () =>
        new GPUSpatialInteractionGLM({
          ...props,
          output: {...props.output, coefficients, coefficientStandardErrors}
        })
    ).toThrow(
      'output.coefficients chunk 0 and output.coefficientStandardErrors chunk 0 aligned binding byte ranges must not overlap'
    );

    const validity = graph.createDataView(buffer, {format: 'uint32', length: 1});
    const converged = graph.createDataView(buffer, {format: 'uint32', length: 1, byteOffset: 4});
    expect(
      () =>
        new GPUSpatialInteractionGLM({
          ...props,
          output: {...props.output, validity, status: {...props.output.status, converged}}
        })
    ).toThrow(
      'output.validity chunk 0 and output.status.converged chunk 0 aligned binding byte ranges must not overlap'
    );
  } finally {
    device.destroy();
  }
});

it('packs the f32 tolerance and fixed dispersion and refuses out-of-range values', () => {
  expect(Array.from(getGPUSpatialInteractionGLMParameterValues('poisson'))).toEqual([
    Math.fround(1e-5),
    0
  ]);
  expect(
    Array.from(getGPUSpatialInteractionGLMParameterValues('negative-binomial', {dispersion: 0.5}))
  ).toEqual([Math.fround(1e-5), 0.5]);
  expect(() => getGPUSpatialInteractionGLMParameterValues('poisson', {tolerance: 0})).toThrow(
    'spatial-interaction-glm tolerance must be a finite number in'
  );
  expect(() => getGPUSpatialInteractionGLMParameterValues('poisson', {tolerance: 1})).toThrow(
    'spatial-interaction-glm tolerance must be a finite number in'
  );
  expect(getGPUSpatialInteractionGLMParameterValues('poisson', {tolerance: 1e-3})[0]).toBe(
    Math.fround(1e-3)
  );
  expect(() => getGPUSpatialInteractionGLMParameterValues('poisson', {dispersion: 0.5})).toThrow(
    'spatial-interaction-glm dispersion must be a finite number in [0, 0]'
  );
  expect(() =>
    getGPUSpatialInteractionGLMParameterValues('negative-binomial', {dispersion: 0})
  ).toThrow('spatial-interaction-glm dispersion must be a finite number in');
});

it('snapshots all bindings and emits fixed trees and indirect scoring passes within the node estimate', () => {
  const {device, graph, props, view} = createFixture(257);
  try {
    const contributor = new GPUSpatialInteractionGLM(props);
    const originalStatus = props.output.status.converged;
    props.covariateCount = 8;
    props.family = 'poisson';
    props.maximumIterations = 0;
    props.output.status.converged = view('uint32', 1);
    expect(contributor.props.output.status.converged).toBe(originalStatus);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBe(contributor.estimatedCommandNodeCount);
    expect(nodes.filter(node => node.condition?.source === 'gpu')).toHaveLength(18);
    const sources = getParsedKernelSources(nodes);
    const initialize = sources.get('spatial-interaction-glm-initialize');
    expect(initialize).toContain('const DIRECTION_START: u32 = 3u;');
    expect(initialize).toContain('const FIT_VALIDITY: u32 = 6u;');
    expect(initialize).toContain('const INVALID_COUNT: u32 = 10u;');
    expect(sources.get('spatial-interaction-glm-iteration-0-rows')).toContain(
      'let denominator = 1.0 + dispersion * mean;'
    );
    expect(sources.get('spatial-interaction-glm-iteration-0-information-0')).toContain(
      'const COVARIATE_COUNT: u32 = 2u;'
    );
    expect(sources.get('spatial-interaction-glm-iteration-0-information-1')).toContain(
      'workgroupBarrier();'
    );
    const step = sources.get('spatial-interaction-glm-iteration-0-step-0');
    expect(step).toContain('if (field == 2u)');
    expect(step).not.toContain('bitcast<f32>(0x7f800000u)');
    expect(sources.get('spatial-interaction-glm-iteration-0-advance')).toContain(
      'if (totals[totalsOffset + 2u] != 0.0)'
    );
    expect(sources.get('spatial-interaction-glm-finalize')).toContain(
      'getDenseCholeskyInverseDiagonal_3'
    );
  } finally {
    device.destroy();
  }
});

it.each([
  [
    {maxStorageBufferBindingSize: 4096},
    'row statistics needs 4112 bytes in one binding (limit 4096)'
  ],
  [{maxBufferSize: 4096}, 'row statistics bytes must be at most 4096'],
  [{maxComputeInvocationsPerWorkgroup: 128}, 'workgroupSize must be at most 128'],
  [{maxComputeWorkgroupStorageSize: 512}, 'reduction workgroup storage bytes must be at most 512'],
  [{maxStorageBuffersPerShaderStage: 6}, 'storage bindings per shader stage must be at most 6'],
  [{maxComputeWorkgroupsPerDimension: 1}, 'requires 9 workgroups, exceeding the 3D dispatch limit']
] as const)('refuses device limits without reserving fit scratch (%j)', (limits, message) => {
  const {device, graph, props} = createFixture(257);
  try {
    Object.assign(device.limits, limits);
    const fit = new GPUSpatialInteractionGLM(props);
    expect(() => fit.getCommandNodes(graph)).toThrow(`spatial-interaction-glm ${message}`);
    expect(() =>
      createTransientView(graph, 'spatial-interaction-glm-fit-state', 'float32', 1)
    ).not.toThrow();
  } finally {
    device.destroy();
  }
});

it('matches the hand-derived Poisson margin fit and NB2 optimum and uncertainty', () => {
  const poisson = fitInteractionGLMOnCPU(INTERACTION_CELLS);
  const negativeBinomial = fitInteractionGLMOnCPU(INTERACTION_CELLS, 0.5);
  [30, 100, 126, 420].forEach((product, index) => {
    expect(poisson.predictions[index]).toBeCloseTo(product / 26, 7);
  });
  [2, 4, 6, 12].forEach((mean, index) => {
    expect(negativeBinomial.predictions[index]).toBeCloseTo(mean, 7);
  });
  // Project diagonal saturated-cell covariances [1, 3/4, 2/3, 7/12] onto the
  // additive log-linear model with contrast [1, -1, -1, 1]. Their sum is 3.
  [2 / 3, 35 / 48, 20 / 27].forEach((variance, column) => {
    expect(negativeBinomial.standardErrors[column] ** 2).toBeCloseTo(variance, 7);
  });
  const offsets = fitInteractionGLMOnCPU(INTERACTION_OFFSETS);
  [4, 4, 6, 24, 4].forEach((mean, index) => {
    expect(offsets.predictions[index]).toBeCloseTo(mean, 7);
  });
});
