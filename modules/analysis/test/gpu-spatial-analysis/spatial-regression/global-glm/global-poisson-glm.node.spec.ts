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
  computeGlobalPoissonGLMOnCPU,
  CPUGlobalPoissonGLMOperation,
  getGPUGlobalPoissonGLMParameterValues,
  GLOBAL_POISSON_GLM_STATUS,
  GPUGlobalPoissonGLM,
  GPUGlobalPoissonGLMOperation,
  type GlobalPoissonGLMOperationProps,
  type GPUGlobalPoissonGLMProps
} from '../../../../src/gpu-spatial-analysis/spatial-regression/global-glm/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../../utils/gpu-contributor-test-utils';
import {expectGlobalPoissonGLMFixture} from './global-poisson-glm-assertions';
import {
  getGlobalPoissonGLMTestOperationProps,
  GLOBAL_POISSON_GLM_FIXTURES
} from './global-poisson-glm-reference';

function createFixture(rowCount = 4) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let sequence = 0;
  const view = <Format extends 'float32' | 'uint32'>(format: Format, length: number) =>
    createTransientView(graph, `view-${sequence++}`, format, length);
  const props: GPUGlobalPoissonGLMProps = {
    response: view('float32', rowCount),
    predictors: view('float32', 2 * rowCount),
    predictorCount: 2,
    offset: view('float32', rowCount),
    mask: view('uint32', rowCount),
    parameters: view('float32', 1),
    maximumIterations: 3,
    output: {
      coefficients: view('float32', 3),
      fittedMeans: view('float32', rowCount),
      validity: view('uint32', 1),
      status: {
        validCount: view('uint32', 1),
        invalidCount: view('uint32', 1),
        iterationCount: view('uint32', 1),
        converged: view('uint32', 1),
        iterationLimitReached: view('uint32', 1),
        code: view('uint32', 1)
      }
    }
  };
  return {device, graph, props, view};
}

it('names the contributor, malformed views, aliasing and the supported GPU limits', () => {
  const {device, graph, props, view} = createFixture();
  const reject = (overrides: Partial<GPUGlobalPoissonGLMProps>, message: string) =>
    expect(() => new GPUGlobalPoissonGLM({...props, ...overrides})).toThrow(
      `global-poisson-glm ${message}`
    );
  try {
    reject({predictorCount: -1}, 'predictorCount must be an integer in [0, 8]');
    reject({predictorCount: 9}, 'predictorCount must be an integer in [0, 8]');
    reject({maximumIterations: -1}, 'maximumIterations must be an integer in [0, 128]');
    reject({maximumIterations: 129}, 'maximumIterations must be an integer in [0, 128]');
    const buffer = graph.importBuffer({id: 'empty', byteLength: 4, usage: Buffer.STORAGE});
    reject(
      {response: graph.createDataView(buffer, {format: 'float32', length: 0})},
      'response.length must be an integer in [1, 1048576]'
    );
    reject(
      {response: view('float32', 1048577)},
      'response.length must be an integer in [1, 1048576]'
    );
    reject(
      {predictorCount: 0},
      'predictors must be supplied exactly when predictorCount is positive'
    );
    reject(
      {predictors: undefined},
      'predictors must be supplied exactly when predictorCount is positive'
    );
    reject({predictors: view('float32', 7)}, 'predictors must have 8 rows');
    reject({offset: view('float32', 3)}, 'offset must have 4 rows');
    reject({mask: view('uint32', 3)}, 'mask must have 4 rows');
    reject({parameters: view('float32', 2)}, 'parameters must have 1 rows');
    reject({parameters: undefined}, 'parameters must be one packed view');
    reject({output: undefined}, 'output must supply all result views');
    reject(
      {output: {...props.output, status: undefined!}},
      'output.status must supply all status scalars'
    );
    reject(
      {predictors: view('uint32', 8) as unknown as GraphDataView<'float32'>},
      'predictors must be packed'
    );
    reject({mask: view('float32', 4) as unknown as GraphDataView<'uint32'>}, 'mask must be packed');
    reject(
      {output: {...props.output, coefficients: view('float32', 2)}},
      'output.coefficients must have at least 3 rows'
    );
    reject(
      {output: {...props.output, fittedMeans: view('float32', 3)}},
      'output.fittedMeans must have at least 4 rows'
    );
    reject(
      {
        output: {
          ...props.output,
          validity: view('float32', 1) as unknown as GraphDataView<'uint32'>
        }
      },
      'output.validity must be packed'
    );
    reject(
      {output: {...props.output, status: {...props.output.status, code: view('uint32', 2)}}},
      'output.status.code must have 1 rows'
    );
    const status = {...props.output.status, complete: view('uint32', 1)};
    reject({output: {...props.output, status}}, 'output.status.complete has no writer');
    reject(
      {output: {...props.output, fittedMeans: props.response}},
      'outputs must not share buffers with inputs'
    );
    reject(
      {output: {...props.output, coefficients: props.output.fittedMeans}},
      'output.fittedMeans chunk 0 and output.coefficients chunk 0 logical byte ranges must not overlap'
    );
    const sharedStatusBuffer = graph.importBuffer({
      id: 'shared-status',
      usage: Buffer.STORAGE,
      byteLength: 8
    });
    reject(
      {
        output: {
          ...props.output,
          validity: graph.createDataView(sharedStatusBuffer, {format: 'uint32', length: 1}),
          status: {
            ...props.output.status,
            code: graph.createDataView(sharedStatusBuffer, {
              format: 'uint32',
              length: 1,
              byteOffset: 4
            })
          }
        }
      },
      'output.validity chunk 0 and output.status.code chunk 0 aligned binding byte ranges must not overlap'
    );
    expect(
      () => new GPUGlobalPoissonGLM({...props, predictorCount: 0, predictors: undefined})
    ).not.toThrow();
  } finally {
    device.destroy();
  }
});

it('packs the tolerance and refuses out-of-range per-frame settings', () => {
  expect(getGPUGlobalPoissonGLMParameterValues()).toEqual(Float32Array.of(1e-5));
  expect(getGPUGlobalPoissonGLMParameterValues(1e-7)).toEqual(Float32Array.of(1e-7));
  expect(getGPUGlobalPoissonGLMParameterValues(1e-3)).toEqual(Float32Array.of(1e-3));
  expect(getGPUGlobalPoissonGLMParameterValues(Math.fround(1e-3))).toEqual(Float32Array.of(1e-3));
  for (const tolerance of [0, 0.1, NaN, Infinity]) {
    expect(() => getGPUGlobalPoissonGLMParameterValues(tolerance)).toThrow(
      'global-poisson-glm tolerance must be a finite number in'
    );
  }
});

it('keeps the validated shape and emits two barrier-safe reduction levels and gated rounds', () => {
  const {device, graph, props, view} = createFixture(257);
  try {
    const contributor = new GPUGlobalPoissonGLM(props);
    const originalCode = props.output.status.code;
    props.predictorCount = 8;
    props.maximumIterations = 0;
    props.output.status.code = view('uint32', 1);
    expect(contributor.props.output.status.code).toBe(originalCode);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBe(32);
    expect(nodes.length).toBe(contributor.estimatedCommandNodeCount);
    expect(nodes.filter(node => node.condition?.source === 'gpu')).toHaveLength(18);
    const sources = getParsedKernelSources(nodes);
    expect(sources.get('global-poisson-glm-iteration-0-rows')).toContain('row * 2u + column - 1u');
    expect(sources.get('global-poisson-glm-iteration-0-information-0')).toContain('row < 257u');
    expect(sources.get('global-poisson-glm-iteration-0-information-1')).toContain('row < 2u');
    expect(sources.get('global-poisson-glm-iteration-0-information-1')).toContain(
      'workgroupBarrier();'
    );
    // Ten information fields: two leaf tiles, then one merge tile. Step reduction has two fields.
    for (const [suffix, invocationCount, gateSlot] of [
      ['information-0', 2 * 10 * 256, 2],
      ['information-1', 10 * 256, 3],
      ['step-0', 2 * 2 * 256, 4],
      ['step-1', 2 * 256, 5]
    ] as const) {
      const nodeId = `global-poisson-glm-iteration-0-${suffix}`;
      expect(sources.constantsById.get(nodeId)?.['INVOCATION_COUNT']).toBe(invocationCount);
      expect(nodes.find(node => node.id === nodeId)?.condition).toMatchObject({
        source: 'gpu',
        mode: 'indirect',
        byteOffset: gateSlot * 12
      });
    }
    expect(sources.get('global-poisson-glm-iteration-0-solve')).toContain('factorDenseCholesky_3(');
    expect(sources.get('global-poisson-glm-iteration-0-advance')).toContain(
      'dispatch[dispatchOffset] == 0u'
    );
    expect(sources.get('global-poisson-glm-check-final-rank')).toContain('factorDenseCholesky_3(');
    const wrongGraph = new GPUCommandGraph(device);
    expect(() => contributor.getCommandNodes(wrongGraph)).toThrow(
      'global-poisson-glm views must belong to the target graph'
    );
  } finally {
    device.destroy();
  }
});

it('preflights graph names and CPU-only shape bounds', () => {
  const fixture = GLOBAL_POISSON_GLM_FIXTURES[0];
  const props = getGlobalPoissonGLMTestOperationProps(fixture.input, fixture.options);
  for (const Operation of [GPUGlobalPoissonGLMOperation, CPUGlobalPoissonGLMOperation]) {
    const reject = (overrides: Partial<GlobalPoissonGLMOperationProps>, message: string) =>
      expect(() => new Operation({...props, ...overrides})).toThrow(
        `global-poisson-glm ${message}`
      );
    reject({response: ''}, 'inputs.response must be a non-empty graph value name');
    reject(
      {output: {...props.output, validity: 'response'}},
      'outputs.validity must name a graph value'
    );
    reject(
      {output: {...props.output, fittedMeans: ''}},
      'outputs.fittedMeans.value must be a non-empty graph value name'
    );
    reject(
      {output: {...props.output, status: undefined!}},
      'output.status must supply all status graph value names'
    );
  }
  const cpuShape = {...props, predictorCount: 9, maximumIterations: 129};
  expect(() => new CPUGlobalPoissonGLMOperation(cpuShape)).not.toThrow();
  expect(() => new GPUGlobalPoissonGLMOperation(cpuShape)).toThrow(
    'global-poisson-glm predictorCount'
  );
  expect(() => new CPUGlobalPoissonGLMOperation({...props, predictorCount: 65})).toThrow(
    'global-poisson-glm predictorCount must be an integer in [0, 64]'
  );
});

it('checks binary64 typed-array lengths and requires a design only when needed', () => {
  const {input, options} = GLOBAL_POISSON_GLM_FIXTURES[0];
  for (const [overrides, message] of [
    [
      {predictors: undefined},
      'predictors must be supplied exactly when predictorCount is positive'
    ],
    [{predictors: Float32Array.of(1)}, 'predictors must have 26 rows'],
    [{offset: Float32Array.of(1)}, 'offset must have 13 rows'],
    [{mask: Uint32Array.of(1)}, 'mask must have 13 rows'],
    [{parameters: Float32Array.of(1, 2)}, 'parameters must have 1 rows']
  ] as const) {
    expect(() => computeGlobalPoissonGLMOnCPU({...input, ...overrides}, options)).toThrow(
      `global-poisson-glm ${message}`
    );
  }
});

it.each(GLOBAL_POISSON_GLM_FIXTURES)('binary64 oracle comparison: $name', fixture => {
  const result = computeGlobalPoissonGLMOnCPU(fixture.input, fixture.options);
  expectGlobalPoissonGLMFixture(result, fixture, 2e-6);
});

it('rejects an exact constant column even when its uncentered Gram pivot can round positive', () => {
  const rowCount = 8192;
  const result = computeGlobalPoissonGLMOnCPU(
    {
      response: new Float32Array(rowCount).fill(1),
      predictors: new Float32Array(rowCount).fill(1 + 7 * 2 ** -23),
      parameters: getGPUGlobalPoissonGLMParameterValues()
    },
    {predictorCount: 1, maximumIterations: 4}
  );
  expect(result.code[0]).toBe(GLOBAL_POISSON_GLM_STATUS.RANK_DEFICIENT);
  expect(result.validCount[0]).toBe(rowCount);
  expect(result.validity[0]).toBe(0);
  expect(result.iterationCount[0]).toBe(0);
  expect(result.converged[0]).toBe(0);
  expect(result.coefficients.every(Number.isNaN)).toBe(true);
  expect(result.fittedMeans.every(Number.isNaN)).toBe(true);
});

it('withholds a binary64 fit when the published intercept and slope cannot reproduce its means', () => {
  // The exact coefficients have magnitude about 726817. Binary32 spacing there is 1/16.
  // At predictor one, their sum cannot reproduce the target log mean log(2) within tolerance.
  const result = computeGlobalPoissonGLMOnCPU(
    {
      response: Float32Array.of(2, 4),
      predictors: Float32Array.of(1, 1 + 2 ** -20),
      parameters: getGPUGlobalPoissonGLMParameterValues()
    },
    {predictorCount: 1, maximumIterations: 16}
  );
  expect(result.code[0]).toBe(GLOBAL_POISSON_GLM_STATUS.COEFFICIENT_PRECISION_LOSS);
  expect(result.validCount[0]).toBe(2);
  expect(result.iterationCount[0]).toBeGreaterThan(1);
  expect(result.validity[0]).toBe(0);
  expect(result.converged[0]).toBe(0);
  expect(result.iterationLimitReached[0]).toBe(0);
  expect(result.coefficients.every(Number.isNaN)).toBe(true);
  expect(result.fittedMeans.every(Number.isNaN)).toBe(true);
});
