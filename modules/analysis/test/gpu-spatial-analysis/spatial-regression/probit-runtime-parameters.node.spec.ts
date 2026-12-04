// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {CPUProbitRegressionOperation} from '../../../src/gpu-spatial-analysis/spatial-regression/cpu-probit-regression-operation';
import {
  GPUProbitRegression,
  type GPUProbitRegressionProps
} from '../../../src/gpu-spatial-analysis/spatial-regression/gpu-probit-regression';
import {GPUProbitRegressionOperation} from '../../../src/gpu-spatial-analysis/spatial-regression/gpu-probit-regression-operation';
import {
  getGPUProbitRegressionParameterValues,
  GPU_PROBIT_REGRESSION_PARAMETER_LENGTH
} from '../../../src/gpu-spatial-analysis/spatial-regression/probit-regression-parameters';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  createProbitRuntimeInput,
  createProbitRuntimeOperationProps,
  PROBIT_RUNTIME_TIGHT_TOLERANCE,
  solveProbitRuntimeReference
} from './probit-runtime-parameters-reference';
import {constructRegressionOperationContributor} from './regression-operation-test-utils';

function createProps(graph: GPUCommandGraph): GPUProbitRegressionProps {
  const view = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, name, format, length);
  return {
    predictors: view('predictors', 'float32', 50),
    predictorCount: 1,
    response: view('response', 'float32', 50),
    maximumIterations: 2,
    output: {
      coefficients: view('coefficients', 'float32', 2),
      standardErrors: view('standard-errors', 'float32', 2),
      fitted: view('fitted', 'float32', 50),
      marginalEffects: view('marginal-effects', 'float32', 1),
      summary: view('summary', 'float32', 4),
      status: view('status', 'uint32', 1)
    }
  };
}

it('packs the default, capped and tight thresholds and floors before GPU comparison', () => {
  expect(GPU_PROBIT_REGRESSION_PARAMETER_LENGTH).toBe(1);
  expect(getGPUProbitRegressionParameterValues()).toEqual(Float32Array.of(1e-5));
  for (const [tolerance, threshold] of [
    [1e-2, 1e-5],
    [PROBIT_RUNTIME_TIGHT_TOLERANCE, PROBIT_RUNTIME_TIGHT_TOLERANCE],
    [Number.MIN_VALUE, 2 ** -126]
  ]) {
    expect(getGPUProbitRegressionParameterValues({tolerance})).toEqual(Float32Array.of(threshold));
  }
});

it('rejects unsupported tolerance requests with the existing message even when a view is supplied', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createProps(graph);
    const parameters = createTransientView(graph, 'parameters', 'float32', 1);
    for (const tolerance of [0, -1, NaN, Infinity, -Infinity, 0.010000000000000002]) {
      const message = `probit-regression tolerance must be a positive finite number at most 0.01; received ${tolerance}`;
      expect(() => getGPUProbitRegressionParameterValues({tolerance})).toThrow(message);
      expect(() => new GPUProbitRegression({...props, parameters, tolerance})).toThrow(message);
    }
  } finally {
    device.destroy();
  }
});

it('rejects the wrong parameter layout, output aliases and foreign graph views', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = {...createProps(graph), id: 'runtime-probit-validation'};
    const wrongFormat = createTransientView(graph, 'integer-parameters', 'uint32', 1);
    expect(
      () =>
        new GPUProbitRegression({
          ...props,
          parameters: wrongFormat as unknown as GPUProbitRegressionProps['parameters']
        })
    ).toThrow(
      'runtime-probit-validation parameters must be packed, uint32-aligned float32 GPU data; received uint32'
    );
    const wrongLength = createTransientView(graph, 'long-parameters', 'float32', 2);
    expect(() => new GPUProbitRegression({...props, parameters: wrongLength})).toThrow(
      'runtime-probit-validation parameters must have 1 rows'
    );
    expect(
      () => new GPUProbitRegression({...props, parameters: props.output.marginalEffects})
    ).toThrow(
      'runtime-probit-validation outputs must not share buffers with inputs: outputs[3] conflicts with parameters'
    );
    const foreignGraph = new GPUCommandGraph(device);
    const parameters = createTransientView(foreignGraph, 'foreign-parameters', 'float32', 1);
    const contributor = new GPUProbitRegression({...props, parameters});
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      'runtime-probit-validation parameters views must belong to the target graph'
    );
  } finally {
    device.destroy();
  }
});

it('snapshots the view and binds one runtime threshold to both convergence comparisons', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createProps(graph);
    const parameters = createTransientView(graph, 'parameters', 'float32', 1);
    let currentParameters = parameters;
    const contributor = new GPUProbitRegression({
      ...props,
      get parameters() {
        return currentParameters;
      }
    });
    currentParameters = createTransientView(graph, 'replacement', 'float32', 2);
    expect(contributor.props.parameters).toBe(parameters);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    const kernels = getGPUCommandNodeKernelSources(nodes);
    const readers = kernels.filter(kernel =>
      kernel.source.includes('var<storage, read> parameters: array<f32>;')
    );
    expect(readers.map(kernel => kernel.id)).toEqual([
      'probit-regression-iteration-0-decide',
      'probit-regression-iteration-1-decide'
    ]);
    for (const reader of readers) {
      expect(reader.source).toContain('parameters[parametersOffset]');
      expect(reader.source).toContain('clamp(parameterTolerance,');
      expect(reader.source).toContain(
        'getProbitStepVerdict(scale, direction, candidate, convergenceTolerance)'
      );
    }
  } finally {
    device.destroy();
  }
});

it('captures the named parameter port and requires one float32 row in both operation forms', async () => {
  const fixture = createProbitRuntimeOperationProps();
  for (const Operation of [GPUProbitRegressionOperation, CPUProbitRegressionOperation]) {
    expect(() => new Operation({...fixture, parameters: ''})).toThrow(
      'named-probit-runtime inputs.parameters must be a non-empty graph value name'
    );
  }
  let parameterName = fixture.parameters;
  const props = {
    ...fixture,
    get parameters() {
      return parameterName;
    }
  };
  const gpuOperation = new GPUProbitRegressionOperation(props);
  const cpuOperation = new CPUProbitRegressionOperation(props);
  parameterName = 'replacement';
  expect(gpuOperation.inputs['parameters']).toBe('fit-settings');
  expect(cpuOperation.inputs['parameters']).toBe('fit-settings');

  const dataShape = {format: 'float32' as const, length: fixture.rowCount};
  const shapes = {predictors: dataShape, response: dataShape};
  expect(
    constructRegressionOperationContributor(gpuOperation, {
      ...shapes,
      parameters: {format: 'float32', length: 1}
    })
  ).toHaveProperty('props.parameters.length', 1);
  expect(() =>
    constructRegressionOperationContributor(gpuOperation, {
      ...shapes,
      parameters: {format: 'float32', length: 2}
    })
  ).toThrow('named-probit-runtime parameters must have 1 rows');

  const vector = <Format extends 'float32' | 'uint32'>(
    format: Format,
    values: Float32Array | Uint32Array
  ) => ({
    format,
    length: values.length,
    chunks: [{values, length: values.length}],
    pack: () => values
  });
  const {predictors, response} = createProbitRuntimeInput();
  const inputs = {
    predictors: vector('float32', predictors),
    response: vector('float32', response)
  };
  await expect(async () =>
    cpuOperation.execute({
      inputs: {...inputs, parameters: vector('float32', Float32Array.of(0, 0))}
    })
  ).rejects.toThrow('named-probit-runtime parameters must have 1 rows');
  await expect(async () =>
    cpuOperation.execute({inputs: {...inputs, parameters: vector('uint32', Uint32Array.of(0))}})
  ).rejects.toThrow('named-probit-runtime input "parameters" must be float32, not uint32');
});

it('distinguishes capped convergence, tight exhaustion and a wrongly uncapped early stop', () => {
  const capped = solveProbitRuntimeReference(1e-5);
  expect(capped.status).toEqual([0]);
  expect(capped.summary[3]).toBe(5);
  expect(capped.coefficients[1]).toBeCloseTo(1.405071560309633, 9);
  expect(capped.fitted[0]).toBeCloseTo(0.08, 9);
  expect(capped.fitted[25]).toBeCloseTo(0.92, 9);
  expect(capped.summary[1]).toBeCloseTo(46 * Math.log(0.92) + 4 * Math.log(0.08), 9);
  expect(capped.standardErrors[0]).toBeGreaterThan(0);

  const tight = solveProbitRuntimeReference(PROBIT_RUNTIME_TIGHT_TOLERANCE);
  expect(tight.status).toEqual([3]);
  expect(tight.summary).toEqual(capped.summary);
  expect(tight.coefficients).toEqual(capped.coefficients);
  expect(tight.standardErrors.every(Number.isNaN)).toBe(true);

  const uncapped = solveProbitRuntimeReference(1e-2);
  expect(uncapped.status).toEqual([0]);
  expect(uncapped.summary[3]).toBe(4);
});
