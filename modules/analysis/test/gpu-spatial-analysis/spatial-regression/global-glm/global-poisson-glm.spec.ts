// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../../src/analysis-core/kernels/gpu-contributor-utils';
import {getGLMFieldReductionNodes} from '../../../../src/analysis-core/kernels/glm-field-reduction';
import {
  CPUGlobalPoissonGLMOperation,
  getGPUGlobalPoissonGLMParameterValues,
  GPUGlobalPoissonGLM,
  GPUGlobalPoissonGLMOperation
} from '../../../../src/gpu-spatial-analysis/spatial-regression/global-glm/index';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../../utils/gpu-contributor-test-utils';
import {
  runOperationGraph,
  type OperationGraphInput
} from '../../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../../utils/require-test-device';
import {
  expectGlobalPoissonGLMFixture,
  expectGlobalPoissonGLMVector
} from './global-poisson-glm-assertions';
import {
  getGlobalPoissonGLMTestOperationProps,
  GLOBAL_POISSON_GLM_FIXTURES
} from './global-poisson-glm-reference';

it.each(
  GLOBAL_POISSON_GLM_FIXTURES
)('GPU and CPU graph operations against the oracle: $name', async fixture => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {input, options} = fixture;
  const props = getGlobalPoissonGLMTestOperationProps(input, options);
  const inputs: {
    response: OperationGraphInput;
    parameters: OperationGraphInput;
    predictors?: OperationGraphInput;
    offset?: OperationGraphInput;
    mask?: OperationGraphInput;
  } = {
    response: {format: 'float32', values: input.response},
    parameters: {format: 'float32', values: input.parameters}
  };
  if (input.predictors !== undefined)
    inputs.predictors = {format: 'float32', values: input.predictors};
  if (input.offset !== undefined) inputs.offset = {format: 'float32', values: input.offset};
  if (input.mask !== undefined) inputs.mask = {format: 'uint32', values: input.mask};
  const outputs = ['fittedMeans', 'coefficients', 'validity', ...Object.keys(props.output.status)];
  const gpu = await runOperationGraph(device, {
    inputs,
    operations: [new GPUGlobalPoissonGLMOperation(props)],
    outputs
  });
  const cpu = await runOperationGraph(device, {
    inputs,
    operations: [new CPUGlobalPoissonGLMOperation(props)],
    outputs
  });
  // Use a combined absolute/relative bound of tolerance * max(1, abs(expected)).
  expectGlobalPoissonGLMFixture(cpu, fixture, 2e-6);
  expectGlobalPoissonGLMFixture(
    gpu,
    {...fixture, expected: fixture.expectedGPU ?? fixture.expected},
    5e-5
  );
  if (fixture.expectedGPU) return;
  expectGlobalPoissonGLMVector(gpu['coefficients'], cpu['coefficients'], 5e-5);
  expectGlobalPoissonGLMVector(gpu['fittedMeans'], cpu['fittedMeans'], 5e-5);
  for (const port of [
    'validity',
    'code',
    'validCount',
    'invalidCount',
    'converged',
    'iterationLimitReached'
  ]) {
    expect(Array.from(gpu[port]), port).toEqual(Array.from(cpu[port]));
  }
});

it('reduces two negative maxima with a partial tile and a caller-supplied neutral value', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const output = createOutputBuffer(device, 2);
  try {
    const firstPartials = createTransientView(graph, 'first-partials', 'float32', 4);
    const totals = importGraphBuffer(graph, 'totals', output, 'float32', 2);
    graph.add({
      getCommandNodes: commandGraph =>
        getGLMFieldReductionNodes(commandGraph, {
          id: 'negative-maxima',
          operation: 'GPUGlobalPoissonGLM',
          rowCount: 257,
          fieldCount: 2,
          partials: [firstPartials, totals],
          leafBindings: [],
          leafDeclarations: '',
          // Tile 0 contributes [-5, -3] and tile 1 contributes [-2, -8].
          leafExpression: /* wgsl */ `select(
            select(-5.0, -3.0, field == 1u),
            select(-2.0, -8.0, field == 1u),
            row == 256u
          )`,
          reduction: 'max',
          neutralValue: '-60.0'
        })
    });
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled, undefined);
      expect(await readFloat32(output, 2)).toEqual([-2, -3]);
    } finally {
      compiled.destroy();
    }
  } finally {
    output.destroy();
  }
});

it('replays success, all-zero, invalid parameters and changed offsets without stale results', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const bind = <Format extends 'float32' | 'uint32'>(
    name: string,
    values: Float32Array | Uint32Array,
    format: Format
  ) => {
    const buffer = createOutputBuffer(device, values.length);
    buffers.push(buffer);
    buffer.write(values);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, values.length)};
  };
  const scalar = (name: string) => bind(name, Uint32Array.of(99), 'uint32');
  const response = bind('response', Float32Array.of(0, 1, 8), 'float32');
  const offset = bind('offset', Float32Array.of(0, Math.log(2), Math.log(3)), 'float32');
  const parameters = bind('parameters', getGPUGlobalPoissonGLMParameterValues(), 'float32');
  const fittedMeans = bind('fitted-means', Float32Array.of(-1, -1, -1, -99), 'float32');
  const coefficients = bind('coefficients', Float32Array.of(-1, -99), 'float32');
  const validity = scalar('validity');
  const status = {
    code: scalar('code'),
    validCount: scalar('valid-count'),
    invalidCount: scalar('invalid-count'),
    iterationCount: scalar('iteration-count'),
    converged: scalar('converged'),
    iterationLimitReached: scalar('iteration-limit-reached')
  };

  try {
    graph.add(
      new GPUGlobalPoissonGLM({
        response: response.view,
        offset: offset.view,
        predictorCount: 0,
        parameters: parameters.view,
        maximumIterations: 4,
        output: {
          fittedMeans: fittedMeans.view,
          coefficients: coefficients.view,
          validity: validity.view,
          status: {
            code: status.code.view,
            validCount: status.validCount.view,
            invalidCount: status.invalidCount.view,
            iterationCount: status.iterationCount.view,
            converged: status.converged.view,
            iterationLimitReached: status.iterationLimitReached.view
          }
        }
      })
    );
    const compiled = graph.compile();
    try {
      for (const scenario of [
        {
          code: 0,
          response: [0, 1, 8],
          exposures: [1, 2, 3],
          coefficient: Math.log(1.5),
          means: [1.5, 3, 4.5]
        },
        {
          code: 2,
          response: [0, 0, 0],
          exposures: [1, 2, 3],
          coefficient: NaN,
          means: [NaN, NaN, NaN]
        },
        {
          code: 5,
          response: [0, 1, 8],
          exposures: [1, 2, 3],
          coefficient: NaN,
          means: [NaN, NaN, NaN]
        },
        {code: 0, response: [0, 1, 8], exposures: [3, 2, 4], coefficient: 0, means: [3, 2, 4]}
      ]) {
        response.buffer.write(Float32Array.from(scenario.response));
        offset.buffer.write(Float32Array.from(scenario.exposures, value => Math.log(value)));
        parameters.buffer.write(Float32Array.of(scenario.code === 5 ? NaN : 1e-5));
        submitGraph(device, compiled, undefined);

        const means = await readFloat32(fittedMeans.buffer, 4);
        expect(means[3]).toBe(-99);
        expectGlobalPoissonGLMVector(means.slice(0, 3), scenario.means, 3e-5);
        const estimate = await readFloat32(coefficients.buffer, 2);
        expect(estimate[1]).toBe(-99);
        expectGlobalPoissonGLMVector(estimate.slice(0, 1), [scenario.coefficient], 3e-5);
        const usable = Number(scenario.code === 0);
        expect(Array.from(await readUint32(validity.buffer, 1))).toEqual([usable]);
        expect(Array.from(await readUint32(status.code.buffer, 1))).toEqual([scenario.code]);
        expect(Array.from(await readUint32(status.validCount.buffer, 1))).toEqual([3]);
        expect(Array.from(await readUint32(status.invalidCount.buffer, 1))).toEqual([0]);
        expect(Array.from(await readUint32(status.iterationCount.buffer, 1))).toEqual([usable]);
        expect(Array.from(await readUint32(status.converged.buffer, 1))).toEqual([usable]);
        expect(Array.from(await readUint32(status.iterationLimitReached.buffer, 1))).toEqual([0]);
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }
});
