// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import type {GPUEnsembleCMAESProps} from '../../../src/analysis-core/cma-es/gpu-ensemble-cma-es';
import type {GPUEnsembleCMAESModel} from '../../../src/analysis-core/cma-es/gpu-ensemble-cma-es-batch';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {createOutputBuffer} from '../../utils/gpu-contributor-test-utils';

export const SENTINEL = 619;

export function createSearchOutput(parameterCount: number) {
  return {
    parameters: new Float32Array(parameterCount + 1).fill(SENTINEL),
    score: Float32Array.of(SENTINEL)
  };
}

export function createSearchFixture(
  device: Device,
  initialParameters: readonly number[],
  populationSize: number
) {
  const batch = {
    parameters: createOutputBuffer(device, initialParameters.length * populationSize),
    seed: createOutputBuffer(device, 1),
    scores: createOutputBuffer(device, populationSize + 1)
  };
  const props: GPUEnsembleCMAESProps = {
    batch,
    device,
    initialParameters,
    populationSize,
    initialStepSize: 0.6,
    seed: 37,
    maximumIterations: 2,
    maximumModelCommandNodes: 1,
    output: createSearchOutput(initialParameters.length),
    addModelNodes: getLossModel('scores[scoresOffset + index] = f32(index);')
  };
  return {props, destroy: () => Object.values(batch).forEach(buffer => buffer.destroy())};
}

export function getLossModel(body: string): GPUEnsembleCMAESModel {
  return ({graph, parameters, scores, seed, populationSize, parameterCount}) => [
    createWGSLKernelNode(graph, {
      id: 'test-ensemble-loss',
      operation: 'test-ensemble-loss',
      invocationCount: populationSize,
      bindings: [
        {name: 'parameters', view: parameters, type: 'f32', access: 'read'},
        {name: 'seed', view: seed, type: 'u32', access: 'read'},
        {name: 'scores', view: scores, type: 'f32', access: 'read_write'}
      ],
      body: `let base = parametersOffset + index * ${parameterCount}u;\n${body}`
    })
  ];
}
