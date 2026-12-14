// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUParticleFootprintCompositionOutput} from './particle-footprint-composition';
import {
  BUILD_PARTICLE_FOOTPRINT_SHORT_MAP_BODY,
  PARTICLE_FOOTPRINT_STEP_PREVIEW_WGSL
} from './particle-footprint-composition-kernels';
import {getParticleFootprintIntegrationWGSL} from './particle-footprint-kernels';
import {
  PARTICLE_FOOTPRINT_COMPOSITION_FALLBACK_COUNTER,
  PARTICLE_FOOTPRINT_COMPOSITION_ROWS_PER_PARTICLE,
  PARTICLE_FOOTPRINT_OPERATION
} from './particle-footprint-parameters';

/** @internal */
export function createParticleFootprintShortMapNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  width: number,
  height: number,
  velocities: GraphDataView<'float32x2'>,
  parameters: GraphDataView<'float32'>,
  compositionState: GraphDataView<'float32x2'>,
  constants: {
    MAXIMUM_STEPS: number;
    SLICE_COUNT: number;
    SHORT_MAP_WORD_OFFSET: number;
  }
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode(graph, {
    id: `${id}-build-short-maps`,
    operation: PARTICLE_FOOTPRINT_OPERATION,
    invocationCount: width * height * constants.MAXIMUM_STEPS,
    bindings: [
      {name: 'velocities', view: velocities, type: 'f32', access: 'read'},
      {name: 'parameters', view: parameters, type: 'f32', access: 'read'},
      {name: 'compositionState', view: compositionState, type: 'f32', access: 'read_write'}
    ],
    declarations:
      getParticleFootprintIntegrationWGSL(width, height, 'map') +
      'override SHORT_MAP_WORD_OFFSET: u32;\n' +
      PARTICLE_FOOTPRINT_STEP_PREVIEW_WGSL,
    constants: {
      SLICE_COUNT: constants.SLICE_COUNT,
      SHORT_MAP_WORD_OFFSET: constants.SHORT_MAP_WORD_OFFSET
    },
    body: BUILD_PARTICLE_FOOTPRINT_SHORT_MAP_BODY
  });
}

/** @internal */
export function createParticleFootprintCompositionPublishNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  output: GPUParticleFootprintCompositionOutput,
  particleCount: number,
  compositionState: GraphDataView<'float32x2'>,
  counters: GraphDataView<'uint32'>
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode(graph, {
    id: `${id}-publish-composition`,
    operation: PARTICLE_FOOTPRINT_OPERATION,
    invocationCount: particleCount,
    bindings: [
      {name: 'compositionState', view: compositionState, type: 'f32', access: 'read'},
      {name: 'counters', view: counters, type: 'u32', access: 'read'},
      {name: 'positions', view: output.positions, type: 'f32', access: 'read_write'},
      {name: 'jacobian', view: output.jacobian, type: 'f32', access: 'read_write'},
      {name: 'errorEstimate', view: output.errorEstimate, type: 'f32', access: 'read_write'},
      {name: 'validity', view: output.validity, type: 'u32', access: 'read_write'},
      {
        name: 'uncertainCount',
        view: output.status.uncertainCount,
        type: 'u32',
        access: 'read_write'
      }
    ],
    body: /* wgsl */ `
  let word = compositionStateOffset + ${2 * PARTICLE_FOOTPRINT_COMPOSITION_ROWS_PER_PARTICLE}u * index;
  let positionWord = positionsOffset + 2u * index;
  positions[positionWord] = compositionState[word];
  positions[positionWord + 1u] = compositionState[word + 1u];
  let jacobianWord = jacobianOffset + 4u * index;
  jacobian[jacobianWord] = compositionState[word + 2u];
  jacobian[jacobianWord + 1u] = compositionState[word + 3u];
  jacobian[jacobianWord + 2u] = compositionState[word + 4u];
  jacobian[jacobianWord + 3u] = compositionState[word + 5u];
  errorEstimate[errorEstimateOffset + index] = compositionState[word + 6u];
  validity[validityOffset + index] = u32(compositionState[word + 7u]);
  if (index == 0u) {
    uncertainCount[uncertainCountOffset] = counters[countersOffset + ${PARTICLE_FOOTPRINT_COMPOSITION_FALLBACK_COUNTER}u];
  }`
  });
}
