// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUGraphDataView as GraphDataView,
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {createWGSLKernelNode} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {rasterBinding} from '../raster-kernel-utils';
import type {GPURasterSpectralFitStatus} from './spectral-unmixing-parameters';

/** Both whole-tile solvers store exactly representable integer diagnostic words in their f32 state. */
export const SPECTRAL_FIT_STATE_HEADER_WORD_COUNT = 4;
export const SPECTRAL_FIT_STATE_WGSL = /* wgsl */ `
const FIT_VALID: u32 = 0u;
const ITERATION_COUNT: u32 = 1u;
const CONVERGED: u32 = 2u;
const INVALID_COUNT: u32 = 3u;
`;

export function createSpectralFitStatusNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  operation: string,
  state: GraphDataView<'float32'>,
  status: GPURasterSpectralFitStatus,
  approximation?: GraphDataView<'uint32'>
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode(graph, {
    id: `${id}-publish-status`,
    operation,
    invocationCount: 1,
    bindings: [
      rasterBinding('state', state),
      rasterBinding('iterationCount', status.iterationCount, true),
      rasterBinding('converged', status.converged, true),
      rasterBinding('iterationLimitReached', status.iterationLimitReached, true),
      rasterBinding('invalidCount', status.invalidCount, true),
      ...(approximation ? [rasterBinding('approximation', approximation, true)] : [])
    ],
    declarations: SPECTRAL_FIT_STATE_WGSL,
    body: /* wgsl */ `
let usableFit = state[stateOffset + FIT_VALID] != 0.0;
let didConverge = state[stateOffset + CONVERGED] != 0.0;
iterationCount[iterationCountOffset] = u32(state[stateOffset + ITERATION_COUNT]);
converged[convergedOffset] = u32(usableFit && didConverge);
iterationLimitReached[iterationLimitReachedOffset] = u32(usableFit && !didConverge);
invalidCount[invalidCountOffset] = u32(state[stateOffset + INVALID_COUNT]);
${approximation ? 'approximation[approximationOffset] = u32(usableFit);' : ''}`
  });
}
