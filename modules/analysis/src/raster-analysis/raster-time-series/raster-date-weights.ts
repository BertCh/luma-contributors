// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUGraphDataView as GraphDataView,
  type GPUCommandGraph
} from '@luma.gl/graph/api';
import {validateGPUStorageBindingByteLength} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {rasterBinding} from '../remote-sensing/raster-kernel-utils';
import {
  RASTER_DATE_AXIS_WORDS_WGSL,
  getGPURasterDateAxisBinding,
  type GPURasterIrregularDateAxis
} from './raster-irregular-date-axis';

/**
 * Normalized trapezoidal integration weights. The endpoints get half the adjoining interval;
 * other samples get half the span between their two neighbours. Dividing by the full span makes
 * the weights sum to one in real arithmetic. Subtraction precedes conversion to float32.
 * For projection, pack sqrt(weight)-scaled modes after the weights in the same binding.
 */
export function createGPURasterDateWeightNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  operation: string,
  sliceCount: number,
  dateAxis: GPURasterIrregularDateAxis,
  modes?: {values: GraphDataView<'float32'>; count: number}
) {
  const entryCount = sliceCount * (1 + (modes?.count ?? 0));
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'temporal weights and modes scratch',
    entryCount * Float32Array.BYTES_PER_ELEMENT,
    'reduce sliceCount or modeCount'
  );
  const temporalWeights = createTransientView(graph, `${id}-date-weights`, 'float32', entryCount);
  const node = createWGSLKernelNode(graph, {
    id: `${id}-prepare-date-weights`,
    operation,
    variant: 'date-weights',
    invocationCount: sliceCount,
    bindings: [
      getGPURasterDateAxisBinding(dateAxis),
      rasterBinding('temporalWeights', temporalWeights, true),
      ...(modes ? [rasterBinding('temporalModes', modes.values)] : [])
    ],
    declarations: RASTER_DATE_AXIS_WORDS_WGSL,
    body: `let last = ${sliceCount - 1}u;
let previous = index - select(0u, 1u, index > 0u);
let following = min(index + 1u, last);
let span = timeWordsDifferenceToF32(rasterAxisWords(last), rasterAxisWords(0u));
let width = timeWordsDifferenceToF32(rasterAxisWords(following), rasterAxisWords(previous));
let weight = 0.5 * (width / span);
temporalWeights[temporalWeightsOffset + index] = weight;
${
  modes
    ? `let squareRootWeight = sqrt(weight);
for (var mode = 0u; mode < ${modes.count}u; mode++) {
  let modeEntry = mode * ${sliceCount}u + index;
  temporalWeights[temporalWeightsOffset + ${sliceCount}u + modeEntry] =
    squareRootWeight * temporalModes[temporalModesOffset + modeEntry];
}`
    : ''
}`
  });
  return {node, temporalWeights};
}
