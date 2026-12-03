// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateOption
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_VERTEX_COUNT} from '../graph-signal-filter-parameters';

export const GRAPH_NEURAL_OPERATOR_ID = 'graph-neural-operator';
/** Bounds dense dot products and the number of channel-wise CSR dispatches. */
export const GPU_GRAPH_NEURAL_OPERATOR_MAXIMUM_CHANNEL_COUNT = 64;
/**
 * Absolute limit on retained features, model weights and bias. Degree includes every retained
 * edge's positive weight, so a normalized coefficient is near or below one. Even budgeting
 * two per coefficient, the absolute sums are bounded by 2^41 for the 256-slot mean, 2^79 for
 * the 64-term message and 2^118 + 2^32 for the 128-term affine update before rounding. The
 * remaining exponent headroom covers float32 rounding in all three stages.
 */
export const GPU_GRAPH_NEURAL_OPERATOR_MAXIMUM_OPERAND_MAGNITUDE = 2 ** 32;

const ACTIVATIONS = ['identity', 'relu'] as const;
export type GPUGraphNeuralOperatorActivation = (typeof ACTIVATIONS)[number];

// The selected packed upstream SpMV routes emit one node per block of at most 4096 rows.
export const SPMV_ROW_BLOCK_LENGTH = 4096;
const SPMV_SCALAR_ROW_AVERAGE_LENGTH = 16;

export type GraphNeuralOperatorShape = {
  /** Number of features per input vertex. */
  inputChannelCount: number;
  /** Width of the linear neighbor message. */
  messageChannelCount: number;
  /** Number of predicted values per output vertex. */
  outputChannelCount: number;
  /** Applied after the affine update. Defaults to identity. */
  activation?: GPUGraphNeuralOperatorActivation;
};

export function planGraphNeuralOperator(
  id: string,
  shape: GraphNeuralOperatorShape,
  vertexCount: number
) {
  const {
    inputChannelCount,
    messageChannelCount,
    outputChannelCount,
    activation = 'identity'
  } = shape;
  validateCapacity(
    id,
    'topology vertex count',
    vertexCount,
    1,
    GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_VERTEX_COUNT,
    'GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_VERTEX_COUNT'
  );
  for (const [name, count] of [
    ['inputChannelCount', inputChannelCount],
    ['messageChannelCount', messageChannelCount],
    ['outputChannelCount', outputChannelCount]
  ] as const) {
    validateCapacity(
      id,
      name,
      count,
      1,
      GPU_GRAPH_NEURAL_OPERATOR_MAXIMUM_CHANNEL_COUNT,
      'GPU_GRAPH_NEURAL_OPERATOR_MAXIMUM_CHANNEL_COUNT'
    );
  }
  validateOption(id, 'activation', activation, ACTIVATIONS);
  const updateChannelCount = inputChannelCount + messageChannelCount;
  return {
    activation,
    vertexCount,
    inputChannelCount,
    messageChannelCount,
    outputChannelCount,
    updateChannelCount,
    inputLength: vertexCount * inputChannelCount,
    messageLength: vertexCount * messageChannelCount,
    updateLength: vertexCount * updateChannelCount,
    outputLength: vertexCount * outputChannelCount,
    messageWeightLength: inputChannelCount * messageChannelCount,
    updateWeightLength: updateChannelCount * outputChannelCount
  };
}

export type GraphNeuralOperatorPlan = ReturnType<typeof planGraphNeuralOperator>;

export function getGraphNeuralOperatorSparsePlan(
  plan: GraphNeuralOperatorPlan,
  edgeCount: number
) {
  const {vertexCount, inputChannelCount} = plan;
  const strategy =
    edgeCount <= SPMV_SCALAR_ROW_AVERAGE_LENGTH * vertexCount ? 'scalar-row' : 'workgroup-row';
  const multiplyNodeCount = Math.ceil(vertexCount / SPMV_ROW_BLOCK_LENGTH);
  // Four admission nodes, one CSR preparation or zero-fill, two three-node dense products,
  // one message pack, and two publication nodes. A sparse channel adds pack, multiply, scatter.
  const estimatedCommandNodeCount =
    14 + (edgeCount ? inputChannelCount * (2 + multiplyNodeCount) : 0);
  return {strategy, multiplyNodeCount, estimatedCommandNodeCount} as const;
}
