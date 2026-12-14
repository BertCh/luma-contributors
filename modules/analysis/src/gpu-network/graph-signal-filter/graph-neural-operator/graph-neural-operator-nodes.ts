// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUAdaptiveSpMV} from '@luma.gl/graph/gpu-primitives';
import {validateRequirement} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {GPUNeuralMatMul} from '../../../analysis-core/neural-kernels/index';
import type {GraphNeuralOperatorBindings} from './gpu-graph-neural-operator';
import {
  ADMIT_NEURAL_OPERANDS_WGSL,
  getCheckNeuralWeightsBody,
  getNormalizeNeuralCSRBody,
  getPackNeuralMessagesBody,
  getPrepareNeuralSelfBody,
  getPublishNeuralOutputBody,
  getStoreNeuralMeanChannelBody,
  getValidateNeuralCSRBody,
  NORMALIZE_NEURAL_CSR_WGSL,
  VALIDATE_NEURAL_CSR_WGSL
} from './graph-neural-operator-kernels';
import {
  getGraphNeuralOperatorSparsePlan,
  type GraphNeuralOperatorPlan
} from './graph-neural-operator-parameters';

const OPERATION = 'GPUGraphNeuralOperator';
const WORKGROUP_SIZE = 64;

export function getGraphNeuralOperatorNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  plan: GraphNeuralOperatorPlan,
  bindings: GraphNeuralOperatorBindings
): GPUCommandNode<Parameters>[] {
  const {topology, input, mask, weights, output} = bindings;
  const {status} = output;
  const {offsets, neighbors, weights: edgeWeights} = topology;
  const {
    vertexCount,
    inputChannelCount,
    messageChannelCount,
    outputChannelCount,
    updateChannelCount
  } = plan;
  const edgeCount = neighbors.length;
  const certificate = topology.status?.complete;
  const usable = createTransientView(graph, `${id}-usable`, 'uint32', 1);
  const denseComplete = createTransientView(graph, `${id}-dense-complete`, 'uint32', 1);
  const neighborMean = createTransientView(
    graph,
    `${id}-neighbor-mean`,
    'float32',
    plan.inputLength
  );
  const updateInput = createTransientView(
    graph,
    `${id}-update-input`,
    'float32',
    plan.updateLength
  );
  const messages = createTransientView(graph, `${id}-messages`, 'float32', plan.messageLength);
  const updateResult = createTransientView(
    graph,
    `${id}-update-result`,
    'float32',
    plan.outputLength
  );
  const rowDegree = edgeCount
    ? createTransientView(graph, `${id}-row-degree`, 'float32', vertexCount)
    : undefined;
  const usableAtomic = getWGSLKernelBinding('usable', usable, 'atomic');
  const maskBindings = mask ? [getWGSLKernelBinding('vertexMask', mask)] : [];

  const nodes: GPUCommandNode<Parameters>[] = [
    createWGSLKernelNode(graph, {
      id: `${id}-initialize`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        ...(certificate ? [getWGSLKernelBinding('certificate', certificate)] : []),
        getWGSLKernelBinding('inputIncomplete', status.inputIncomplete, 'read_write'),
        getWGSLKernelBinding('usable', usable, 'read_write')
      ],
      body: /* wgsl */ `
let inputIsComplete = ${certificate ? 'certificate[certificateOffset] == 1u' : 'true'};
inputIncomplete[inputIncompleteOffset] = u32(!inputIsComplete);
usable[usableOffset] = u32(inputIsComplete);
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-check-weights`,
      operation: OPERATION,
      invocationCount: Math.max(plan.messageWeightLength, plan.updateWeightLength),
      workgroupSize: WORKGROUP_SIZE,
      declarations: ADMIT_NEURAL_OPERANDS_WGSL,
      bindings: [
        getWGSLKernelBinding('messageWeights', weights.message),
        getWGSLKernelBinding('updateWeights', weights.update),
        getWGSLKernelBinding('updateBias', weights.updateBias),
        usableAtomic
      ],
      body: getCheckNeuralWeightsBody(
        plan.messageWeightLength,
        plan.updateWeightLength,
        outputChannelCount
      )
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-prepare-self`,
      operation: OPERATION,
      invocationCount: plan.inputLength,
      workgroupSize: WORKGROUP_SIZE,
      declarations: ADMIT_NEURAL_OPERANDS_WGSL,
      bindings: [
        getWGSLKernelBinding('features', input),
        ...maskBindings,
        getWGSLKernelBinding('updateInput', updateInput, 'read_write'),
        usableAtomic
      ],
      body: getPrepareNeuralSelfBody(inputChannelCount, updateChannelCount, Boolean(mask))
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-validate-csr`,
      operation: OPERATION,
      invocationCount: vertexCount,
      workgroupSize: WORKGROUP_SIZE,
      declarations: VALIDATE_NEURAL_CSR_WGSL,
      constants: {VERTEX_COUNT: vertexCount, EDGE_COUNT: edgeCount},
      bindings: [
        getWGSLKernelBinding('offsets', offsets),
        usableAtomic,
        ...(rowDegree
          ? [
              getWGSLKernelBinding('neighbors', neighbors),
              getWGSLKernelBinding('edgeWeights', edgeWeights),
              getWGSLKernelBinding('rowDegree', rowDegree, 'read_write'),
              ...maskBindings
            ]
          : [])
      ],
      body: getValidateNeuralCSRBody(Boolean(rowDegree), Boolean(mask))
    })
  ];

  if (rowDegree) {
    nodes.push(
      ...getSparseAggregationNodes(graph, id, plan, bindings, {
        usable,
        rowDegree,
        updateInput,
        neighborMean
      })
    );
  } else {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-zero-neighbor-mean`,
        operation: OPERATION,
        invocationCount: plan.inputLength,
        workgroupSize: WORKGROUP_SIZE,
        bindings: [getWGSLKernelBinding('neighborMean', neighborMean, 'read_write')],
        body: 'neighborMean[neighborMeanOffset + index] = 0.0;'
      })
    );
  }

  nodes.push(
    ...new GPUNeuralMatMul({
      id: `${id}-message`,
      device: graph.device,
      rowCount: vertexCount,
      innerWidth: inputChannelCount,
      columnCount: messageChannelCount,
      left: neighborMean,
      right: {format: 'float32', values: weights.message},
      output: {values: messages, status: {complete: denseComplete}}
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-pack-messages`,
      operation: OPERATION,
      invocationCount: plan.messageLength,
      workgroupSize: WORKGROUP_SIZE,
      bindings: [
        getWGSLKernelBinding('messages', messages),
        getWGSLKernelBinding('updateInput', updateInput, 'read_write'),
        getWGSLKernelBinding('denseComplete', denseComplete),
        usableAtomic
      ],
      body: getPackNeuralMessagesBody(inputChannelCount, messageChannelCount, updateChannelCount)
    }),
    ...new GPUNeuralMatMul({
      id: `${id}-update`,
      device: graph.device,
      rowCount: vertexCount,
      innerWidth: updateChannelCount,
      columnCount: outputChannelCount,
      left: updateInput,
      right: {format: 'float32', values: weights.update},
      bias: weights.updateBias,
      output: {values: updateResult, status: {complete: denseComplete}}
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-finalize-status`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('usable', usable),
        getWGSLKernelBinding('denseComplete', denseComplete),
        getWGSLKernelBinding('complete', status.complete, 'read_write')
      ],
      body: 'complete[completeOffset] = usable[usableOffset] & denseComplete[denseCompleteOffset];'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish`,
      operation: OPERATION,
      invocationCount: plan.outputLength,
      workgroupSize: WORKGROUP_SIZE,
      declarations: GET_NAN_WGSL,
      bindings: [
        getWGSLKernelBinding('updateResult', updateResult),
        getWGSLKernelBinding('complete', status.complete),
        ...maskBindings,
        getWGSLKernelBinding('values', output.values, 'read_write'),
        getWGSLKernelBinding('validity', output.validity, 'read_write')
      ],
      body: getPublishNeuralOutputBody(
        outputChannelCount,
        Boolean(mask),
        plan.activation === 'relu'
      )
    })
  );
  return nodes;
}

function getSparseAggregationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  plan: GraphNeuralOperatorPlan,
  {topology, mask}: GraphNeuralOperatorBindings,
  scratch: {
    usable: GraphDataView<'uint32'>;
    rowDegree: GraphDataView<'float32'>;
    updateInput: GraphDataView<'float32'>;
    neighborMean: GraphDataView<'float32'>;
  }
): GPUCommandNode<Parameters>[] {
  const {offsets, neighbors, weights: edgeWeights} = topology;
  const {usable, rowDegree, updateInput, neighborMean} = scratch;
  const {vertexCount, inputChannelCount, updateChannelCount} = plan;
  const safeOffsets = createTransientView(graph, `${id}-safe-offsets`, 'uint32', vertexCount + 1);
  const normalizedWeights = createTransientView(
    graph,
    `${id}-normalized-weights`,
    'float32',
    neighbors.length
  );
  const channelInput = createTransientView(graph, `${id}-channel-input`, 'float32', vertexCount);
  const channelMean = createTransientView(graph, `${id}-channel-mean`, 'float32', vertexCount);
  const nodes = [
    createWGSLKernelNode(graph, {
      id: `${id}-normalize-csr`,
      operation: OPERATION,
      invocationCount: vertexCount + 1,
      workgroupSize: WORKGROUP_SIZE,
      declarations: NORMALIZE_NEURAL_CSR_WGSL,
      constants: {VERTEX_COUNT: vertexCount},
      bindings: [
        getWGSLKernelBinding('usable', usable),
        getWGSLKernelBinding('offsets', offsets),
        getWGSLKernelBinding('edgeWeights', edgeWeights),
        getWGSLKernelBinding('rowDegree', rowDegree),
        getWGSLKernelBinding('normalizedWeights', normalizedWeights, 'read_write'),
        getWGSLKernelBinding('safeOffsets', safeOffsets, 'read_write'),
        ...(mask
          ? [getWGSLKernelBinding('neighbors', neighbors), getWGSLKernelBinding('vertexMask', mask)]
          : [])
      ],
      body: getNormalizeNeuralCSRBody(Boolean(mask))
    })
  ];

  // Recycle the two single-channel vectors; the graph orders each scatter before the next write.
  const {strategy, multiplyNodeCount} = getGraphNeuralOperatorSparsePlan(plan, neighbors.length);
  for (let channel = 0; channel < inputChannelCount; channel++) {
    const channelId = `${id}-channel-${channel}`;
    const multiply = new GPUAdaptiveSpMV({
      id: `${channelId}-mean`,
      rowOffsets: safeOffsets,
      columnIndices: neighbors,
      values: normalizedWeights,
      vector: channelInput,
      output: channelMean,
      columns: vertexCount,
      strategy
    }).getCommandNodes(graph);
    validateRequirement(
      id,
      multiply.length === multiplyNodeCount,
      'packed CSR multiply must emit one command per 4096-vertex block'
    );
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${channelId}-pack`,
        operation: OPERATION,
        invocationCount: vertexCount,
        workgroupSize: WORKGROUP_SIZE,
        declarations: 'override CHANNEL: u32;',
        constants: {CHANNEL: channel},
        bindings: [
          getWGSLKernelBinding('updateInput', updateInput),
          getWGSLKernelBinding('channelInput', channelInput, 'read_write')
        ],
        body: /* wgsl */ `
channelInput[channelInputOffset + index] =
  updateInput[updateInputOffset + index * ${updateChannelCount}u + CHANNEL];
`
      }),
      ...multiply,
      createWGSLKernelNode(graph, {
        id: `${channelId}-scatter`,
        operation: OPERATION,
        invocationCount: vertexCount,
        workgroupSize: WORKGROUP_SIZE,
        declarations: `${IS_FINITE_VALUE_WGSL}\noverride CHANNEL: u32;`,
        constants: {CHANNEL: channel},
        bindings: [
          getWGSLKernelBinding('channelMean', channelMean),
          getWGSLKernelBinding('neighborMean', neighborMean, 'read_write'),
          getWGSLKernelBinding('usable', usable, 'atomic')
        ],
        body: getStoreNeuralMeanChannelBody(inputChannelCount)
      })
    );
  }
  return nodes;
}
