// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getViewElementOffset,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUCompletenessStatusPort} from '../../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_EDGE_COUNT} from '../graph-signal-filter-parameters';
import {getGraphNeuralOperatorNodes} from './graph-neural-operator-nodes';
import {
  getGraphNeuralOperatorSparsePlan,
  GRAPH_NEURAL_OPERATOR_ID,
  planGraphNeuralOperator,
  SPMV_ROW_BLOCK_LENGTH,
  type GraphNeuralOperatorPlan,
  type GraphNeuralOperatorShape
} from './graph-neural-operator-parameters';

type FloatView = GraphDataView<'float32'>;
type UintView = GraphDataView<'uint32'>;
const STATUS_FIELDS = ['complete', 'inputIncomplete'] as const;

/** Receiver-major CSR on explicit vertex rows. */
export type GPUGraphNeuralOperatorTopology = {
  /** Starts at zero, is nondecreasing, and ends at neighbors.length. */
  offsets: UintView;
  /** Sorted, unique source vertex indices per receiver. Explicit self edges are allowed. */
  neighbors: UintView;
  /** Positive float32 edge weights in [2^-40, 2^40]. */
  weights: FloatView;
  /** An optional upstream certificate. A supplied value other than one suppresses results. */
  status?: Required<GPUCompletenessStatusPort>;
};

/** Model coefficients and bias must be finite with magnitude at most 2^32. */
export type GPUGraphNeuralOperatorWeights = {
  /** Input-major [inputChannelCount, messageChannelCount] linear map. */
  message: FloatView;
  /** Input-major [inputChannelCount + messageChannelCount, outputChannelCount] map. */
  update: FloatView;
  /** One affine offset per output channel. */
  updateBias: FloatView;
};

export type GPUGraphNeuralOperatorStatus = Required<GPUCompletenessStatusPort> & {
  /** One when the supplied topology certificate differs from one. */
  inputIncomplete: UintView;
};

export type GPUGraphNeuralOperatorOutput = {
  /** Packed [vertex, output channel]. Masked or suppressed vertex rows are NaN. */
  values: FloatView;
  /** One uint32 per vertex. One means this row is usable. */
  validity: UintView;
  /** complete certifies finite inference on all retained vertices and admitted topology. */
  status: GPUGraphNeuralOperatorStatus;
};

export type GPUGraphNeuralOperatorProps = GraphNeuralOperatorShape & {
  id?: string;
  topology: GPUGraphNeuralOperatorTopology;
  /** Packed [vertex, input channel]. Retained features must be finite with magnitude at most 2^32. */
  input: FloatView;
  /** A nonzero word retains a vertex as both a source and a receiver. */
  mask?: UintView;
  weights: GPUGraphNeuralOperatorWeights;
  output: GPUGraphNeuralOperatorOutput;
};

export type GraphNeuralOperatorBindings = Pick<
  GPUGraphNeuralOperatorProps,
  'topology' | 'input' | 'mask' | 'weights' | 'output'
>;

/**
 * One message-passing layer for an irregular spatial graph. Forms the weighted mean of each
 * receiver's retained neighbors, maps it linearly, and applies an affine map to the concatenated
 * self features and message. Optional ReLU follows the update. An isolated vertex or a vertex
 * with no retained neighbors receives a zero message. No coordinates are read.
 *
 * Compile-time: ID, packed view identities and lengths, channel counts, activation and presence
 * of the mask and certificate. Per-frame: all input, edge, mask, certificate and weight contents.
 * Malformed CSR, out-of-range operands or nonfinite stored results suppress the whole inference.
 */
export class GPUGraphNeuralOperator implements GPUCommandNodeProducer {
  readonly id: string;
  readonly vertexCount: number;
  readonly estimatedCommandNodeCount: number;

  private readonly plan: GraphNeuralOperatorPlan;
  private readonly bindings: GraphNeuralOperatorBindings;
  private readonly views: Readonly<Record<string, GraphDataView | undefined>>;

  constructor(props: GPUGraphNeuralOperatorProps) {
    validateRequirement(
      GRAPH_NEURAL_OPERATOR_ID,
      props != null && typeof props === 'object',
      'props must be an object'
    );
    const captured = captureConstructionFields(props, [
      'id',
      'inputChannelCount',
      'messageChannelCount',
      'outputChannelCount',
      'activation',
      'topology',
      'input',
      'mask',
      'weights',
      'output'
    ]);
    const id = captured.id ?? GRAPH_NEURAL_OPERATOR_ID;
    validateRequirement(
      id,
      captured.topology != null && typeof captured.topology === 'object',
      'topology must supply packed CSR views'
    );
    const topologyPorts = captureConstructionFields(captured.topology, [
      'offsets',
      'neighbors',
      'weights',
      'status'
    ]);
    const inputStatus = topologyPorts.status;
    if (inputStatus !== undefined) {
      validateRequirement(
        id,
        inputStatus !== null && typeof inputStatus === 'object',
        'topology.status must supply complete'
      );
      validateStatusFields(
        id,
        inputStatus,
        ['complete'],
        field => `topology.status.${String(field)} is unsupported; supply only complete`
      );
    }
    const topology = {
      ...topologyPorts,
      status: inputStatus && captureConstructionFields(inputStatus, ['complete'])
    };
    validatePackedView(id, 'topology.offsets', topology.offsets, 'uint32');
    validatePackedView(id, 'topology.neighbors', topology.neighbors, 'uint32');
    const plan = planGraphNeuralOperator(id, captured, topology.offsets.length - 1);
    const edgeCount = topology.neighbors.length;
    validateMaximumCount(
      id,
      'topology.neighbors length',
      edgeCount,
      GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_EDGE_COUNT,
      'GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_EDGE_COUNT'
    );
    validatePackedView(id, 'topology.weights', topology.weights, 'float32', edgeCount);
    if (topology.status) {
      validatePackedView(id, 'topology.status.complete', topology.status.complete, 'uint32', 1);
    }

    const {input, mask} = captured;
    validatePackedView(id, 'input', input, 'float32', plan.inputLength);
    if (mask !== undefined) validatePackedView(id, 'mask', mask, 'uint32', plan.vertexCount);
    validateRequirement(
      id,
      captured.weights != null && typeof captured.weights === 'object',
      'weights must supply message, update and updateBias'
    );
    const weights = captureConstructionFields(captured.weights, [
      'message',
      'update',
      'updateBias'
    ]);
    validatePackedView(id, 'weights.message', weights.message, 'float32', plan.messageWeightLength);
    validatePackedView(id, 'weights.update', weights.update, 'float32', plan.updateWeightLength);
    validatePackedView(
      id,
      'weights.updateBias',
      weights.updateBias,
      'float32',
      plan.outputChannelCount
    );

    validateRequirement(
      id,
      captured.output != null && typeof captured.output === 'object',
      'output must supply values, validity and status'
    );
    const outputPorts = captureConstructionFields(captured.output, [
      'values',
      'validity',
      'status'
    ]);
    validateRequirement(
      id,
      outputPorts.status != null && typeof outputPorts.status === 'object',
      'output.status must supply complete and inputIncomplete'
    );
    const status = captureWritableStatusFields(id, outputPorts.status, STATUS_FIELDS);
    const output = {...outputPorts, status};
    validatePackedView(id, 'output.values', output.values, 'float32', plan.outputLength);
    validatePackedView(id, 'output.validity', output.validity, 'uint32', plan.vertexCount);
    for (const field of STATUS_FIELDS) {
      validatePackedView(id, `output.status.${field}`, status[field], 'uint32', 1);
    }

    const inputs = {
      'topology.offsets': topology.offsets,
      'topology.neighbors': topology.neighbors,
      'topology.weights': topology.weights,
      'topology.status.complete': topology.status?.complete,
      input,
      mask,
      'weights.message': weights.message,
      'weights.update': weights.update,
      'weights.updateBias': weights.updateBias
    };
    const outputs = {
      'output.values': output.values,
      'output.validity': output.validity,
      'output.status.complete': status.complete,
      'output.status.inputIncomplete': status.inputIncomplete
    };
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    for (const [name, view] of Object.entries(outputs)) {
      const otherOutputs = Object.fromEntries(
        Object.entries(outputs).filter(([port]) => port !== name)
      );
      validateGraphOutputsDisjointFromInputs(id, {[name]: view}, otherOutputs);
    }

    const {estimatedCommandNodeCount} = getGraphNeuralOperatorSparsePlan(plan, edgeCount);
    validateCommandNodeBudget(id, estimatedCommandNodeCount);
    this.id = id;
    this.vertexCount = plan.vertexCount;
    this.estimatedCommandNodeCount = estimatedCommandNodeCount;
    this.plan = plan;
    this.bindings = {topology, input, mask, weights, output};
    this.views = {
      ...inputs,
      'topology.neighbors': edgeCount ? topology.neighbors : undefined,
      'topology.weights': edgeCount ? topology.weights : undefined,
      ...outputs
    };
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, plan, bindings} = this;
    const {device} = graph;
    const {limits} = device;
    const {topology, mask} = bindings;
    const edgeCount = topology.neighbors.length;
    validateRequirement(id, device.type === 'webgpu', 'graph.device must be a WebGPU device');
    validateGraphViewsBelongToGraph(id, graph, [topology.neighbors, topology.weights]);
    validateGraphChunkBindingRanges(graph, id, this.views);
    for (const [name, view] of Object.entries(this.views)) {
      if (!view) continue;
      const bindingOffset = view.byteOffset - getViewElementOffset(view) * 4;
      validateRequirement(
        id,
        bindingOffset % limits.minStorageBufferOffsetAlignment === 0,
        `${name} binding offset must be a multiple of ${limits.minStorageBufferOffsetAlignment}`
      );
      validateMaximumCount(
        id,
        `${name} buffer byteLength`,
        view.buffer.byteLength,
        limits.maxBufferSize
      );
    }
    for (const [name, wordCount] of [
      ['neighbor mean scratch', plan.inputLength],
      ['message scratch', plan.messageLength],
      ['update input scratch', plan.updateLength],
      ['update result scratch', plan.outputLength],
      ['admission status scratch', 1],
      ['dense status scratch', 1],
      ...(edgeCount
        ? ([
            ['safe offsets scratch', plan.vertexCount + 1],
            ['normalized weights scratch', edgeCount],
            ['degree and channel vector scratch', plan.vertexCount]
          ] as const)
        : [])
    ] as const) {
      const byteLength = wordCount * 4;
      validateGPUStorageBindingByteLength(
        device,
        id,
        name,
        byteLength,
        'reduce the graph or channel count'
      );
      validateMaximumCount(id, `${name} byteLength`, byteLength, limits.maxBufferSize);
    }

    // The plain dense path uses upstream 16x16 tiles. The shared fused affine path fits the
    // same storage allowance at these channel widths. The sparse row strategy uses 64 or 256 lanes.
    const {strategy} = getGraphNeuralOperatorSparsePlan(plan, edgeCount);
    const maximumWorkgroupSizeX = edgeCount && strategy === 'workgroup-row' ? 256 : 64;
    validateMaximumCount(
      id,
      'workgroupSize.x',
      maximumWorkgroupSizeX,
      limits.maxComputeWorkgroupSizeX
    );
    validateMaximumCount(id, 'workgroupSize.y', 16, limits.maxComputeWorkgroupSizeY);
    validateMaximumCount(id, 'workgroupSize.z', 1, limits.maxComputeWorkgroupSizeZ);
    validateMaximumCount(
      id,
      'workgroup invocation count',
      256,
      limits.maxComputeInvocationsPerWorkgroup
    );
    validateMaximumCount(
      id,
      'workgroup storage bytes',
      2048,
      limits.maxComputeWorkgroupStorageSize
    );
    // Sparse normalization binds six buffers plus the mask and neighbors when masked.
    // The edgeless peak is the four-buffer affine or publication with its optional mask.
    const bindingCount = edgeCount ? (mask ? 8 : 6) : mask ? 5 : 4;
    validateMaximumCount(
      id,
      'storage buffer count',
      bindingCount,
      limits.maxStorageBuffersPerShaderStage
    );
    validateMaximumCount(
      id,
      'bindings per bind group',
      bindingCount,
      limits.maxBindingsPerBindGroup
    );
    validateMaximumCount(id, 'bind group count', 1, limits.maxBindGroups);
    const maximumWorkgroups = limits.maxComputeWorkgroupsPerDimension ** 3;
    const maximumLinearDispatch = Math.max(
      plan.outputLength,
      plan.inputLength,
      plan.messageLength,
      plan.messageWeightLength,
      plan.updateWeightLength,
      edgeCount ? plan.vertexCount + 1 : plan.vertexCount
    );
    validateMaximumCount(
      id,
      'linear dispatch workgroup count',
      Math.ceil(maximumLinearDispatch / 64),
      maximumWorkgroups
    );
    validateMaximumCount(
      id,
      'dense dispatch workgroup count',
      Math.ceil(plan.vertexCount / 16) *
        Math.ceil(Math.max(plan.messageChannelCount, plan.outputChannelCount) / 16),
      maximumWorkgroups
    );
    if (edgeCount && strategy === 'workgroup-row') {
      validateMaximumCount(
        id,
        'CSR dispatch workgroup count',
        Math.min(plan.vertexCount, SPMV_ROW_BLOCK_LENGTH),
        maximumWorkgroups
      );
    }

    const nodes = getGraphNeuralOperatorNodes(graph, id, plan, bindings);
    validateRequirement(
      id,
      nodes.length <= this.estimatedCommandNodeCount,
      'packed graph neural operator must fit its construction command node estimate'
    );
    return nodes;
  }
}

function validatePackedView(
  id: string,
  name: string,
  view: GraphDataView,
  format: 'float32' | 'uint32',
  length?: number
): void {
  validateSinglePackedView(view, [format], {id, contributor: id}, name);
  if (length !== undefined) validateViewLength(id, name, view, length);
}
