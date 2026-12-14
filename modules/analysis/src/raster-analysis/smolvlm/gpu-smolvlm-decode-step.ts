// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import type {Device} from '@luma.gl/core/api';
import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCommandNodeBudget,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getWGSLKernelBinding} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {planNeuralAttention} from '../../analysis-core/neural-kernels/neural-attention-wgsl';
import type {GPUSmolVLMOutput} from './gpu-smolvlm';
import {decodeSmolVLM} from './smolvlm-decoder';
import {
  createSmolVLMKernelContext,
  SMOLVLM_COUNT,
  SMOLVLM_HEALTH,
  SMOLVLM_STOPPED
} from './smolvlm-kernels';
import {
  appendSmolVLMSampler,
  createSmolVLMDecodeGate,
  createSmolVLMPublicationNode,
  sequenceSmolVLMNodes
} from './smolvlm-nodes';
import {SMOLVLM_256M_INSTRUCT, resolveSmolVLMModel, type SmolVLMModel} from './smolvlm-parameters';
import {
  captureSmolVLMContinuation,
  captureSmolVLMOutput,
  captureSmolVLMWeights,
  validateSmolVLMPorts,
  validateSmolVLMView,
  type GPUSmolVLMContinuation
} from './smolvlm-ports';
import type {GPUSmolVLMWeights} from './smolvlm-weights';

export type GPUSmolVLMDecodeStepProps = {
  id?: string;
  device: Device;
  model?: SmolVLMModel;
  weights: GPUSmolVLMWeights;
  continuation: GPUSmolVLMContinuation;
  sampling?: {parameters: GraphDataView<'uint32'>};
  /** Length-one token destination. count is 0 or 1. iterationLimitReached reports a full cache. */
  output: GPUSmolVLMOutput;
};

/**
 * Appends the previous generated token and emits one new token. Encode GPUSmolVLM once to
 * initialize the supplied state, then re-encode this step on the same queue with the same
 * model and physical weight/state buffers. EOS and capacity exhaustion skip the decoder.
 * Compile-time: model, cache capacity and view topology. Per-encoding: GPU state and parameters.
 */
export class GPUSmolVLMDecodeStep implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly plan: ReturnType<typeof captureDecodeStep>;
  private readonly commandNodes = new WeakMap<object, unknown>();

  constructor(props: GPUSmolVLMDecodeStepProps) {
    this.plan = captureDecodeStep(props);
    this.id = this.plan.id;
    this.estimatedCommandNodeCount = this.plan.estimatedCommandNodeCount;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateRequirement(
      this.id,
      Object.is(graph, this.plan.graph),
      'graph must own the supplied views'
    );
    const existing = this.commandNodes.get(graph);
    if (existing) return existing as readonly GPUCommandNode<Parameters>[];
    validateGraphChunkBindingRanges(graph, this.id, this.plan.callerViews);
    const nodes = Object.freeze(createDecodeStep(graph, this.plan));
    this.commandNodes.set(graph, nodes);
    return nodes;
  }
}

function captureDecodeStep(props: GPUSmolVLMDecodeStepProps) {
  const {
    id = 'smolvlm-decode-step',
    device,
    model: config = SMOLVLM_256M_INSTRUCT,
    weights,
    continuation,
    sampling,
    output
  } = captureConstructionFields(props, [
    'id',
    'device',
    'model',
    'weights',
    'continuation',
    'sampling',
    'output'
  ]);
  validateRequirement(id, device?.type === 'webgpu', 'device must support WebGPU compute');
  const model = resolveSmolVLMModel(id, config);
  const persistent = captureSmolVLMContinuation(device, id, model, continuation, 1);
  const {graph, output: destinations} = captureSmolVLMOutput(device, id, output, 1);
  const {tensors, weightMismatch} = captureSmolVLMWeights(device, id, model, weights);
  const samplingParameters = sampling?.parameters;
  if (sampling !== undefined)
    validateSmolVLMView(device, id, 'sampling.parameters', samplingParameters!, 'uint32', 8);
  const callerViews = validateSmolVLMPorts(
    graph,
    id,
    destinations,
    {
      ...Object.fromEntries(tensors),
      'sampling.parameters': samplingParameters
    },
    persistent.views
  );
  if (!weightMismatch) {
    validateMaximumCount(
      id,
      'model.vocabularySize',
      model.vocabularySize,
      device.limits.maxComputeWorkgroupsPerDimension,
      'flat decode dispatch workgroup count'
    );
    planNeuralAttention(`${id} continuation`, device, {
      batchSize: 1,
      headCount: model.keyValueHeadCount,
      queryCount: model.queryHeadCount / model.keyValueHeadCount,
      keyCount: persistent.capacity,
      queryWidth: model.headWidth,
      valueWidth: model.headWidth,
      parameters: false
    });
  }
  // The fixed allowance includes dispatch geometry, sampling, control and publication. Each layer allowance
  // includes projection, cache status, and the bounded attention merge tree.
  const estimatedCommandNodeCount = weightMismatch ? 1 : 127 + 81 * model.textLayerCount;
  validateCommandNodeBudget(id, estimatedCommandNodeCount);
  return {
    id,
    graph,
    callerViews,
    model,
    tensors,
    weightMismatch,
    persistent,
    samplingParameters,
    output: destinations,
    maximumNewTokens: 1,
    estimatedCommandNodeCount
  };
}

function createDecodeStep<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: ReturnType<typeof captureDecodeStep>
): GPUCommandNode<Parameters>[] {
  if (plan.weightMismatch) return [createSmolVLMPublicationNode(graph, plan)];
  const {id, model, tensors, output, persistent} = plan;
  const {state, position, token, rotary, caches, capacity} = persistent;
  const step = createSmolVLMKernelContext(graph, id, 'decode', tensors, state);
  const accepted = step.uints('accepted');
  const selected = step.uints('selection-complete');
  const epsilon = step.floats('text-epsilon', 1);
  const logits = step.floats('logits', model.vocabularySize);
  decodeSmolVLM(
    step,
    model,
    caches,
    rotary,
    epsilon,
    {kind: 'token', tokenId: token, position},
    logits
  );
  appendSmolVLMSampler(step, plan, logits, token, selected);
  const {gate, leaves} = createSmolVLMDecodeGate(graph, id, step.nodes);

  const control = createSmolVLMKernelContext(graph, id, 'control', tensors, state);
  control.nodes.push(gate.upload);
  // Check every caller-owned count before the dispatch gate can enable any cache write.
  // Read additional layers separately to stay within the storage binding limit.
  for (const cache of caches.slice(1)) {
    control.kernel('validate-cache-count', {
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('state', state, 'read_write'),
        getWGSLKernelBinding('position', position),
        getWGSLKernelBinding('cacheCount', cache.status.count)
      ],
      body: `
  if (state[stateOffset + ${SMOLVLM_STOPPED}u] == 0u &&
      cacheCount[cacheCountOffset] != position[positionOffset]) {
    state[stateOffset + ${SMOLVLM_HEALTH}u] = 0u;
  }`
    });
  }
  control.kernel('start-step', {
    invocationCount: 1,
    bindings: [
      getWGSLKernelBinding('state', state, 'read_write'),
      getWGSLKernelBinding('position', position),
      getWGSLKernelBinding('token', token),
      getWGSLKernelBinding('firstCacheCount', caches[0].status.count),
      getWGSLKernelBinding('accepted', accepted, 'read_write'),
      getWGSLKernelBinding('epsilon', epsilon, 'read_write'),
      ...gate.bindings
    ],
    declarations: 'override TEXT_EPSILON: f32;',
    constants: {TEXT_EPSILON: model.textEpsilon},
    body: `
  let healthy = state[stateOffset + ${SMOLVLM_HEALTH}u] == 1u;
  let ended = state[stateOffset + ${SMOLVLM_STOPPED}u] != 0u;
  let generatedCount = state[stateOffset + ${SMOLVLM_COUNT}u];
  let row = position[positionOffset];
  // position = promptLength + generatedCount - 1, and promptLength is at least one.
  let priorToken = generatedCount > 0u && generatedCount <= row;
  let valid = row == firstCacheCount[firstCacheCountOffset] && row > 0u &&
    row <= ${capacity}u && token[tokenOffset] < ${model.vocabularySize}u;
  if (healthy && !ended && !(priorToken && valid)) {
    state[stateOffset + ${SMOLVLM_HEALTH}u] = 0u;
  }
  let shouldDecode = healthy && !ended && priorToken && valid && row < ${capacity}u;
  accepted[acceptedOffset] = u32(shouldDecode);
  epsilon[epsilonOffset] = TEXT_EPSILON;
  ${gate.updateWGSL('shouldDecode')}`
  });
  control.nodes.push(...leaves);
  const end = model.endTokenIds.map(value => `nextToken == ${value}u`).join(' || ');
  control.kernel('record-step', {
    invocationCount: 1,
    bindings: [
      getWGSLKernelBinding('state', state, 'read_write'),
      getWGSLKernelBinding('position', position, 'read_write'),
      getWGSLKernelBinding('token', token),
      getWGSLKernelBinding('selected', selected),
      getWGSLKernelBinding('accepted', accepted, 'read_write'),
      getWGSLKernelBinding('tokenIds', output.tokenIds, 'read_write')
    ],
    body: `
  tokenIds[tokenIdsOffset] = 0xffffffffu;
  if (accepted[acceptedOffset] == 0u) { return; }
  let nextToken = token[tokenOffset];
  let healthy = state[stateOffset + ${SMOLVLM_HEALTH}u] == 1u;
  if (!healthy || selected[selectedOffset] != 1u || nextToken >= ${model.vocabularySize}u) {
    accepted[acceptedOffset] = 0u;
    state[stateOffset + ${SMOLVLM_HEALTH}u] = 0u;
    return;
  }
  tokenIds[tokenIdsOffset] = nextToken;
  position[positionOffset] += 1u;
  state[stateOffset + ${SMOLVLM_COUNT}u] += 1u;
  state[stateOffset + ${SMOLVLM_STOPPED}u] = u32(${end});`
  });
  control.kernel('publish-step', {
    invocationCount: 1,
    bindings: [
      getWGSLKernelBinding('state', state),
      getWGSLKernelBinding('position', position),
      getWGSLKernelBinding('accepted', accepted),
      ...Object.entries(output.status).map(([name, view]) =>
        getWGSLKernelBinding(name, view, 'read_write')
      )
    ],
    body: `
  let healthy = state[stateOffset + ${SMOLVLM_HEALTH}u] == 1u;
  let ended = healthy && state[stateOffset + ${SMOLVLM_STOPPED}u] != 0u;
  count[countOffset] = accepted[acceptedOffset];
  complete[completeOffset] = u32(ended);
  converged[convergedOffset] = u32(ended);
  iterationLimitReached[iterationLimitReachedOffset] = u32(healthy && !ended && position[positionOffset] == ${capacity}u);
  weightMismatch[weightMismatchOffset] = 0u;`
  });
  validateMaximumCount(
    id,
    'planned command node count',
    control.nodes.length,
    plan.estimatedCommandNodeCount
  );
  return sequenceSmolVLMNodes(control.nodes);
}
