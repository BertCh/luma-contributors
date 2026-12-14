// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import type {Device} from '@luma.gl/core/api';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {
  GPUCardinalityPort,
  GPUCompletenessStatusPort,
  GPUIterationStatusPort
} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  GPU_MAXIMUM_COMMAND_NODE_COUNT,
  validateCapacity,
  validateCommandNodeBudget,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {encodeWithLiteralTokenStatus} from '../../analysis-core/neural-kernels/tokenizer/byte-pair-tokenizer';
import {
  buildSmolVLMPrompt,
  type BytePairTokenizer,
  type SmolVLMChatMessage
} from '../../analysis-core/neural-kernels/tokenizer/index';
import {planNeuralAttention} from '../../analysis-core/neural-kernels/neural-attention-wgsl';
import {createSmolVLMNodes} from './smolvlm-nodes';
import {
  SMOLVLM_256M_INSTRUCT,
  SMOLVLM_ID,
  SMOLVLM_MAXIMUM_UNROLLED_NEW_TOKENS,
  SMOLVLM_MAXIMUM_PROMPT_LENGTH,
  SMOLVLM_MAXIMUM_TILES,
  SMOLVLM_WORD_BYTES,
  getSmolVLMVisionHeadsPerBatch,
  resolveSmolVLMModel,
  useSmolVLMGroupedPrefill,
  type SmolVLMModel
} from './smolvlm-parameters';
import type {GPUSmolVLMTensorTile, SmolVLMTile} from './smolvlm-vision';
import {preflightSmolVLMStorage, type GPUSmolVLMWeights} from './smolvlm-weights';
import {
  captureSmolVLMContinuation,
  captureSmolVLMOutput,
  captureSmolVLMWeights,
  validateSmolVLMPorts,
  validateSmolVLMView,
  type GPUSmolVLMContinuation
} from './smolvlm-ports';

type SmolVLMStatus = Required<
  Pick<GPUCardinalityPort, 'count'> &
    GPUCompletenessStatusPort &
    Pick<GPUIterationStatusPort, 'converged' | 'iterationLimitReached'>
> & {
  /** One when required checkpoint tensors are missing or incompatible. */
  weightMismatch: GraphDataView<'uint32'>;
};
export type GPUSmolVLMOutput = {
  /** Generated token IDs, including a terminating token if reached. Unused rows are 0xffffffff. */
  tokenIds: GraphDataView<'uint32'>;
  /** complete and converged certify a generation that reached an end token without an error. */
  status: SmolVLMStatus;
};

export type GPUSmolVLMPrompt =
  | Uint32Array
  | {
      tokenizer: BytePairTokenizer;
      messages: readonly SmolVLMChatMessage[];
    };

export type GPUSmolVLMProps = {
  id?: string;
  device: Device;
  model?: SmolVLMModel;
  /** Unpadded prompt with image slots already expanded, or chat messages and a caller tokenizer. */
  prompt: GPUSmolVLMPrompt;
  /** Prepared float32 NCHW tiles in image-slot order, with row-major tiles before their global tile. */
  tiles: readonly GPUSmolVLMTensorTile[];
  /** Optional resident state for one or more subsequent GPUSmolVLMDecodeStep encodings. */
  continuation?: GPUSmolVLMContinuation;
  weights: GPUSmolVLMWeights;
  /** Initial graph budget. Defaults to one token. Larger unrolled requests must fit the command ceiling. */
  maximumNewTokens?: number;
  /** Omit for greedy selection. Sample mode accepts the shared eight-word sampling parameter view. */
  sampling?: {parameters: GraphDataView<'uint32'>};
  output: GPUSmolVLMOutput;
};

/**
 * Native SmolVLM-256M-Instruct, in float32 and for one sequence at a time.
 * Compile-time: tile and view topology, prompt IDs, model and initial generation budget.
 * Per-encoding: prepared tile contents, validity, completeness, weights and sampling parameters.
 * The caller supplies resized, normalized RGB tiles in the checkpoint's planar order.
 * The command graph owns temporary activations and the default cache. A supplied continuation
 * retains the latest sequence in caller-owned buffers. Re-encoding this producer starts a new generation.
 */
export class GPUSmolVLM implements GPUCommandNodeProducer {
  readonly id: string;
  readonly imageTokenCount: number;
  readonly estimatedCommandNodeCount: number;
  private readonly plan: ReturnType<typeof resolveSmolVLMProps>;
  private readonly commandNodes = new WeakMap<object, unknown>();

  constructor(props: GPUSmolVLMProps) {
    const plan = resolveSmolVLMProps(props);
    this.plan = plan;
    this.id = plan.id;
    this.imageTokenCount = plan.model.imageTokenCount;
    this.estimatedCommandNodeCount = plan.estimatedCommandNodeCount;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateRequirement(
      this.id,
      Object.is(graph, this.plan.graph),
      'graph must own the supplied views'
    );
    const cached = this.commandNodes.get(graph);
    if (cached) return cached as readonly GPUCommandNode<Parameters>[];
    validateGraphChunkBindingRanges(graph, this.id, this.plan.callerViews);
    const nodes = Object.freeze(createSmolVLMNodes(graph, this.plan));
    this.commandNodes.set(graph, nodes);
    return nodes;
  }
}

export function resolveSmolVLMProps(props: GPUSmolVLMProps) {
  const {
    id = SMOLVLM_ID,
    model: givenModel = SMOLVLM_256M_INSTRUCT,
    device,
    maximumNewTokens = 1,
    prompt,
    output,
    weights,
    tiles: tileSources,
    sampling,
    continuation: continuationSource
  } = captureConstructionFields(props, [
    'id',
    'device',
    'model',
    'maximumNewTokens',
    'prompt',
    'output',
    'weights',
    'tiles',
    'sampling',
    'continuation'
  ]);
  validateRequirement(id, device?.type === 'webgpu', 'device must support WebGPU compute');
  const model = resolveSmolVLMModel(id, givenModel);
  validateCapacity(
    id,
    'maximumNewTokens',
    maximumNewTokens,
    1,
    SMOLVLM_MAXIMUM_UNROLLED_NEW_TOKENS
  );
  validateRequirement(id, Array.isArray(tileSources), 'tiles must supply an array of image tiles');
  validateCapacity(id, 'tiles.length', tileSources.length, 0, SMOLVLM_MAXIMUM_TILES);
  const tiles = tileSources.map((tile: GPUSmolVLMTensorTile, index): SmolVLMTile => {
    const path = `tiles[${index}]`;
    validateRequirement(id, Boolean(tile), `${path} must supply a prepared tensor tile`);
    const {tensor, validity, status} = tile;
    validateRequirement(
      id,
      tensor?.format === 'float32',
      `${path}.tensor must supply packed float32 NCHW pixels`
    );
    const {complete} = status ?? {};
    validateRequirement(
      id,
      complete !== undefined,
      `${path}.status.complete must supply one uint32 word`
    );
    validateSmolVLMView(device, id, `${path}.tensor`, tensor, 'float32', 3 * model.imageSize ** 2);
    validateSmolVLMView(device, id, `${path}.status.complete`, complete, 'uint32', 1);
    validateSmolVLMView(device, id, `${path}.validity`, validity, 'uint32', model.imageSize ** 2);
    return {tensor, validity, status: {complete}};
  });
  validateRequirement(id, Boolean(prompt), 'prompt must supply token IDs or tokenizable messages');
  let sourceIds: Uint32Array;
  if (prompt instanceof Uint32Array) {
    sourceIds = prompt;
  } else {
    const {tokenizer, messages} = prompt;
    const text = buildSmolVLMPrompt(messages, {imageTokenCount: model.imageTokenCount});
    const imagePlaceholder = '<image>';
    const imageTokenId = model.imageTokenId;
    if (text.includes(imagePlaceholder)) {
      const tokenizerImageTokenId = tokenizer.getTokenId(imagePlaceholder);
      validateRequirement(
        id,
        tokenizerImageTokenId === imageTokenId,
        `model.imageTokenId must equal the tokenizer's <image> ID (received tokenizer ID ${tokenizerImageTokenId})`
      );
    }
    const encoded = encodeWithLiteralTokenStatus(tokenizer, text, imagePlaceholder, imageTokenId);
    validateRequirement(
      id,
      encoded.status.complete === 1,
      'prompt must be fully covered by the supplied tokenizer vocabulary'
    );
    sourceIds = encoded.tokenIds;
    // A swallowed placeholder can otherwise balance an image ID from normalized user text.
    validateRequirement(
      id,
      encoded.literalTokensMatch,
      'prompt image slot IDs must originate at rendered <image> placeholders'
    );
  }

  const promptLimit = Math.min(
    SMOLVLM_MAXIMUM_PROMPT_LENGTH,
    model.maximumPositionCount - maximumNewTokens + 1
  );
  validateCapacity(id, 'prompt token count', sourceIds.length, 1, promptLimit);
  const tokenIds = new Uint32Array(sourceIds);
  const imageOrdinals = new Uint32Array(tokenIds.length);
  let imageSlotCount = 0;
  for (const [index, token] of tokenIds.entries()) {
    validateCapacity(id, `prompt token ${index}`, token, 0, model.vocabularySize - 1);
    if (token === model.imageTokenId) imageOrdinals[index] = imageSlotCount++;
  }
  validateRequirement(
    id,
    imageSlotCount === tiles.length * model.imageTokenCount,
    `prompt image slot count must equal tiles.length × ${model.imageTokenCount} (${tiles.length * model.imageTokenCount})`
  );

  const {graph, output: destinations} = captureSmolVLMOutput(device, id, output, maximumNewTokens);
  const samplingParameters = sampling?.parameters;
  if (sampling !== undefined)
    validateSmolVLMView(device, id, 'sampling.parameters', samplingParameters!, 'uint32', 8);
  const {tensors, weightMismatch} = captureSmolVLMWeights(device, id, model, weights);
  const minimumCapacity = tokenIds.length + maximumNewTokens - 1;
  const continuation =
    continuationSource === undefined
      ? undefined
      : captureSmolVLMContinuation(device, id, model, continuationSource, minimumCapacity);
  const inputs: Record<string, GraphDataView | undefined> = {
    ...Object.fromEntries(tensors),
    'sampling.parameters': samplingParameters
  };
  for (const [index, {tensor, validity, status}] of tiles.entries()) {
    const path = `tiles[${index}]`;
    inputs[`${path}.tensor`] = tensor;
    inputs[`${path}.status.complete`] = status.complete;
    inputs[`${path}.validity`] = validity;
  }
  const callerViews = validateSmolVLMPorts(graph, id, destinations, inputs, continuation?.views);
  const capacity = continuation?.capacity ?? minimumCapacity;
  // Per-layer allowances cover all shared kernel status/publish nodes, layout kernels,
  // and the binary flash-attention merges (at most ceil(log2(key count))).
  // The fixed allowances cover parameter setup, output publication, and a sampler per step.
  const visionBatches = Math.ceil(model.visionHeadCount / getSmolVLMVisionHeadsPerBatch(model));
  const groupedPrefill = useSmolVLMGroupedPrefill(model, tokenIds.length);
  const extraPrefillNodes = groupedPrefill
    ? 0
    : 16 * (model.queryHeadCount - 1) * model.textLayerCount;
  const fixedNodes =
    128 +
    tiles.length * (18 + (56 + 16 * (visionBatches - 1)) * model.visionLayerCount) +
    extraPrefillNodes;
  const nodesPerToken = 96 + 80 * model.textLayerCount;
  const estimatedCommandNodeCount = weightMismatch
    ? continuation
      ? 2
      : 1
    : fixedNodes + maximumNewTokens * nodesPerToken;
  if (!weightMismatch) {
    const initialTokenLimit = Math.min(
      SMOLVLM_MAXIMUM_UNROLLED_NEW_TOKENS,
      Math.floor((GPU_MAXIMUM_COMMAND_NODE_COUNT - fixedNodes) / nodesPerToken)
    );
    validateRequirement(
      id,
      initialTokenLimit >= 1,
      `tiles and prompt must leave room for one generated token within ${GPU_MAXIMUM_COMMAND_NODE_COUNT} command nodes`
    );
    validateCapacity(
      id,
      'maximumNewTokens for this prompt and tile configuration',
      maximumNewTokens,
      1,
      initialTokenLimit
    );
  }
  validateCommandNodeBudget(id, estimatedCommandNodeCount);
  if (!weightMismatch) {
    validateMaximumCount(
      id,
      'model.vocabularySize',
      model.vocabularySize,
      device.limits.maxComputeWorkgroupsPerDimension,
      'flat decode dispatch workgroup count'
    );
    preflightSmolVLMStorage(
      device,
      id,
      'per-layer key/value cache',
      capacity * model.keyValueHeadCount * model.headWidth * SMOLVLM_WORD_BYTES
    );
    preflightSmolVLMStorage(
      device,
      id,
      'prompt causal mask',
      (groupedPrefill ? model.queryHeadCount / model.keyValueHeadCount : 1) *
        tokenIds.length ** 2 *
        SMOLVLM_WORD_BYTES
    );
    const queriesPerKeyHead = model.queryHeadCount / model.keyValueHeadCount;
    planNeuralAttention(`${id} prompt`, device, {
      batchSize: 1,
      headCount: groupedPrefill ? model.keyValueHeadCount : 1,
      queryCount: tokenIds.length * (groupedPrefill ? queriesPerKeyHead : 1),
      keyCount: tokenIds.length,
      queryWidth: model.headWidth,
      valueWidth: model.headWidth,
      parameters: false
    });
    if (maximumNewTokens > 1) {
      planNeuralAttention(`${id} maximumNewTokens`, device, {
        batchSize: 1,
        headCount: model.keyValueHeadCount,
        queryCount: queriesPerKeyHead,
        keyCount: capacity,
        queryWidth: model.headWidth,
        valueWidth: model.headWidth,
        parameters: false
      });
    }
    const decoderWords = Math.max(
      (capacity * model.headWidth) / 2,
      model.vocabularySize,
      tokenIds.length *
        Math.max(
          model.textWidth,
          model.textIntermediateWidth,
          model.queryHeadCount * model.headWidth
        )
    );
    preflightSmolVLMStorage(
      device,
      id,
      'largest decoder activation',
      decoderWords * SMOLVLM_WORD_BYTES
    );
    if (tiles.length) {
      const visionHeadWidth = model.visionWidth / model.visionHeadCount;
      planNeuralAttention(`${id} tiles`, device, {
        batchSize: 1,
        headCount: Math.min(model.visionHeadCount, getSmolVLMVisionHeadsPerBatch(model)),
        queryCount: model.patchCount,
        keyCount: model.patchCount,
        queryWidth: visionHeadWidth,
        valueWidth: visionHeadWidth,
        parameters: false
      });
      const visionWords = Math.max(
        model.patchCount * Math.max(model.visionWidth, model.visionIntermediateWidth),
        tiles.length * model.imageTokenCount * model.textWidth
      );
      preflightSmolVLMStorage(
        device,
        id,
        'largest vision activation',
        visionWords * SMOLVLM_WORD_BYTES
      );
    }
  }
  return {
    id,
    graph,
    callerViews,
    model,
    tiles,
    tensors,
    weightMismatch,
    tokenIds,
    imageOrdinals,
    samplingParameters,
    maximumNewTokens,
    capacity,
    estimatedCommandNodeCount,
    continuation,
    output: destinations
  };
}
