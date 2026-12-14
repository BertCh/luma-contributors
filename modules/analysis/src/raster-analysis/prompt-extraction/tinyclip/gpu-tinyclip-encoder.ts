// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGPUStorageBindingByteLength,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {createTinyCLIPEncoderNodes} from './tinyclip-encoder-nodes';
import {TINYCLIP_ENCODER_ID, TINYCLIP_LIMITS, validateTinyCLIPView} from './tinyclip-parameters';

type FloatView = GraphDataView<'float32'>;
type UintView = GraphDataView<'uint32'>;

export type TinyCLIPLayerNormWeights = {scale: FloatView; shift: FloatView};
/** Packed [destination channel, source channel] weights and one bias per destination channel. */
export type TinyCLIPLinearWeights = {weights: FloatView; bias: FloatView};
export type TinyCLIPBlockWeights = {
  attentionNorm: TinyCLIPLayerNormWeights;
  query: TinyCLIPLinearWeights;
  key: TinyCLIPLinearWeights;
  value: TinyCLIPLinearWeights;
  attentionOutput: TinyCLIPLinearWeights;
  feedForwardNorm: TinyCLIPLayerNormWeights;
  feedForwardExpansion: TinyCLIPLinearWeights;
  feedForwardOutput: TinyCLIPLinearWeights;
};

export type TinyCLIPTextTower = {
  kind: 'text';
  contextLength: number;
  vocabularySize: number;
  startTokenId: number;
  endTokenId: number;
  tokenIds: UintView;
  /** One row, as returned by TinyCLIPTokenizer. Positions after it are padding. */
  endTokenPosition: UintView;
  /** [vocabularySize, modelWidth] */
  tokenEmbedding: FloatView;
};

export type TinyCLIPImageTower = {
  kind: 'image';
  imageSize: number;
  patchSize: number;
  /** One square model-ready crop [3, imageSize, imageSize], planar normalized RGB. */
  image: FloatView;
  /** Bias-free patch projection [modelWidth, 3, patchSize, patchSize]. */
  patchEmbedding: FloatView;
  /** [modelWidth] */
  classEmbedding: FloatView;
  inputNorm: TinyCLIPLayerNormWeights;
};

export type GPUTinyCLIPEncoderOutput = {
  /** Pooled, terminal-layer-normalized row after projection into the common space. */
  pooledEmbedding: FloatView;
  /** L2-normalized pooledEmbedding. All zeros when complete is zero. */
  embedding: FloatView;
  /** One certifies a usable finite, nonzero projected embedding for this submission. */
  status: {complete: UintView};
};

export type GPUTinyCLIPEncoderProps = {
  id?: string;
  tower: TinyCLIPTextTower | TinyCLIPImageTower;
  /** Channel count of token, patch and residual rows. */
  modelWidth: number;
  headCount: number;
  hiddenWidth: number;
  embeddingWidth: number;
  /** Positive LayerNorm epsilon packed by getGPUNeuralLayerNormParameterValues. */
  parameters: FloatView;
  /** [number of text tokens or image patches plus class token, modelWidth] */
  positionEmbedding: FloatView;
  blocks: readonly TinyCLIPBlockWeights[];
  outputNorm: TinyCLIPLayerNormWeights;
  /** [modelWidth, embeddingWidth] with no bias. */
  projection: FloatView;
  output: GPUTinyCLIPEncoderOutput;
};

export type TinyCLIPEncoderPlan = ReturnType<typeof captureTinyCLIPEncoder>;

function captureTinyCLIPEncoder(props: GPUTinyCLIPEncoderProps) {
  const {
    id = TINYCLIP_ENCODER_ID,
    tower,
    modelWidth: width,
    headCount,
    hiddenWidth,
    embeddingWidth,
    parameters,
    positionEmbedding,
    blocks,
    outputNorm,
    projection,
    output
  } = captureConstructionFields(props, [
    'id',
    'tower',
    'modelWidth',
    'headCount',
    'hiddenWidth',
    'embeddingWidth',
    'parameters',
    'positionEmbedding',
    'blocks',
    'outputNorm',
    'projection',
    'output'
  ]);
  const limits = TINYCLIP_LIMITS;
  validateCapacity(id, 'modelWidth', width, 1, limits.maximumWidth);
  validateCapacity(id, 'headCount', headCount, 1, limits.maximumHeadCount);
  validateRequirement(id, width % headCount === 0, 'headCount must divide modelWidth');
  validateCapacity(id, 'hiddenWidth', hiddenWidth, 1, limits.maximumHiddenWidth);
  validateCapacity(id, 'embeddingWidth', embeddingWidth, 1, limits.maximumEmbeddingWidth);
  validateRequirement(
    id,
    Array.isArray(blocks),
    'blocks must be an array of transformer block weights'
  );
  validateCapacity(id, 'blocks.length', blocks.length, 1, limits.maximumLayerCount);

  const inputs: Record<string, GraphDataView> = {};
  function read<Format extends 'float32' | 'uint32'>(
    name: string,
    view: GraphDataView<Format>,
    format: Format,
    length: number
  ): void {
    validateTinyCLIPView(id, name, view, format, length);
    inputs[name] = view;
  }

  function captureNorm(weights: TinyCLIPLayerNormWeights, name: string) {
    validateRequirement(id, Boolean(weights), `${name} must supply scale and shift`);
    const captured = captureConstructionFields(weights, ['scale', 'shift']);
    read(`${name}.scale`, captured.scale, 'float32', width);
    read(`${name}.shift`, captured.shift, 'float32', width);
    return captured;
  }

  function captureLinear(
    weights: TinyCLIPLinearWeights,
    name: string,
    inner: number,
    columns: number
  ) {
    validateRequirement(id, Boolean(weights), `${name} must supply weights and bias`);
    const captured = captureConstructionFields(weights, ['weights', 'bias']);
    read(`${name}.weights`, captured.weights, 'float32', inner * columns);
    read(`${name}.bias`, captured.bias, 'float32', columns);
    return captured;
  }

  function captureTower(source: typeof tower) {
    const kind = source?.kind;
    validateRequirement(
      id,
      kind === 'text' || kind === 'image',
      'tower.kind must be text or image'
    );
    if (kind === 'text') {
      const {
        contextLength,
        vocabularySize,
        startTokenId,
        endTokenId,
        tokenIds,
        endTokenPosition,
        tokenEmbedding
      } = captureConstructionFields(source as TinyCLIPTextTower, [
        'contextLength',
        'vocabularySize',
        'startTokenId',
        'endTokenId',
        'tokenIds',
        'endTokenPosition',
        'tokenEmbedding'
      ]);
      validateCapacity(id, 'tower.contextLength', contextLength, 2, limits.maximumContextLength);
      validateCapacity(id, 'tower.vocabularySize', vocabularySize, 2, limits.maximumVocabularySize);
      validateCapacity(id, 'tower.startTokenId', startTokenId, 0, vocabularySize - 1);
      validateCapacity(id, 'tower.endTokenId', endTokenId, 0, vocabularySize - 1);
      validateRequirement(
        id,
        startTokenId !== endTokenId,
        'tower.endTokenId must differ from tower.startTokenId'
      );
      read('tower.tokenIds', tokenIds, 'uint32', contextLength);
      read('tower.endTokenPosition', endTokenPosition, 'uint32', 1);
      read('tower.tokenEmbedding', tokenEmbedding, 'float32', vocabularySize * width);
      return {
        kind,
        rowCount: contextLength,
        vocabularySize,
        startTokenId,
        endTokenId,
        tokenIds,
        endTokenPosition,
        tokenEmbedding
      } as const;
    }
    const {imageSize, patchSize, image, patchEmbedding, classEmbedding, inputNorm} =
      captureConstructionFields(source as TinyCLIPImageTower, [
        'imageSize',
        'patchSize',
        'image',
        'patchEmbedding',
        'classEmbedding',
        'inputNorm'
      ]);
    validateCapacity(id, 'tower.imageSize', imageSize, 1, limits.maximumImageSize);
    validateCapacity(id, 'tower.patchSize', patchSize, 1, limits.maximumPatchSize);
    validateRequirement(
      id,
      imageSize % patchSize === 0,
      'tower.patchSize must divide tower.imageSize'
    );
    const patchCount = (imageSize / patchSize) ** 2;
    validateCapacity(id, 'tower patch count', patchCount, 1, limits.maximumPatchCount);
    read('tower.image', image, 'float32', 3 * imageSize ** 2);
    read('tower.patchEmbedding', patchEmbedding, 'float32', width * 3 * patchSize ** 2);
    read('tower.classEmbedding', classEmbedding, 'float32', width);
    return {
      kind,
      rowCount: patchCount + 1,
      imageSize,
      patchSize,
      image,
      patchEmbedding,
      classEmbedding,
      inputNorm: captureNorm(inputNorm, 'tower.inputNorm')
    } as const;
  }

  const capturedTower = captureTower(tower);
  read('parameters', parameters, 'float32', 1);
  read('positionEmbedding', positionEmbedding, 'float32', capturedTower.rowCount * width);
  read('projection', projection, 'float32', width * embeddingWidth);
  const capturedOutputNorm = captureNorm(outputNorm, 'outputNorm');
  const capturedBlocks = Array.from(blocks, (block: TinyCLIPBlockWeights, index) => {
    const path = `blocks[${index}]`;
    validateRequirement(id, Boolean(block), `${path} must supply transformer block weights`);
    const weights = captureConstructionFields(block, [
      'attentionNorm',
      'query',
      'key',
      'value',
      'attentionOutput',
      'feedForwardNorm',
      'feedForwardExpansion',
      'feedForwardOutput'
    ]);
    return {
      attentionNorm: captureNorm(weights.attentionNorm, `${path}.attentionNorm`),
      query: captureLinear(weights.query, `${path}.query`, width, width),
      key: captureLinear(weights.key, `${path}.key`, width, width),
      value: captureLinear(weights.value, `${path}.value`, width, width),
      attentionOutput: captureLinear(
        weights.attentionOutput,
        `${path}.attentionOutput`,
        width,
        width
      ),
      feedForwardNorm: captureNorm(weights.feedForwardNorm, `${path}.feedForwardNorm`),
      feedForwardExpansion: captureLinear(
        weights.feedForwardExpansion,
        `${path}.feedForwardExpansion`,
        width,
        hiddenWidth
      ),
      feedForwardOutput: captureLinear(
        weights.feedForwardOutput,
        `${path}.feedForwardOutput`,
        hiddenWidth,
        width
      )
    };
  });
  validateRequirement(
    id,
    Boolean(output),
    'output must supply pooledEmbedding, embedding and status'
  );
  const {pooledEmbedding, embedding, status} = captureConstructionFields(output, [
    'pooledEmbedding',
    'embedding',
    'status'
  ]);
  validateRequirement(
    id,
    Boolean(status && typeof status === 'object'),
    'output.status must supply the complete scalar view'
  );
  const {complete} = captureWritableStatusFields(id, status, ['complete']);
  validateTinyCLIPView(id, 'output.pooledEmbedding', pooledEmbedding, 'float32', embeddingWidth);
  validateTinyCLIPView(id, 'output.embedding', embedding, 'float32', embeddingWidth);
  validateTinyCLIPView(id, 'output.status.complete', complete, 'uint32', 1);
  const outputs = {
    'output.pooledEmbedding': pooledEmbedding,
    'output.embedding': embedding,
    'output.status.complete': complete
  };
  validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
  validateGraphOutputsDisjointFromInputs(
    id,
    {'output.pooledEmbedding': pooledEmbedding},
    {
      'output.embedding': embedding,
      'output.status.complete': complete
    }
  );
  validateGraphOutputsDisjointFromInputs(
    id,
    {'output.embedding': embedding},
    {'output.status.complete': complete}
  );
  return {
    id,
    tower: capturedTower,
    width,
    headCount,
    hiddenWidth,
    embeddingWidth,
    parameters,
    positionEmbedding,
    blocks: capturedBlocks,
    outputNorm: capturedOutputNorm,
    projection,
    output: {pooledEmbedding, embedding, status: {complete}},
    views: {...inputs, ...outputs}
  };
}

/**
 * One TinyCLIP ViT-family tower. Uses pre-norm residual attention and GELU feed-forward blocks.
 * Compile-time: tower, model dimensions, number of blocks, token IDs for start/end and view layouts.
 * Per-frame: token and end-position values or normalized crop pixels, weights and epsilon.
 * LayerNorm input elements, including residual sums, must have magnitude at most
 * `limits.maximumLayerNormOperandMagnitude` for guaranteed finite anchor subtraction.
 */
export class GPUTinyCLIPEncoder implements GPUCommandNodeProducer {
  static readonly limits = TINYCLIP_LIMITS;
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly plan: TinyCLIPEncoderPlan;

  constructor(props: GPUTinyCLIPEncoderProps) {
    this.plan = captureTinyCLIPEncoder(props);
    this.id = this.plan.id;
    // Four nodes per linear (including certificate), up to six per LayerNorm, and
    // attention has at most ceil(log2(rowCount)) summary merges even with one key per tile.
    const attentionNodes = 4 + Math.ceil(Math.log2(this.plan.tower.rowCount));
    this.estimatedCommandNodeCount = 24 + this.plan.blocks.length * (39 + attentionNodes);
    validateCommandNodeBudget(this.id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {tower, width, hiddenWidth, views} = this.plan;
    validateGraphChunkBindingRanges(graph, this.id, views);
    const rows = tower.rowCount;
    const scratchWords = Math.max(
      rows * width,
      rows * hiddenWidth,
      tower.kind === 'text' ? rows ** 2 : 0
    );
    validateGPUStorageBindingByteLength(
      graph.device,
      this.id,
      'activation scratch',
      scratchWords * Float32Array.BYTES_PER_ELEMENT,
      'reduce modelWidth, hiddenWidth or tower sequence length'
    );
    return createTinyCLIPEncoderNodes(graph, this.plan);
  }
}
