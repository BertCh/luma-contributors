// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUCompletenessStatusPort} from '../../analysis-core/contracts/status';
import {getGraphViewPhysicalBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {addFlorence2Decoder, addFlorence2Encoder} from './florence2-language';
import {Florence2Nodes, type Florence2FloatView, type Florence2UintView} from './florence2-nodes';
import {planNeuralAttention} from '../../analysis-core/neural-kernels/neural-attention-wgsl';
import {
  FLORENCE2_BASE_MODEL,
  FLORENCE2_ID,
  resolveFlorence2ImageShape,
  resolveFlorence2Model,
  type Florence2Model
} from './florence2-parameters';
import {addFlorence2Vision, planFlorence2VisionAttention} from './florence2-vision';
import {
  getFlorence2EmbeddingShards,
  planFlorence2WeightLayout,
  type GPUFlorence2Weights
} from './florence2-weights';
import type {GPUModelTensorInputOutput} from '../model-tensor/index';

type CommonProps = {
  id?: string;
  device: Device;
  model?: Florence2Model;
  weights: GPUFlorence2Weights;
};

export type GPUFlorence2EncodeOutput = {
  /** [image features + prompt tokens, model.width], image first. */
  memory: Florence2FloatView;
  /** One [head, encoder position, head channel] key/value pair per decoder layer. */
  crossAttention: readonly GPUFlorence2CacheLayer[];
  /** One means all stages produced finite values for this submission. */
  status: Required<GPUCompletenessStatusPort>;
};

export type GPUFlorence2EncodeProps = CommonProps & {
  stage: 'encode';
  imageSize: number;
  /** Prepared and normalized float32 NCHW RGB and its per-pixel validity and certificate. */
  image: GPUModelTensorInputOutput;
  /** An unpadded BART task prompt including special tokens, with exactly the live rows. */
  promptTokens: Florence2UintView;
  output: GPUFlorence2EncodeOutput;
};

export type GPUFlorence2CacheLayer = {
  /** Both views are [head, position, head channel] and must import distinct persistent buffers. */
  key: Florence2FloatView;
  values: Florence2FloatView;
};

export type GPUFlorence2DecodeOutput = {
  /** Persistent K/V storage. A step writes only the row at position, in each head and layer. */
  cache: readonly GPUFlorence2CacheLayer[];
  /** Raw float32 logits in vocabulary order. Readable when complete is one. */
  logits: Florence2FloatView;
  /** Greedy next token, lowest ID on a tie, or 0xffffffff on failure. */
  token: Florence2UintView;
  /** One certifies a successful step, its logits, selected token and appended cache row. */
  status: Required<GPUCompletenessStatusPort>;
};

export type GPUFlorence2DecodeProps = CommonProps & {
  stage: 'decode';
  /** Persistent default imports of the encoder's cross-attention key/value pairs. */
  crossAttention: readonly GPUFlorence2CacheLayer[];
  /** Encoder certificate for the submitted cross-attention values. */
  memoryComplete: Florence2UintView;
  cacheCapacity: number;
  /** One uint32 token to consume. Use decoder start token 2 for the base model. */
  token: Florence2UintView;
  /** One uint32. Also the committed cache prefix length, so the caller advances it on success. */
  position: Florence2UintView;
  output: GPUFlorence2DecodeOutput;
};

export type GPUFlorence2Props = GPUFlorence2EncodeProps | GPUFlorence2DecodeProps;
export type GPUFlorence2Output = GPUFlorence2EncodeOutput | GPUFlorence2DecodeOutput;
type ResolvedEncodeProps = Omit<GPUFlorence2EncodeProps, 'image'> & {
  image: GPUModelTensorInputOutput & {tensor: Florence2FloatView};
};

function validateStorage(device: Device, id: string, name: string, byteLength: number): void {
  validateGPUStorageBindingByteLength(
    device,
    id,
    name,
    byteLength,
    'reduce the model or input shape'
  );
  validateMaximumCount(
    id,
    `${name} buffer bytes`,
    byteLength,
    device.limits.maxBufferSize,
    'maxBufferSize'
  );
}

function validatePort<Format extends 'float32' | 'uint32'>(
  device: Device,
  id: string,
  name: string,
  view: GraphDataView,
  format: Format,
  length: number
): GraphDataView<Format> {
  validateSinglePackedView(view, [format], `${id} ${name}`, id);
  validateCapacity(id, `${name}.length`, view.length, length, length);
  validateRequirement(
    id,
    (view.buffer.usage & Buffer.STORAGE) !== 0,
    `${name} must use Buffer.STORAGE`
  );
  validateStorage(device, id, name, length * 4);
  return view;
}

/**
 * Single-image Florence-2 vision and BART inference. Encode once, then replay one decoder step
 * per token against resident memory and caches. The caller owns token feedback, EOS and the
 * generation budget. After failure the same cache position can be retried.
 *
 * Compile-time: stage, device, model, imageSize, cacheCapacity and all view shapes/identities.
 * Per-frame: image tensor, validity and certificate, promptTokens, crossAttention, memoryComplete, token, position,
 * weights and cache content.
 * Decoded boxes use the original image's integer pixel-centre coordinate convention.
 */
export class GPUFlorence2 implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  readonly memoryRowCount: number;
  private readonly props: ResolvedEncodeProps | GPUFlorence2DecodeProps;
  private readonly model: Florence2Model;
  private readonly stageSizes: readonly number[];
  private readonly windowBatchSizes: readonly number[];
  private readonly scratchWords: number;
  private readonly views: Readonly<Record<string, GraphDataView>>;
  private readonly commands = new WeakMap<object, unknown>();

  constructor(props: GPUFlorence2Props) {
    const common = captureConstructionFields(props, ['id', 'device', 'stage', 'model', 'weights']);
    const {id = FLORENCE2_ID, device, stage, weights: suppliedWeights} = common;
    validateRequirement(id, device?.type === 'webgpu', 'device must be a WebGPU device');
    validateRequirement(
      id,
      stage === 'encode' || stage === 'decode',
      'stage must be encode or decode'
    );
    const model = resolveFlorence2Model(id, common.model ?? FLORENCE2_BASE_MODEL);
    const layout = planFlorence2WeightLayout(stage, model);
    validateRequirement(
      id,
      Boolean(suppliedWeights),
      'weights must supply named float32 checkpoint tensors'
    );
    const weights: Record<string, Florence2FloatView> = {};
    const inputs: Record<string, GraphDataView> = {};
    const outputs: Record<string, GraphDataView> = {};
    const register = <Format extends 'float32' | 'uint32'>(
      ports: Record<string, GraphDataView>,
      name: string,
      view: GraphDataView,
      format: Format,
      length: number
    ) => {
      const packed = validatePort(device, id, name, view, format, length);
      ports[name] = packed;
      return packed;
    };
    const captureCrossAttention = (
      layers: readonly GPUFlorence2CacheLayer[],
      writable: boolean,
      expectedWords?: number
    ) => {
      const port = writable ? 'output.crossAttention' : 'crossAttention';
      validateRequirement(
        id,
        Array.isArray(layers) && layers.length === model.decoderLayerCount,
        `${port} must have ${model.decoderLayerCount} layers`
      );
      const ranges = new Map<object, {start: number; end: number; path: string}[]>();
      return Array.from(layers, (layer: GPUFlorence2CacheLayer, index) => {
        validateRequirement(id, Boolean(layer), `${port}[${index}] must supply key and values`);
        const {key, values} = captureConstructionFields(layer, ['key', 'values']);
        expectedWords ??= key?.length ?? 0;
        for (const [name, view] of Object.entries({key, values})) {
          const path = `${port}[${index}].${name}`;
          register(writable ? outputs : inputs, path, view, 'float32', expectedWords);
          validateRequirement(
            id,
            !view.buffer.transient && Boolean(view.buffer.defaultBuffer),
            `${path} must use a persistent imported buffer`
          );
        }
        validateRequirement(
          id,
          getGraphViewPhysicalBufferIdentity(key) !== getGraphViewPhysicalBufferIdentity(values),
          `${port}[${index}].values must use a different persistent buffer from ${port}[${index}].key`
        );
        for (const [name, view] of Object.entries({key, values})) {
          const physicalBuffer = getGraphViewPhysicalBufferIdentity(view);
          const previous = ranges.get(physicalBuffer) ?? [];
          const path = `${port}[${index}].${name}`;
          const start = view.byteOffset;
          const end = start + view.length * view.rowByteLength;
          for (const range of previous) {
            validateRequirement(
              id,
              end <= range.start || start >= range.end,
              `${path} byte range must not overlap ${range.path}`
            );
          }
          previous.push({path, start, end});
          ranges.set(physicalBuffer, previous);
        }
        return {key, values};
      });
    };
    let scratchWords: number;
    let stageSizes: readonly number[] = [];
    let windowBatchSizes: readonly number[] = [];
    let memoryRowCount: number;
    // Each delegated operation has fixed status passes. Attention adds at most ceil(log2(keys))
    // merge passes, even with one key per tile. The base graph remains below this allowance.
    let commandBudget: number;
    const embeddingShards = getFlorence2EmbeddingShards(model).length;
    if (stage === 'encode') {
      const {
        image: preparedImage,
        imageSize,
        promptTokens,
        output: destinations
      } = captureConstructionFields(props as GPUFlorence2EncodeProps, [
        'image',
        'imageSize',
        'promptTokens',
        'output'
      ]);
      const shape = resolveFlorence2ImageShape(id, model, imageSize);
      stageSizes = shape.stageSizes;
      validateRequirement(
        id,
        Boolean(preparedImage),
        'image must supply tensor, validity and status.complete'
      );
      const {
        tensor: sourceTensor,
        validity,
        status: imageStatus
      } = captureConstructionFields(preparedImage, ['tensor', 'validity', 'status']);
      validateRequirement(id, Boolean(imageStatus), 'image.status must supply complete');
      const {complete: imageComplete} = captureConstructionFields(imageStatus, ['complete']);
      const tensor = register(inputs, 'image.tensor', sourceTensor, 'float32', 3 * imageSize ** 2);
      register(inputs, 'image.validity', validity, 'uint32', imageSize ** 2);
      register(inputs, 'image.status.complete', imageComplete, 'uint32', 1);
      validateCapacity(
        id,
        'promptTokens.length',
        promptTokens?.length ?? 0,
        1,
        model.positionCount
      );
      register(inputs, 'promptTokens', promptTokens, 'uint32', promptTokens.length);
      memoryRowCount = shape.imageTokenCount + promptTokens.length;
      validateCapacity(id, 'encoder memory row count', memoryRowCount, 1, model.positionCount);
      validateRequirement(
        id,
        Boolean(destinations),
        'output must supply memory and status.complete'
      );
      const {
        memory,
        crossAttention: suppliedCrossAttention,
        status: suppliedStatus
      } = captureConstructionFields(destinations, ['memory', 'crossAttention', 'status']);
      validateRequirement(
        id,
        Boolean(suppliedStatus),
        'output must supply memory and status.complete'
      );
      const status = captureWritableStatusFields(id, suppliedStatus, ['complete']);
      register(outputs, 'output.memory', memory, 'float32', memoryRowCount * model.width);
      register(outputs, 'output.status.complete', status.complete, 'uint32', 1);
      const crossAttention = captureCrossAttention(suppliedCrossAttention, true, memory.length);
      this.props = {
        id,
        device,
        stage: 'encode',
        weights,
        image: {tensor, validity, status: {complete: imageComplete}},
        imageSize,
        promptTokens,
        output: {memory, crossAttention, status}
      };
      windowBatchSizes = planFlorence2VisionAttention(id, device, model, stageSizes);
      const encoderHeadWidth = model.width / model.encoderHeadCount;
      planNeuralAttention(`${id} model.encoderAttention`, device, {
        batchSize: 1,
        headCount: model.encoderHeadCount,
        queryCount: memoryRowCount,
        keyCount: memoryRowCount,
        queryWidth: encoderHeadWidth,
        valueWidth: encoderHeadWidth,
        parameters: false
      });
      scratchWords = Math.max(
        tensor.length,
        memoryRowCount * model.encoderFeedForwardWidth,
        memory.length
      );
      let blockCount = 0;
      let additionalWindowBatches = 0;
      model.visionStages.forEach(({width, depth}, index) => {
        const size = stageSizes[index];
        const windowCount = Math.ceil(size / model.windowSize) ** 2;
        const batchSize = windowBatchSizes[index];
        scratchWords = Math.max(
          scratchWords,
          size ** 2 * 4 * width,
          batchSize * model.windowSize ** 2 * 3 * width
        );
        blockCount += depth;
        additionalWindowBatches += (Math.ceil(windowCount / batchSize) - 1) * depth;
      });
      // A further batch has partition, projection, head packing, attention, crop and status passes.
      commandBudget =
        128 +
        192 * blockCount +
        32 * additionalWindowBatches +
        96 * model.encoderLayerCount +
        16 * model.decoderLayerCount +
        embeddingShards;
    } else {
      const {
        crossAttention: suppliedCrossAttention,
        memoryComplete,
        cacheCapacity,
        token,
        position,
        output: destinations
      } = captureConstructionFields(props as GPUFlorence2DecodeProps, [
        'crossAttention',
        'memoryComplete',
        'cacheCapacity',
        'token',
        'position',
        'output'
      ]);
      validateCapacity(id, 'cacheCapacity', cacheCapacity, 1, model.positionCount);
      const crossAttention = captureCrossAttention(suppliedCrossAttention, false);
      memoryRowCount = crossAttention[0].key.length / model.width;
      validateCapacity(id, 'crossAttention row count', memoryRowCount, 1, model.positionCount);
      register(inputs, 'memoryComplete', memoryComplete, 'uint32', 1);
      register(inputs, 'token', token, 'uint32', 1);
      register(inputs, 'position', position, 'uint32', 1);
      validateRequirement(
        id,
        Boolean(destinations),
        'output must supply cache, logits, token and status.complete'
      );
      const {
        cache: suppliedCache,
        logits,
        token: nextToken,
        status: suppliedStatus
      } = captureConstructionFields(destinations, ['cache', 'logits', 'token', 'status']);
      validateRequirement(
        id,
        Boolean(suppliedStatus),
        'output must supply cache, logits, token and status.complete'
      );
      validateRequirement(
        id,
        Array.isArray(suppliedCache) && suppliedCache.length === model.decoderLayerCount,
        `output.cache must have ${model.decoderLayerCount} layers`
      );
      const cache = Array.from(suppliedCache, (layer: GPUFlorence2CacheLayer, index) => {
        validateRequirement(
          id,
          Boolean(layer),
          `output.cache[${index}] must supply key and values`
        );
        const {key, values} = captureConstructionFields(layer, ['key', 'values']);
        register(
          outputs,
          `output.cache[${index}].key`,
          key,
          'float32',
          cacheCapacity * model.width
        );
        register(
          outputs,
          `output.cache[${index}].values`,
          values,
          'float32',
          cacheCapacity * model.width
        );
        validateRequirement(
          id,
          !key.buffer.transient && Boolean(key.buffer.defaultBuffer),
          `output.cache[${index}].key must use a persistent imported buffer`
        );
        validateRequirement(
          id,
          !values.buffer.transient && Boolean(values.buffer.defaultBuffer),
          `output.cache[${index}].values must use a persistent imported buffer`
        );
        validateGraphOutputsDisjointFromInputs(
          id,
          {[`output.cache[${index}].values`]: values},
          {[`output.cache[${index}].key`]: key}
        );
        return {key, values};
      });
      const status = captureWritableStatusFields(id, suppliedStatus, ['complete']);
      register(outputs, 'output.logits', logits, 'float32', model.vocabularySize);
      register(outputs, 'output.token', nextToken, 'uint32', 1);
      register(outputs, 'output.status.complete', status.complete, 'uint32', 1);
      this.props = {
        id,
        device,
        stage: 'decode',
        weights,
        crossAttention,
        memoryComplete,
        cacheCapacity,
        token,
        position,
        output: {cache, logits, token: nextToken, status}
      };
      const decoderHeadWidth = model.width / model.decoderHeadCount;
      const decoderAttention = {
        batchSize: 1,
        headCount: model.decoderHeadCount,
        queryCount: 1,
        queryWidth: decoderHeadWidth,
        valueWidth: decoderHeadWidth,
        parameters: false
      };
      planNeuralAttention(`${id} model.decoderSelfAttention`, device, {
        ...decoderAttention,
        keyCount: cacheCapacity
      });
      planNeuralAttention(`${id} model.decoderCrossAttention`, device, {
        ...decoderAttention,
        keyCount: memoryRowCount
      });
      scratchWords = Math.max(model.width, model.decoderFeedForwardWidth, model.vocabularySize);
      commandBudget = 128 + 144 * model.decoderLayerCount + 8 * embeddingShards;
    }

    for (const [name, shape] of Object.entries(layout)) {
      const view = Object.hasOwn(suppliedWeights, name) ? suppliedWeights[name] : undefined;
      validateRequirement(
        id,
        view !== undefined,
        `weights.${name} must supply a float32 tensor with shape [${shape}]`
      );
      register(
        inputs,
        `weights.${name}`,
        view,
        'float32',
        shape.reduce((size, axis) => size * axis, 1)
      );
      weights[name] = view;
    }
    validateDisjointWritableViews(id, outputs, {strictAlignedBindings: true});
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateCommandNodeBudget(id, commandBudget);
    this.id = id;
    this.model = model;
    this.stageSizes = stageSizes;
    this.windowBatchSizes = windowBatchSizes;
    this.scratchWords = scratchWords;
    this.views = {...inputs, ...outputs};
    this.estimatedCommandNodeCount = commandBudget;
    this.memoryRowCount = memoryRowCount;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const cached = this.commands.get(graph);
    if (cached) return cached as readonly GPUCommandNode<Parameters>[];
    const {id, props, model} = this;
    validateRequirement(id, graph.device === props.device, 'graph.device must match device');
    validateGraphChunkBindingRanges(graph, id, this.views);
    validateStorage(graph.device, id, 'largest direct activation', this.scratchWords * 4);
    const builder = new Florence2Nodes(graph, id, props.weights);
    if (props.stage === 'encode') {
      builder.kernel(
        'initialize-encoder',
        1,
        [
          ['imageComplete', props.image.status.complete],
          ['complete', builder.complete, 'read_write']
        ],
        'complete[completeOffset] = u32(imageComplete[imageCompleteOffset] == 1u);'
      );
      builder.kernel(
        'check-image-validity',
        props.image.validity.length,
        [
          ['validity', props.image.validity],
          ['complete', builder.complete, 'atomic']
        ],
        'if (validity[validityOffset + index] == 0u) { atomicAnd(&complete[completeOffset], 0u); }'
      );
      const {tensor} = props.image;
      const image = addFlorence2Vision(
        builder,
        tensor,
        model,
        props.imageSize,
        this.stageSizes,
        this.windowBatchSizes
      );
      addFlorence2Encoder(builder, props, model, image);
    } else {
      addFlorence2Decoder(builder, props, model);
    }
    validateCommandNodeBudget(id, builder.nodes.length, this.estimatedCommandNodeCount);
    const nodes = Object.freeze(builder.nodes);
    this.commands.set(graph, nodes);
    return nodes;
  }
}
