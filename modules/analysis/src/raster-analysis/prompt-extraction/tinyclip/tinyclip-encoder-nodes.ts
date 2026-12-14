// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPUNeuralConvolution,
  GPUNeuralFlashAttention,
  GPUNeuralMatMul,
  GPUNeuralResidualLayerNorm
} from '../../../analysis-core/neural-kernels/index';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding as binding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {
  type TinyCLIPEncoderPlan,
  type TinyCLIPLayerNormWeights,
  type TinyCLIPLinearWeights
} from './gpu-tinyclip-encoder';
import {
  getTinyCLIPAttentionLayoutShader,
  getTinyCLIPImageEmbeddingShader,
  getTinyCLIPNormalizationShader,
  getTinyCLIPTextShaders,
  TINYCLIP_GELU_BODY
} from './tinyclip-encoder-kernels';
import {TINYCLIP_ENCODER_ID, TINYCLIP_WORKGROUP_SIZE} from './tinyclip-parameters';

type FloatView = GraphDataView<'float32'>;

export function createTinyCLIPEncoderNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: TinyCLIPEncoderPlan
): readonly GPUCommandNode<Parameters>[] {
  const {
    id,
    tower,
    width,
    headCount,
    hiddenWidth,
    embeddingWidth,
    positionEmbedding,
    parameters,
    output
  } = plan;
  const {device} = graph;
  const rows = tower.rowCount;
  const words = rows * width;
  const headWidth = width / headCount;
  const scratch = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'float32', length);
  const stageComplete = createTransientView(graph, `${id}-stage-complete`, 'uint32', 1);
  const modelComplete = createTransientView(graph, `${id}-model-complete`, 'uint32', 1);
  const nodes: GPUCommandNode<Parameters>[] = [
    createFillNode(graph, {
      id: `${id}-initialize`,
      operation: TINYCLIP_ENCODER_ID,
      view: modelComplete,
      type: 'u32',
      value: '1u'
    })
  ];

  function kernel(
    name: string,
    invocationCount: number,
    bindings: readonly ReturnType<typeof binding>[],
    body: string,
    declarations?: string,
    guardIndex = true
  ): void {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-${name}`,
        operation: TINYCLIP_ENCODER_ID,
        invocationCount,
        workgroupSize: TINYCLIP_WORKGROUP_SIZE,
        bindings,
        body,
        declarations,
        guardIndex
      })
    );
  }

  function addNeural(
    name: string,
    producer:
      | GPUNeuralConvolution
      | GPUNeuralFlashAttention
      | GPUNeuralMatMul
      | GPUNeuralResidualLayerNorm
  ): void {
    nodes.push(...producer.getCommandNodes(graph));
    kernel(
      `${name}-certificate`,
      1,
      [
        binding('stageComplete', stageComplete),
        binding('modelComplete', modelComplete, 'read_write')
      ],
      'modelComplete[modelCompleteOffset] &= stageComplete[stageCompleteOffset];'
    );
  }

  function normalize(
    name: string,
    source: FloatView,
    destination: FloatView,
    rowCount: number,
    weights: TinyCLIPLayerNormWeights,
    residual?: FloatView,
    residualSum?: FloatView
  ): void {
    addNeural(
      name,
      new GPUNeuralResidualLayerNorm({
        id: `${id}-${name}`,
        device,
        rowCount,
        width,
        input: source,
        residual,
        scale: weights.scale,
        shift: weights.shift,
        parameters,
        output: {values: destination, status: {complete: stageComplete}, residualSum}
      })
    );
  }

  function linear(
    name: string,
    left: FloatView,
    values: FloatView,
    innerWidth: number,
    columnCount: number,
    weights: TinyCLIPLinearWeights,
    residual?: FloatView
  ): void {
    addNeural(
      name,
      new GPUNeuralMatMul({
        id: `${id}-${name}`,
        device,
        rowCount: rows,
        innerWidth,
        columnCount,
        left,
        right: {format: 'float32', values: weights.weights},
        transposeRight: true,
        bias: weights.bias,
        residual,
        output: {values, status: {complete: stageComplete}}
      })
    );
  }

  const embedded = scratch('embedded', words);
  let stream = embedded;
  let attentionMask: FloatView | undefined;
  if (tower.kind === 'image') {
    const patchCount = rows - 1;
    const patches = scratch('patches', patchCount * width);
    addNeural(
      'patch-projection',
      new GPUNeuralConvolution({
        id: `${id}-patch-projection`,
        device,
        input: tower.image,
        weights: {format: 'float32', values: tower.patchEmbedding},
        shape: {
          batchSize: 1,
          inputChannels: 3,
          outputChannels: width,
          inputHeight: tower.imageSize,
          inputWidth: tower.imageSize,
          kernelHeight: tower.patchSize,
          kernelWidth: tower.patchSize,
          strideY: tower.patchSize,
          strideX: tower.patchSize
        },
        output: {values: patches, status: {complete: stageComplete}}
      })
    );
    kernel(
      'image-embedding',
      words,
      [
        binding('classEmbedding', tower.classEmbedding),
        binding('patches', patches),
        binding('positionEmbedding', positionEmbedding),
        binding('destination', embedded, 'read_write')
      ],
      getTinyCLIPImageEmbeddingShader(width, patchCount)
    );
    stream = scratch('image-input-norm', words);
    normalize('image-input-norm', embedded, stream, rows, tower.inputNorm);
  } else {
    const shaders = getTinyCLIPTextShaders(tower, width);
    kernel(
      'text-embedding',
      words,
      [
        binding('tokenIds', tower.tokenIds),
        binding('endTokenPosition', tower.endTokenPosition),
        binding('tokenEmbedding', tower.tokenEmbedding),
        binding('positionEmbedding', positionEmbedding),
        binding('destination', embedded, 'read_write')
      ],
      shaders.embedding
    );
    attentionMask = scratch('causal-mask', rows * rows);
    kernel(
      'causal-mask',
      rows * rows,
      [binding('attentionMask', attentionMask, 'read_write')],
      shaders.causalMask
    );
  }

  const normalizedAttention = scratch('normalized-attention', words);
  const queryRows = scratch('query-rows', words);
  const keyRows = scratch('key-rows', words);
  const valueRows = scratch('value-rows', words);
  const queryHeads = scratch('query-heads', words);
  const keyHeads = scratch('key-heads', words);
  const valueHeads = scratch('value-heads', words);
  const attendedHeads = scratch('attended-heads', words);
  const attendedRows = scratch('attended-rows', words);
  const projectedAttention = scratch('projected-attention', words);
  const attentionResidual = scratch('attention-residual', words);
  const normalizedFeedForward = scratch('normalized-feedforward', words);
  const expanded = scratch('expanded', rows * hiddenWidth);
  const activated = scratch('activated', rows * hiddenWidth);
  const blockOutput = scratch('block-output', words);
  const attentionLayout = getTinyCLIPAttentionLayoutShader(width, headWidth, rows);

  for (const [layer, weights] of plan.blocks.entries()) {
    const name = `block-${layer}`;
    normalize(`${name}-attention-norm`, stream, normalizedAttention, rows, weights.attentionNorm);
    linear(`${name}-query`, normalizedAttention, queryRows, width, width, weights.query);
    linear(`${name}-key`, normalizedAttention, keyRows, width, width, weights.key);
    linear(`${name}-value`, normalizedAttention, valueRows, width, width, weights.value);
    kernel(
      `${name}-split-heads`,
      words,
      [
        binding('queryRows', queryRows),
        binding('keyRows', keyRows),
        binding('valueRows', valueRows),
        binding('queryHeads', queryHeads, 'read_write'),
        binding('keyHeads', keyHeads, 'read_write'),
        binding('valueHeads', valueHeads, 'read_write')
      ],
      attentionLayout +
        /* wgsl */ `
queryHeads[queryHeadsOffset + headIndex] = queryRows[queryRowsOffset + index];
keyHeads[keyHeadsOffset + headIndex] = keyRows[keyRowsOffset + index];
valueHeads[valueHeadsOffset + headIndex] = valueRows[valueRowsOffset + index];
`
    );
    addNeural(
      `${name}-attention`,
      new GPUNeuralFlashAttention({
        id: `${id}-${name}-attention`,
        device,
        batchSize: 1,
        headCount,
        queryCount: rows,
        keyCount: rows,
        queryWidth: headWidth,
        valueWidth: headWidth,
        query: queryHeads,
        key: keyHeads,
        inputValues: valueHeads,
        mask: attentionMask && {values: attentionMask, shape: [1, 1, rows, rows]},
        output: {values: attendedHeads, status: {complete: stageComplete}}
      })
    );
    kernel(
      `${name}-join-heads`,
      words,
      [
        binding('attendedHeads', attendedHeads),
        binding('attendedRows', attendedRows, 'read_write')
      ],
      attentionLayout +
        'attendedRows[attendedRowsOffset + index] = attendedHeads[attendedHeadsOffset + headIndex];'
    );
    linear(
      `${name}-attention-output`,
      attendedRows,
      projectedAttention,
      width,
      width,
      weights.attentionOutput
    );
    normalize(
      `${name}-feedforward-norm`,
      projectedAttention,
      normalizedFeedForward,
      rows,
      weights.feedForwardNorm,
      stream,
      attentionResidual
    );
    linear(
      `${name}-expand`,
      normalizedFeedForward,
      expanded,
      width,
      hiddenWidth,
      weights.feedForwardExpansion
    );
    kernel(
      `${name}-gelu`,
      rows * hiddenWidth,
      [binding('source', expanded), binding('destination', activated, 'read_write')],
      TINYCLIP_GELU_BODY,
      GET_NAN_WGSL + IS_FINITE_VALUE_WGSL
    );
    linear(
      `${name}-feedforward-output`,
      activated,
      blockOutput,
      hiddenWidth,
      width,
      weights.feedForwardOutput,
      attentionResidual
    );
    stream = blockOutput;
  }

  const pooled = scratch('pool', width);
  if (tower.kind === 'text') {
    kernel(
      'pool-end-token',
      TINYCLIP_WORKGROUP_SIZE,
      [
        binding('tokenIds', tower.tokenIds),
        binding('endTokenPosition', tower.endTokenPosition),
        binding('source', stream),
        binding('destination', pooled, 'read_write'),
        binding('modelComplete', modelComplete, 'read_write')
      ],
      getTinyCLIPTextShaders(tower, width).pool,
      `var<workgroup> invalidTokens: array<u32, ${TINYCLIP_WORKGROUP_SIZE}>;`,
      false
    );
  } else {
    kernel(
      'pool-class-token',
      width,
      [binding('source', stream), binding('destination', pooled, 'read_write')],
      'destination[destinationOffset + index] = source[sourceOffset + index];'
    );
  }
  const normalizedPool = scratch('normalized-pool', width);
  normalize('output-norm', pooled, normalizedPool, 1, plan.outputNorm);
  addNeural(
    'projection',
    new GPUNeuralMatMul({
      id: `${id}-projection`,
      device,
      rowCount: 1,
      innerWidth: width,
      columnCount: embeddingWidth,
      left: normalizedPool,
      right: {format: 'float32', values: plan.projection},
      output: {values: output.pooledEmbedding, status: {complete: stageComplete}}
    })
  );
  kernel(
    'unit-embedding',
    TINYCLIP_WORKGROUP_SIZE,
    [
      binding('pooledEmbedding', output.pooledEmbedding),
      binding('modelComplete', modelComplete),
      binding('embedding', output.embedding, 'read_write'),
      binding('complete', output.status.complete, 'read_write')
    ],
    getTinyCLIPNormalizationShader(embeddingWidth),
    `${IS_FINITE_VALUE_WGSL}\nvar<workgroup> parts: array<f32, ${TINYCLIP_WORKGROUP_SIZE}>;`,
    false
  );
  return nodes;
}
