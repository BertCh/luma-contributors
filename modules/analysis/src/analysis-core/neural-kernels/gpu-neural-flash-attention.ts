// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import type {
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {captureConstructionFields} from '../kernels/construction-snapshot';
import {validateCapacity, validateRequirement} from '../kernels/gpu-contributor-utils';
import {getNeuralAttentionNodes, planNeuralAttention} from './neural-attention-wgsl';
import {
  neuralBinding,
  neuralElementCount,
  NeuralKernel,
  NEURAL_MAXIMUM_WORD_COUNT,
  NEURAL_WORKGROUP_SIZE,
  type GPUNeuralKernelProps,
  type NeuralFloatView
} from './neural-kernel';
import {getNeuralRotaryShader, type GPUNeuralRotaryTable} from './neural-rotary-wgsl';

export type GPUNeuralAttentionMask = {
  /** Additive logits shared on axes whose size is one. Negative infinity excludes a key. */
  values: NeuralFloatView;
  /** Defaults to the full [batchSize, headCount, queryCount, keyCount] shape. */
  shape?: readonly [number, number, number, number];
};

export type GPUNeuralFlashAttentionProps = GPUNeuralKernelProps & {
  batchSize: number;
  headCount: number;
  queryCount: number;
  keyCount: number;
  queryWidth: number;
  valueWidth: number;
  /** [batchSize, headCount, queryCount, queryWidth] */
  query: NeuralFloatView;
  /** [batchSize, headCount, keyCount, queryWidth] */
  key: NeuralFloatView;
  /** [batchSize, headCount, keyCount, valueWidth] */
  inputValues: NeuralFloatView;
  mask?: GPUNeuralAttentionMask;
  /** Packed by getGPUNeuralAttentionParameterValues. Contains scale bits and unsigned Q/K offsets. */
  parameters?: GraphDataView<'uint32'>;
  rotary?: {
    table: GPUNeuralRotaryTable;
  };
};

class NeuralFlashAttention extends NeuralKernel implements GPUCommandNodeProducer {
  constructor(props: GPUNeuralFlashAttentionProps, recoverCancelledDot: boolean) {
    const {
      id = 'neural-flash-attention',
      device,
      output,
      batchSize,
      headCount,
      queryCount,
      keyCount,
      queryWidth,
      valueWidth,
      query,
      key,
      inputValues,
      mask,
      parameters,
      rotary
    } = captureConstructionFields(props, [
      'id',
      'device',
      'output',
      'batchSize',
      'headCount',
      'queryCount',
      'keyCount',
      'queryWidth',
      'valueWidth',
      'query',
      'key',
      'inputValues',
      'mask',
      'parameters',
      'rotary'
    ]);
    const dimensions = {batchSize, headCount, queryCount, keyCount, queryWidth, valueWidth};
    for (const [name, count] of Object.entries(dimensions)) {
      validateCapacity(id, name, count, 1, NEURAL_MAXIMUM_WORD_COUNT);
    }
    const bindings = [
      neuralBinding(
        id,
        'query',
        query,
        'float32',
        neuralElementCount(id, 'query element count', batchSize, headCount, queryCount, queryWidth)
      ),
      neuralBinding(
        id,
        'key',
        key,
        'float32',
        neuralElementCount(id, 'key element count', batchSize, headCount, keyCount, queryWidth)
      ),
      neuralBinding(
        id,
        'inputValues',
        inputValues,
        'float32',
        neuralElementCount(
          id,
          'inputValues element count',
          batchSize,
          headCount,
          keyCount,
          valueWidth
        )
      )
    ];
    const outputLength = neuralElementCount(
      id,
      'output.values element count',
      batchSize,
      headCount,
      queryCount,
      valueWidth
    );
    let maskStrides: number[] | undefined;
    if (mask !== undefined) {
      validateRequirement(id, Boolean(mask), 'mask must supply a values view');
      const fullShape = [batchSize, headCount, queryCount, keyCount] as const;
      const {values, shape = fullShape} = captureConstructionFields(mask, ['values', 'shape']);
      validateRequirement(
        id,
        Array.isArray(shape) && shape.length === 4,
        'mask.shape must contain four dimensions'
      );
      const maskShape = [...shape];
      for (const [axis, allowed] of fullShape.entries()) {
        const count = maskShape[axis];
        validateRequirement(
          id,
          count === 1 || count === allowed,
          `mask.shape[${axis}] must be 1 or ${allowed}`
        );
      }
      const length = neuralElementCount(id, 'mask element count', ...maskShape);
      bindings.push(neuralBinding(id, 'mask', values, 'float32', length));
      maskStrides = maskShape.map((count, axis) =>
        count === 1 ? 0 : maskShape.slice(axis + 1).reduce((stride, size) => stride * size, 1)
      );
    }
    if (parameters !== undefined)
      bindings.push(neuralBinding(id, 'parameters', parameters, 'uint32', 3));
    let rotation;
    if (rotary !== undefined) {
      validateRequirement(id, Boolean(rotary), 'rotary must supply a table');
      const {table} = captureConstructionFields(rotary, ['table']);
      const {
        declarations,
        positionCount,
        bindings: rotaryBindings
      } = getNeuralRotaryShader(id, table, queryWidth, {
        query: queryCount,
        key: keyCount
      });
      rotation = {declarations, positionCount};
      bindings.push(...rotaryBindings);
    }

    const plan = {
      ...dimensions,
      maskStrides,
      parameters: parameters !== undefined,
      rotary: rotation,
      recoverCancelledDot: recoverCancelledDot && rotation === undefined && queryWidth > 1
    };
    const layout = planNeuralAttention(id, device, plan);
    super(id, device, output, outputLength, {
      bindings,
      workgroupSize: [NEURAL_WORKGROUP_SIZE, 1],
      workgroupStorageBytes: layout.tile.bytes,
      invocationCount: layout.invocationCount,
      computeNodeCount: 1 + layout.mergePasses,
      createProducer: values => ({
        getCommandNodes: graph => getNeuralAttentionNodes(graph, id, plan, layout, bindings, values)
      })
    });
  }
}

/**
 * Tiled multi-head attention with online softmax and optional fused rotary embedding of Q and K.
 * Fully masked rows are zeros. Nonfinite unmasked logits invalidate their output row.
 * Long key rows merge bounded tile summaries in a fixed binary tree. Wide channels use
 * lane-striped global loads. Compile-time: tensor and mask shapes, rotary layout and port
 * presence. Per-frame: all view contents, including scale and rotary offsets. The largest
 * summary binding is query rows × key tiles × (valueWidth + 3) float32 words.
 */
export class GPUNeuralFlashAttention extends NeuralFlashAttention {
  constructor(props: GPUNeuralFlashAttentionProps) {
    super(props, false);
  }
}

/** Uses the cached decoder's dot recovery for an already rotated causal prefix. @internal */
export function createGPUNeuralPrefillAttention(
  props: Omit<GPUNeuralFlashAttentionProps, 'rotary'>
): NeuralKernel {
  return new NeuralFlashAttention(props, true);
}
