// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {captureConstructionFields} from '../kernels/construction-snapshot';
import {
  validateCapacity,
  validateGPUStorageBindingByteLength,
  validateMaximumCount,
  validateRequirement
} from '../kernels/gpu-contributor-utils';
import {
  neuralBinding,
  neuralElementCount,
  NeuralKernel,
  NEURAL_MAXIMUM_WORD_COUNT,
  NEURAL_WORKGROUP_SIZE,
  type GPUNeuralKernelOutput,
  type GPUNeuralKernelProps,
  type NeuralFloatView
} from './neural-kernel';
import {getNeuralLayerNormNodes, NEURAL_LAYER_NORM_WORKGROUP_BYTES} from './neural-layer-norm-wgsl';

export type GPUNeuralResidualLayerNormOutput = GPUNeuralKernelOutput & {
  /** Optional pre-normalization input + residual. Completeness covers both destinations. */
  residualSum?: NeuralFloatView;
};

export type GPUNeuralResidualLayerNormProps = Omit<GPUNeuralKernelProps, 'output'> & {
  rowCount: number;
  width: number;
  /** [rowCount, width] */
  input: NeuralFloatView;
  residual?: NeuralFloatView;
  /** Optional affine multiplier for each channel. */
  scale?: NeuralFloatView;
  /** Optional affine shift for each channel. */
  shift?: NeuralFloatView;
  /** Positive epsilon, packed by getGPUNeuralLayerNormParameterValues. */
  parameters: NeuralFloatView;
  output: GPUNeuralResidualLayerNormOutput;
};

/**
 * Normalizes rows of the residual stream with population variance and a fixed lane-tree order.
 * Compile-time: dimensions, view layouts and optional port presence. Per-frame: all view
 * contents, including epsilon. Invalid epsilon produces nonfinite normalized values.
 * The output values hold the scaled anchor-relative inputs until the final GPU pass.
 * Scratch holds one scale exponent per row. With a residual and no residualSum output, a
 * graph-owned float32 tensor also holds the rounded residual sums.
 */
export class GPUNeuralResidualLayerNorm extends NeuralKernel implements GPUCommandNodeProducer {
  constructor(props: GPUNeuralResidualLayerNormProps) {
    const {
      id = 'neural-residual-layer-norm',
      device,
      output,
      rowCount,
      width,
      input,
      residual,
      scale,
      shift,
      parameters
    } = captureConstructionFields(props, [
      'id',
      'device',
      'output',
      'rowCount',
      'width',
      'input',
      'residual',
      'scale',
      'shift',
      'parameters'
    ]);
    validateCapacity(id, 'rowCount', rowCount, 1, NEURAL_MAXIMUM_WORD_COUNT);
    validateCapacity(id, 'width', width, 1, NEURAL_MAXIMUM_WORD_COUNT);
    const outputLength = neuralElementCount(id, 'input element count', rowCount, width);
    validateRequirement(id, Boolean(output), 'output must supply values and status.complete');
    const outputFields = captureConstructionFields(output, ['values', 'status', 'residualSum']);
    const {residualSum} = outputFields;
    const bindings = [
      neuralBinding(id, 'input', input, 'float32', outputLength),
      neuralBinding(id, 'parameters', parameters, 'float32', 1)
    ];
    if (residual !== undefined)
      bindings.push(neuralBinding(id, 'residual', residual, 'float32', outputLength));
    if (scale !== undefined) bindings.push(neuralBinding(id, 'scale', scale, 'float32', width));
    if (shift !== undefined) bindings.push(neuralBinding(id, 'shift', shift, 'float32', width));
    if (residualSum !== undefined) {
      bindings.push(
        neuralBinding(id, 'output.residualSum', residualSum, 'float32', outputLength, 'read_write')
      );
    }
    super(id, device, outputFields, outputLength, {
      bindings,
      invocationCount: Math.max(outputLength, rowCount * NEURAL_WORKGROUP_SIZE),
      workgroupSize: [NEURAL_WORKGROUP_SIZE, 1],
      workgroupStorageBytes: NEURAL_LAYER_NORM_WORKGROUP_BYTES,
      computeNodeCount: residual || residualSum ? 3 : 2,
      bindingCount: 3 + Number(Boolean(scale)) + Number(Boolean(shift)),
      createProducer: values => {
        if (residual && !residualSum) {
          const scratchBytes = outputLength * Float32Array.BYTES_PER_ELEMENT;
          validateGPUStorageBindingByteLength(
            device,
            id,
            'residual sum scratch',
            scratchBytes,
            'reduce rowCount or width'
          );
          validateMaximumCount(
            id,
            'residual sum scratch byteLength',
            scratchBytes,
            device.limits.maxBufferSize
          );
        }
        const views = {input, residual, residualSum, values, parameters, scale, shift};
        return {
          getCommandNodes: graph => getNeuralLayerNormNodes(graph, id, rowCount, width, views)
        };
      }
    });
  }
}
