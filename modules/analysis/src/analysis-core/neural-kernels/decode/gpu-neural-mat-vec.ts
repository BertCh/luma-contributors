// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUMatVec} from '@luma.gl/graph/gpu-primitives';
import {type GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {captureConstructionFields} from '../../kernels/construction-snapshot';
import {validateCapacity} from '../../kernels/gpu-contributor-utils';
import {createWGSLKernelNode, getWGSLKernelBinding} from '../../kernels/wgsl-kernel-nodes';
import type {GPUNeuralWeights} from '../index';
import {
  neuralBinding,
  neuralElementCount,
  NeuralKernel,
  NEURAL_MAXIMUM_WORD_COUNT,
  NEURAL_WORKGROUP_SIZE,
  type GPUNeuralKernelProps,
  type NeuralFloatView
} from '../neural-kernel';
import {getNeuralWeightShader} from '../neural-quantized-weights';
import {
  DECODE_REDUCTION_WGSL,
  DECODE_REDUCTION_WORKGROUP_BYTES,
  MAXIMUM_DECODE_REDUCTION_WIDTH
} from './decode-reduction-wgsl';

/** Published GPUMatVec uses one 256-lane, 256-float reduction per row. */
const PUBLISHED_MAT_VEC_WORKGROUP_SIZE = 256;

export type GPUNeuralMatVecProps = GPUNeuralKernelProps & {
  inputWidth: number;
  outputWidth: number;
  input: NeuralFloatView;
  /** [outputWidth, inputWidth], using the shared group-quantized layout for int8/int4. */
  weights: GPUNeuralWeights;
  /** [outputWidth], added after the dot product. */
  bias?: NeuralFloatView;
};

/**
 * Decode projection with one workgroup per output channel and a fixed f32 lane tree.
 * Plain float32 projection uses published GPUMatVec. Quantized or biased projections
 * use a 64-lane tree with at most 65,536 input channels.
 * Compile-time: widths, weight layout and bias presence. Per-frame: all view contents.
 * Results outside the f32 intermediate range can fail the finite-result certificate.
 */
export class GPUNeuralMatVec extends NeuralKernel implements GPUCommandNodeProducer {
  constructor(props: GPUNeuralMatVecProps) {
    const {
      id = 'neural-mat-vec',
      device,
      output,
      inputWidth,
      outputWidth,
      input,
      weights,
      bias
    } = captureConstructionFields(props, [
      'id',
      'device',
      'output',
      'inputWidth',
      'outputWidth',
      'input',
      'weights',
      'bias'
    ]);
    validateCapacity(id, 'inputWidth', inputWidth, 1, NEURAL_MAXIMUM_WORD_COUNT);
    validateCapacity(id, 'outputWidth', outputWidth, 1, NEURAL_MAXIMUM_WORD_COUNT);
    neuralElementCount(id, 'weights element count', outputWidth, inputWidth);
    const weight = getNeuralWeightShader(
      id,
      weights,
      outputWidth,
      inputWidth,
      Boolean(device?.features.has('shader-f16'))
    );
    const floatWeights = weight.floatValues;
    const bindings = [neuralBinding(id, 'input', input, 'float32', inputWidth), weight.binding];
    if (floatWeights !== undefined && bias === undefined) {
      const workgroupSize = PUBLISHED_MAT_VEC_WORKGROUP_SIZE;
      super(id, device, output, outputWidth, {
        bindings,
        invocationCount: neuralElementCount(
          id,
          'outputWidth dispatch invocation count',
          outputWidth,
          workgroupSize
        ),
        workgroupSize: [workgroupSize, 1],
        workgroupStorageBytes: workgroupSize * Float32Array.BYTES_PER_ELEMENT,
        createProducer: values =>
          new GPUMatVec({
            id: `${id}-compute`,
            matrix: floatWeights,
            vector: input,
            output: values,
            rows: outputWidth,
            columns: inputWidth
          })
      });
      return;
    }

    validateCapacity(id, 'inputWidth', inputWidth, 1, MAXIMUM_DECODE_REDUCTION_WIDTH);
    if (bias !== undefined) bindings.push(neuralBinding(id, 'bias', bias, 'float32', outputWidth));
    const invocationCount = neuralElementCount(
      id,
      'outputWidth dispatch invocation count',
      outputWidth,
      NEURAL_WORKGROUP_SIZE
    );

    super(id, device, output, outputWidth, {
      bindings,
      invocationCount,
      workgroupSize: [NEURAL_WORKGROUP_SIZE, 1],
      workgroupStorageBytes: DECODE_REDUCTION_WORKGROUP_BYTES,
      createProducer: values => ({
        getCommandNodes: graph => [
          createWGSLKernelNode(graph, {
            id: `${id}-compute`,
            operation: id,
            invocationCount,
            workgroupSize: NEURAL_WORKGROUP_SIZE,
            guardIndex: false,
            bindings: [...bindings, getWGSLKernelBinding('values', values, 'read_write')],
            modules: weight.modules,
            declarations: weight.declarations + DECODE_REDUCTION_WGSL,
            body: `
  let row = workgroupIndex;
  if (row >= ${outputWidth}u) { return; }
  let lane = localInvocationIndex;
  var accumulator = 0.0;
  for (var channel = lane; channel < ${inputWidth}u; channel += ${NEURAL_WORKGROUP_SIZE}u) {
    accumulator += loadWeight(row, channel) * input[inputOffset + channel];
  }
  let projection = sumDecodeLanes(accumulator, lane);
  if (lane == 0u) {
    values[valuesOffset + row] = projection${bias === undefined ? '' : ' + bias[biasOffset + row]'};
  }`
          })
        ]
      })
    });
  }
}
