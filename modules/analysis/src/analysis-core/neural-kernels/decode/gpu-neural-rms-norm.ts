// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {captureConstructionFields} from '../../kernels/construction-snapshot';
import {validateCapacity} from '../../kernels/gpu-contributor-utils';
import {createWGSLKernelNode, getWGSLKernelBinding} from '../../kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../kernels/wgsl-common';
import {
  neuralBinding,
  neuralElementCount,
  NeuralKernel,
  NEURAL_MAXIMUM_WORD_COUNT,
  NEURAL_POWER_OF_TWO_SCALE_WGSL,
  NEURAL_WORKGROUP_SIZE,
  type GPUNeuralKernelProps,
  type NeuralFloatView
} from '../neural-kernel';
import {
  DECODE_MAXIMUM_MAGNITUDE_WGSL,
  DECODE_REDUCTION_WGSL,
  DECODE_REDUCTION_WORKGROUP_BYTES,
  MAXIMUM_DECODE_REDUCTION_WIDTH
} from './decode-reduction-wgsl';

export type GPUNeuralRMSNormProps = GPUNeuralKernelProps & {
  rowCount: number;
  width: number;
  /** [rowCount, width] */
  input: NeuralFloatView;
  /** Optional per-channel multiplier of length width. */
  scale?: NeuralFloatView;
  /** One float32 epsilon, packed by getGPUNeuralRMSNormParameterValues. */
  parameters: NeuralFloatView;
};

/**
 * Divides each row by sqrt(mean(input²) + epsilon), then applies the optional channel scale.
 * Rescales by a power of two before squaring and reduces in a fixed lane tree. Invalid epsilon
 * or a nonfinite input row writes NaNs for that row. With a nonzero channel scale, a nonzero
 * input whose rescaled or normalized intermediate falls below the normal float32 range
 * writes NaN for that channel and clears complete. Compile-time: layout and scale presence.
 * Per-frame: input, scale and epsilon contents.
 */
export class GPUNeuralRMSNorm extends NeuralKernel implements GPUCommandNodeProducer {
  constructor(props: GPUNeuralRMSNormProps) {
    const {
      id = 'neural-rms-norm',
      device,
      output,
      rowCount,
      width,
      input,
      scale,
      parameters
    } = captureConstructionFields(props, [
      'id',
      'device',
      'output',
      'rowCount',
      'width',
      'input',
      'scale',
      'parameters'
    ]);
    validateCapacity(id, 'rowCount', rowCount, 1, NEURAL_MAXIMUM_WORD_COUNT);
    validateCapacity(id, 'width', width, 1, MAXIMUM_DECODE_REDUCTION_WIDTH);
    const outputLength = neuralElementCount(id, 'input element count', rowCount, width);
    const invocationCount = neuralElementCount(
      id,
      'rowCount dispatch invocation count',
      rowCount,
      NEURAL_WORKGROUP_SIZE
    );
    const bindings = [
      neuralBinding(id, 'input', input, 'float32', outputLength),
      neuralBinding(id, 'parameters', parameters, 'float32', 1)
    ];
    if (scale !== undefined) bindings.push(neuralBinding(id, 'scale', scale, 'float32', width));

    super(id, device, output, outputLength, {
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
            declarations:
              GET_NAN_WGSL +
              IS_FINITE_VALUE_WGSL +
              NEURAL_POWER_OF_TWO_SCALE_WGSL +
              DECODE_REDUCTION_WGSL +
              DECODE_MAXIMUM_MAGNITUDE_WGSL,
            body: `
  let row = workgroupIndex;
  if (row >= ${rowCount}u) { return; }
  let lane = localInvocationIndex;
  let base = row * ${width}u;
  let epsilon = parameters[parametersOffset];
  var laneMagnitude = 0u;
  for (var channel = lane; channel < ${width}u; channel += ${NEURAL_WORKGROUP_SIZE}u) {
    laneMagnitude = max(laneMagnitude, bitcast<u32>(input[inputOffset + base + channel]) & 0x7fffffffu);
  }
  let maximumBits = maximumDecodeMagnitude(laneMagnitude, lane);
  let valid = maximumBits < 0x7f800000u && isFiniteValue(epsilon) && epsilon >= 0x1p-126f;
  var exponent = 0;
  var scaledEpsilonRoot = 0.0;
  if (valid) {
    let epsilonRoot = sqrt(epsilon);
    exponent = frexp(epsilonRoot).exp;
    if (maximumBits != 0u) {
      exponent = max(exponent, frexp(bitcast<f32>(maximumBits)).exp);
    }
    scaledEpsilonRoot = shrinkNeuralValue(epsilonRoot, exponent);
  }
  var squared = 0.0;
  for (var channel = lane; channel < ${width}u; channel += ${NEURAL_WORKGROUP_SIZE}u) {
    if (valid) {
      let scaled = shrinkNeuralValue(input[inputOffset + base + channel], exponent);
      squared += scaled * scaled;
    }
  }
  let meanSquared = sumDecodeLanes(squared, lane) / f32(${width}u);
  for (var channel = lane; channel < ${width}u; channel += ${NEURAL_WORKGROUP_SIZE}u) {
    let word = base + channel;
    var result = getNaN();
    if (valid) {
      let inputValue = input[inputOffset + word];
      let scaled = shrinkNeuralValue(inputValue, exponent);
      let normalized = scaled * inverseSqrt(meanSquared + scaledEpsilonRoot * scaledEpsilonRoot);
      ${
        scale === undefined
          ? 'result = normalized;'
          : `
      let gain = scale[scaleOffset + channel];
      let inputMagnitude = bitcast<u32>(inputValue) & 0x7fffffffu;
      let gainMagnitude = bitcast<u32>(gain) & 0x7fffffffu;
      let scaledMagnitude = bitcast<u32>(scaled) & 0x7fffffffu;
      let normalizedMagnitude = bitcast<u32>(normalized) & 0x7fffffffu;
      // An intermediate subject to underflow or flushing cannot be recovered by the gain.
      let lostIntermediate = inputMagnitude != 0u && gainMagnitude != 0u &&
        min(scaledMagnitude, normalizedMagnitude) < 0x00800000u;
      if (isFiniteValue(gain) && !lostIntermediate) { result = normalized * gain; }`
      }
    }
    values[valuesOffset + word] = result;
  }`
          })
        ]
      })
    });
  }
}
