// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {captureConstructionFields} from '../../kernels/construction-snapshot';
import {validateCapacity} from '../../kernels/gpu-contributor-utils';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../kernels/wgsl-common';
import {getNeuralActivationWGSL} from '../neural-activation-wgsl';
import {
  neuralBinding,
  NeuralKernel,
  NEURAL_MAXIMUM_WORD_COUNT,
  type GPUNeuralKernelProps,
  type NeuralFloatView
} from '../neural-kernel';

export type GPUNeuralSwiGLUProps = GPUNeuralKernelProps & {
  width: number;
  gate: NeuralFloatView;
  up: NeuralFloatView;
};

/** Elementwise SiLU(gate) times up. Compile-time: width and layout. Per-frame: view contents. */
export class GPUNeuralSwiGLU extends NeuralKernel implements GPUCommandNodeProducer {
  constructor(props: GPUNeuralSwiGLUProps) {
    const {
      id = 'neural-swi-glu',
      device,
      output,
      width,
      gate,
      up
    } = captureConstructionFields(props, ['id', 'device', 'output', 'width', 'gate', 'up']);
    validateCapacity(id, 'width', width, 1, NEURAL_MAXIMUM_WORD_COUNT);
    super(id, device, output, width, {
      invocationCount: width,
      bindings: [
        neuralBinding(id, 'gate', gate, 'float32', width),
        neuralBinding(id, 'up', up, 'float32', width)
      ],
      declarations: GET_NAN_WGSL + IS_FINITE_VALUE_WGSL + getNeuralActivationWGSL(id, 'silu'),
      body: `
  let gateValue = gate[gateOffset + index];
  let upValue = up[upOffset + index];
  var result = getNaN();
  if (isFiniteValue(gateValue) && isFiniteValue(upValue)) {
    if (gateValue < -70.0 && upValue != 0.0) {
      // Keep a tiny negative SiLU tail until after multiplying by up. Below -70
      // the sigmoid denominator rounds to one in this expression.
      result = -sign(upValue) * exp(gateValue + (log(-gateValue) + log(abs(upValue))));
    } else {
      result = activate(gateValue) * upValue;
    }
  }
  values[valuesOffset + index] = result;`
    });
  }
}
