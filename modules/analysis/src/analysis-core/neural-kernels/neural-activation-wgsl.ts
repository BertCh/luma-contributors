// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {validateRequirement} from '../kernels/gpu-contributor-utils';

const ACTIVATIONS = {
  identity: 'value',
  relu: 'max(value, 0.0)',
  gelu: '0.5 * value * (1.0 + tanh(0.7978845608 * value * (1.0 + 0.044715 * value * value)))',
  silu: 'value / (1.0 + exp(-value))',
  sigmoid: '1.0 / (1.0 + exp(-value))',
  tanh: 'tanh(value)'
} as const;

export type GPUNeuralActivationKind = keyof typeof ACTIVATIONS;

export function getNeuralActivationWGSL(id: string, activation: GPUNeuralActivationKind): string {
  validateRequirement(
    id,
    Object.hasOwn(ACTIVATIONS, activation),
    'activation must be identity, relu, gelu, silu, sigmoid or tanh'
  );
  return `fn activate(value: f32) -> f32 { return ${ACTIVATIONS[activation]}; }`;
}

export function getNeuralEpilogueWGSL(
  bias: boolean,
  residual: boolean,
  accumulator: string,
  column: string,
  index: string
): string {
  const biased = bias ? `${accumulator} + bias[biasOffset + ${column}]` : accumulator;
  const added = residual ? ` + residual[residualOffset + ${index}]` : '';
  return `values[valuesOffset + ${index}] = activate(${biased})${added};`;
}
