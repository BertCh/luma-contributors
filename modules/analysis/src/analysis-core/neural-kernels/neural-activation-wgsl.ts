// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {validateRequirement} from '../kernels/gpu-contributor-utils';

const ACTIVATIONS = {
  identity: 'value',
  relu: 'max(value, 0.0)',
  gelu: 'activateGelu(value)',
  silu: 'activateSilu(value)',
  sigmoid: '1.0 / (1.0 + exp(-value))',
  tanh: 'tanh(value)'
} as const;

// Use the exponential form of tanh-approximate GELU from the dense network.
const NEURAL_ACTIVATION_TAIL_WGSL = /* wgsl */ `
fn scaleActivationExponential(multiplier: f32, exponent: f32) -> f32 {
  if (exponent >= -70.0) { return multiplier * exp(exponent); }
  return sign(multiplier) * exp(exponent + log(abs(multiplier)));
}
`;

const GELU_WGSL = /* wgsl */ `
fn activateGelu(value: f32) -> f32 {
  // Limit the cubic to the range where it can affect the float32 result.
  if (value > 16.0) { return value; }
  if (value < -16.0) { return 0.0; }
  let argument = 1.5957691216 * value * (1.0 + 0.044715 * value * value);
  if (argument >= 0.0) { return value / (1.0 + exp(-argument)); }
  return scaleActivationExponential(value / (1.0 + exp(argument)), argument);
}
`;

const SILU_WGSL = /* wgsl */ `
fn activateSilu(value: f32) -> f32 {
  if (value >= 0.0) { return value / (1.0 + exp(-value)); }
  if (value < -128.0) { return 0.0; }
  return scaleActivationExponential(value / (1.0 + exp(value)), value);
}
`;

export type GPUNeuralActivationKind = keyof typeof ACTIVATIONS;

export function getNeuralActivationWGSL(id: string, activation: GPUNeuralActivationKind): string {
  validateRequirement(
    id,
    Object.hasOwn(ACTIVATIONS, activation),
    'activation must be identity, relu, gelu, silu, sigmoid or tanh'
  );
  const tail =
    activation === 'gelu'
      ? NEURAL_ACTIVATION_TAIL_WGSL + GELU_WGSL
      : activation === 'silu'
        ? NEURAL_ACTIVATION_TAIL_WGSL + SILU_WGSL
        : '';
  const retainNonfinite = tail
    ? 'if ((bitcast<u32>(value) & 0x7fffffffu) >= 0x7f800000u) { return value; }'
    : '';
  return `${tail}fn activate(value: f32) -> f32 {
    ${retainNonfinite}
    return ${ACTIVATIONS[activation]};
  }`;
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
