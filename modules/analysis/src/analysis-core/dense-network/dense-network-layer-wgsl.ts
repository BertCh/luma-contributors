// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../kernels/wgsl-common';
import {
  DENSE_NETWORK_MAXIMUM_SINE_PHASE,
  getDenseNetworkActivationCode
} from './dense-network-parameters';

/**
 * Shader helpers for embedding dense layer evaluation. Accumulate the dot product in
 * input-channel order using denseNetworkWeightIndex; then add bias, optionally apply
 * denseNetworkStandardize with a stored anchor-relative value and mean, then
 * denseNetworkLayerNormAffine, and call denseNetworkActivate.
 * The exported DENSE_NETWORK_* activation codes match the TypeScript layer names.
 */
export const DENSE_NETWORK_LAYER_WGSL = /* wgsl */ `
${GET_NAN_WGSL}
${IS_FINITE_VALUE_WGSL}
const DENSE_NETWORK_IDENTITY: u32 = ${getDenseNetworkActivationCode('identity')}u;
const DENSE_NETWORK_RELU: u32 = ${getDenseNetworkActivationCode('relu')}u;
const DENSE_NETWORK_GELU: u32 = ${getDenseNetworkActivationCode('gelu')}u;
const DENSE_NETWORK_SINE: u32 = ${getDenseNetworkActivationCode('sine')}u;
const DENSE_NETWORK_TANH: u32 = ${getDenseNetworkActivationCode('tanh')}u;
const DENSE_NETWORK_SIGMOID: u32 = ${getDenseNetworkActivationCode('sigmoid')}u;

fn denseNetworkWeightIndex(weightOffset: u32, width: u32, inputChannel: u32, outputChannel: u32) -> u32 {
  return weightOffset + inputChannel * width + outputChannel;
}

fn denseNetworkStandardize(relativeValue: f32, relativeMean: f32, inverseStandardDeviation: f32) -> f32 {
  return (relativeValue - relativeMean) * inverseStandardDeviation;
}

// Used by the opposite-sign Huber tail. Cutting the normal exponent keeps the scale through
// reassociation. Small values cannot overflow when added and may use ordinary multiplication.
fn denseNetworkHalfMagnitude(magnitude: f32) -> f32 {
  let bits = bitcast<u32>(magnitude);
  if (bits >= 0x01000000u) { return bitcast<f32>(bits - 0x00800000u); }
  return 0.5 * magnitude;
}

fn denseNetworkLayerNormAffine(standardized: f32, scale: f32, shift: f32) -> f32 {
  return standardized * scale + shift;
}

fn denseNetworkGeluArgument(value: f32) -> f32 {
  return 1.5957691216 * value * (1.0 + 0.044715 * value * value);
}

// Keep the exponential in range when its scaled result can still be normal float32.
fn denseNetworkScaleExponential(multiplier: f32, exponent: f32) -> f32 {
  if (exponent >= -70.0) { return multiplier * exp(exponent); }
  if (multiplier == 0.0) { return 0.0; }
  return sign(multiplier) * exp(exponent + log(abs(multiplier)));
}

fn denseNetworkSinePhase(value: f32, sineFrequency: f32) -> f32 {
  if (!isFiniteValue(value) || !isFiniteValue(sineFrequency)) { return getNaN(); }
  let frequencyMagnitude = abs(sineFrequency);
  // Reject far-out phases before multiplying. Use a wider bound here so the exact
  // acceptance decision below still depends on the rounded float32 product.
  if (frequencyMagnitude > 1.0 && abs(value) > ${2 * DENSE_NETWORK_MAXIMUM_SINE_PHASE}.0 / frequencyMagnitude) {
    return getNaN();
  }
  let phase = sineFrequency * value;
  if (!isFiniteValue(phase) || abs(phase) > ${DENSE_NETWORK_MAXIMUM_SINE_PHASE}.0) {
    return getNaN();
  }
  let magnitude = abs(phase);
  let innerPi = 3.141592502593994; // Largest float32 below pi.
  if (magnitude <= innerPi) { return phase; }
  // Above pi every representable phase is exact in units of 2^-24 radians. Even 128
  // radians fits in u32. Subtract round(2*pi*2^24) per turn before returning to float32.
  let phaseUnits = u32(magnitude * 16777216.0);
  let turnUnits = 105414357u;
  let halfTurnUnits = turnUnits / 2u;
  let remainderUnits = (phaseUnits + halfTurnUnits) % turnUnits;
  let reduced = f32(i32(remainderUnits) - i32(halfTurnUnits)) * (1.0 / 16777216.0);
  return sign(phase) * clamp(reduced, -innerPi, innerPi);
}

fn denseNetworkSigmoid(value: f32) -> f32 {
  let exponential = exp(-abs(value));
  return select(exponential, 1.0, value >= 0.0) / (1.0 + exponential);
}

fn denseNetworkActivate(value: f32, activation: u32, sineFrequency: f32) -> f32 {
  if (!isFiniteValue(value)) { return getNaN(); }
  switch activation {
    case DENSE_NETWORK_RELU: { return max(0.0, value); }
    case DENSE_NETWORK_GELU: {
      if (value > 16.0) { return value; }
      if (value < -16.0) { return 0.0; }
      let argument = denseNetworkGeluArgument(value);
      if (argument >= 0.0) { return value / (1.0 + exp(-argument)); }
      return denseNetworkScaleExponential(value / (1.0 + exp(argument)), argument);
    }
    case DENSE_NETWORK_SINE: {
      let angle = denseNetworkSinePhase(value, sineFrequency);
      if (!isFiniteValue(angle)) { return getNaN(); }
      return sin(angle);
    }
    case DENSE_NETWORK_TANH: { return tanh(value); }
    case DENSE_NETWORK_SIGMOID: { return denseNetworkSigmoid(value); }
    default: { return value; }
  }
}

fn denseNetworkActivationDerivative(value: f32, activation: u32, sineFrequency: f32) -> f32 {
  if (!isFiniteValue(value)) { return getNaN(); }
  switch activation {
    case DENSE_NETWORK_RELU: { return select(0.0, 1.0, value > 0.0); }
    case DENSE_NETWORK_GELU: {
      if (value > 16.0) { return 1.0; }
      if (value < -16.0) { return 0.0; }
      let argument = denseNetworkGeluArgument(value);
      let exponential = exp(-abs(argument));
      let reciprocal = 1.0 / (1.0 + exponential);
      let slope = 1.5957691216 * (1.0 + 0.134145 * value * value);
      let scaledSlope = value * slope * reciprocal;
      if (argument >= 0.0) { return reciprocal * (1.0 + scaledSlope * exponential); }
      return denseNetworkScaleExponential(reciprocal * (1.0 + scaledSlope), argument);
    }
    case DENSE_NETWORK_SINE: {
      let angle = denseNetworkSinePhase(value, sineFrequency);
      if (!isFiniteValue(angle)) { return getNaN(); }
      return sineFrequency * cos(angle);
    }
    case DENSE_NETWORK_TANH: {
      if (abs(value) > 128.0) { return 0.0; }
      let exponent = -2.0 * abs(value);
      let denominator = 1.0 + exp(exponent);
      return exp(exponent + 1.3862943611198906) / (denominator * denominator);
    }
    case DENSE_NETWORK_SIGMOID: {
      let exponential = exp(-abs(value));
      let denominator = 1.0 + exponential;
      return exponential / (denominator * denominator);
    }
    default: { return 1.0; }
  }
}

fn denseNetworkActivationAdjoint(value: f32, activation: u32, sineFrequency: f32, upstream: f32) -> f32 {
  if (activation == DENSE_NETWORK_SIGMOID && isFiniteValue(value) && isFiniteValue(upstream)) {
    let exponent = -abs(value);
    let denominator = 1.0 + exp(exponent);
    return denseNetworkScaleExponential(upstream / (denominator * denominator), exponent);
  }
  return upstream * denseNetworkActivationDerivative(value, activation, sineFrequency);
}
`;
