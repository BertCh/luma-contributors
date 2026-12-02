// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPU_FITTING_MAXIMUM_PARAMETER_COUNT} from '../kernels/fitting-utils';
import {
  validateCapacity,
  validateFiniteNumber,
  validateMaximumCount,
  validateRequirement
} from '../kernels/gpu-contributor-utils';
import {getPhilox4x32, getPhiloxUnitFloat, PHILOX_PURPOSES} from '../kernels/philox-random';

export const DENSE_NETWORK_ID = 'dense-network';
/** Bounds per-row LayerNorm and loss loops and graph depth. */
export const DENSE_NETWORK_MAXIMUM_WIDTH = 1024;
export const DENSE_NETWORK_MAXIMUM_LAYERS = 32;

const DENSE_NETWORK_ACTIVATIONS = {
  identity: 0,
  relu: 1,
  gelu: 2,
  sine: 3,
  tanh: 4,
  sigmoid: 5
} as const;

export type GPUDenseNetworkLayer = Readonly<{
  width: number;
  activation?: keyof typeof DENSE_NETWORK_ACTIVATIONS;
  /** Affine LayerNorm of this layer's biased preactivation, before activation. */
  layerNorm?: boolean;
}>;

type DenseNetworkLayerLayout = Readonly<{
  inputWidth: number;
  width: number;
  activation: NonNullable<GPUDenseNetworkLayer['activation']>;
  /** W[inputChannel, outputChannel] is at weightOffset + inputChannel * width + outputChannel. */
  weightOffset: number;
  biasOffset: number;
  /** Present for affine LayerNorm. The bias is followed by gamma and then beta. */
  scaleOffset?: number;
  shiftOffset?: number;
}>;

export type GPUDenseNetworkLayout = Readonly<{
  inputWidth: number;
  outputWidth: number;
  parameterCount: number;
  layers: readonly DenseNetworkLayerLayout[];
}>;

/** Returns scalar float32 offsets into the caller's single parameter/gradient buffer. */
export function getGPUDenseNetworkLayout(
  inputWidth: number,
  layers: readonly GPUDenseNetworkLayer[]
): GPUDenseNetworkLayout {
  return planDenseNetworkLayout(DENSE_NETWORK_ID, inputWidth, layers);
}

export function planDenseNetworkLayout(
  id: string,
  inputWidth: number,
  layers: readonly GPUDenseNetworkLayer[]
): GPUDenseNetworkLayout {
  validateCapacity(id, 'inputWidth', inputWidth, 1, DENSE_NETWORK_MAXIMUM_WIDTH);
  validateRequirement(
    id,
    Array.isArray(layers),
    `layers must be an array with 1 to ${DENSE_NETWORK_MAXIMUM_LAYERS} layers`
  );
  validateCapacity(id, 'layers.length', layers.length, 1, DENSE_NETWORK_MAXIMUM_LAYERS);
  let parameterCount = 0;
  let previousWidth = inputWidth;
  const planned = Array.from(layers, (layer, index): DenseNetworkLayerLayout => {
    const width = layer?.width;
    const activation = layer?.activation ?? 'identity';
    const layerNorm = layer?.layerNorm;
    validateCapacity(id, `layers[${index}].width`, width, 1, DENSE_NETWORK_MAXIMUM_WIDTH);
    validateRequirement(
      id,
      Object.hasOwn(DENSE_NETWORK_ACTIVATIONS, activation),
      `layers[${index}].activation must be identity, relu, gelu, sine, tanh or sigmoid`
    );
    validateRequirement(
      id,
      layerNorm === undefined || typeof layerNorm === 'boolean',
      `layers[${index}].layerNorm must be boolean when supplied`
    );
    const weightOffset = parameterCount;
    const biasOffset = weightOffset + previousWidth * width;
    const scaleOffset = layerNorm ? biasOffset + width : undefined;
    const shiftOffset = scaleOffset === undefined ? undefined : scaleOffset + width;
    parameterCount = (shiftOffset ?? biasOffset) + width;
    const plan = Object.freeze({
      inputWidth: previousWidth,
      width,
      activation,
      weightOffset,
      biasOffset,
      scaleOffset,
      shiftOffset
    });
    previousWidth = width;
    return plan;
  });
  validateMaximumCount(id, 'parameterCount', parameterCount, GPU_FITTING_MAXIMUM_PARAMETER_COUNT);
  return Object.freeze({
    inputWidth,
    outputWidth: previousWidth,
    parameterCount,
    layers: Object.freeze(planned)
  });
}

export function getDenseNetworkActivationCode(activation: DenseNetworkLayerLayout['activation']) {
  return DENSE_NETWORK_ACTIVATIONS[activation];
}

export type GPUDenseNetworkControlSettings = {
  /** Per-layer sine w0, default 30. One entry per layer when supplied. */
  sineFrequencies?: readonly number[];
  /** Per-layer variance stabilizer, default 1e-5. One entry per layer when supplied. */
  layerNormEpsilons?: readonly number[];
  /** Positive Huber transition, default 1. */
  huberDelta?: number;
};

/** Limits keep the SIREN initialization scale usable in float32. */
export const DENSE_NETWORK_MINIMUM_FREQUENCY = Math.fround(1e-6);
export const DENSE_NETWORK_MAXIMUM_FREQUENCY = 1e6;
/** Bounds float32 phase rounding before the WGSL helper reduces to [-pi, pi]. */
export const DENSE_NETWORK_MAXIMUM_SINE_PHASE = 128;
/** Row statistics hold the scaled mean, variance, inverse stabilized deviation and scale exponent. */
export const DENSE_NETWORK_NORMALIZATION_WORDS = 4;
/** Backward statistics hold mean relative adjoint, projection and inverse scaled deviation. */
export const DENSE_NETWORK_NORMALIZATION_GRADIENT_WORDS = 3;
/** A parameter partial holds the rounded sum and its accumulated correction. */
export const DENSE_NETWORK_GRADIENT_PARTIAL_WORDS = 2;
/** A squared-loss partial holds the largest residual magnitude and a scaled sum of squares. */
export const DENSE_NETWORK_SQUARED_LOSS_PARTIAL_WORDS = 2;
/** Stays above the float32 normal floor on devices that flush subnormals. */
export const DENSE_NETWORK_MINIMUM_POSITIVE_CONTROL = Math.fround(1e-30);

export function getDenseNetworkControlCount(layerCount: number): number {
  return 2 * layerCount + 1;
}

/** Packed float32 controls: alternating sine frequency, LayerNorm epsilon; final word Huber delta. */
export function getGPUDenseNetworkControlValues(
  layout: GPUDenseNetworkLayout,
  settings: GPUDenseNetworkControlSettings = {}
): Float32Array {
  const layerCount = layout.layers.length;
  for (const name of ['sineFrequencies', 'layerNormEpsilons'] as const) {
    const values = settings[name];
    validateRequirement(
      DENSE_NETWORK_ID,
      !values || values.length === layerCount,
      `${name} must have ${layerCount} entries`
    );
  }
  const controls = new Float32Array(getDenseNetworkControlCount(layerCount));
  for (let layerIndex = 0; layerIndex < layerCount; layerIndex++) {
    const frequency = Math.fround(settings.sineFrequencies?.[layerIndex] ?? 30);
    const epsilon = Math.fround(settings.layerNormEpsilons?.[layerIndex] ?? 1e-5);
    validateRequirement(
      DENSE_NETWORK_ID,
      frequency >= DENSE_NETWORK_MINIMUM_FREQUENCY && frequency <= DENSE_NETWORK_MAXIMUM_FREQUENCY,
      `sineFrequencies[${layerIndex}] must be in [1e-6, 1e6] in float32`
    );
    validatePositiveControl(`layerNormEpsilons[${layerIndex}]`, epsilon);
    controls[2 * layerIndex] = frequency;
    controls[2 * layerIndex + 1] = epsilon;
  }
  const huberDelta = Math.fround(settings.huberDelta ?? 1);
  validatePositiveControl('huberDelta', huberDelta);
  controls[2 * layerCount] = huberDelta;
  return controls;
}

function validatePositiveControl(name: string, value: number): void {
  validateFiniteNumber(DENSE_NETWORK_ID, name, value);
  validateRequirement(
    DENSE_NETWORK_ID,
    value >= DENSE_NETWORK_MINIMUM_POSITIVE_CONTROL,
    `${name} must be at least 1e-30 in float32`
  );
}

/**
 * Seeded uniform weights, zero biases and LayerNorm shifts, unit LayerNorm scales.
 * Auto selects SIREN for sine layers, He for ReLU and Glorot otherwise. Explicit SIREN
 * also works for a linear readout, with that layer's supplied frequency setting.
 */
export function initializeGPUDenseNetworkParameters(
  layout: GPUDenseNetworkLayout,
  seed: readonly [number, number],
  options: {
    scheme?: 'auto' | 'glorot' | 'he' | 'siren';
    sineFrequencies?: readonly number[];
  } = {}
): Float32Array {
  validateCapacity(DENSE_NETWORK_ID, 'seedLow', seed[0], 0, 0xffffffff);
  validateCapacity(DENSE_NETWORK_ID, 'seedHigh', seed[1], 0, 0xffffffff);
  const scheme = options.scheme ?? 'auto';
  validateRequirement(
    DENSE_NETWORK_ID,
    scheme === 'auto' || scheme === 'glorot' || scheme === 'he' || scheme === 'siren',
    'scheme must be auto, glorot, he or siren'
  );
  const controls = getGPUDenseNetworkControlValues(layout, {
    sineFrequencies: options.sineFrequencies
  });
  const parameters = new Float32Array(layout.parameterCount);
  for (const [layerIndex, layer] of layout.layers.entries()) {
    const {activation, inputWidth, width, weightOffset, biasOffset, scaleOffset, shiftOffset} =
      layer;
    const initialization =
      scheme === 'auto'
        ? activation === 'relu'
          ? 'he'
          : activation === 'sine'
            ? 'siren'
            : 'glorot'
        : scheme;
    let bound = Math.sqrt(6 / (inputWidth + width));
    if (initialization === 'he') bound = Math.sqrt(6 / inputWidth);
    if (initialization === 'siren') {
      bound =
        layerIndex === 0 ? 1 / inputWidth : Math.sqrt(6 / inputWidth) / controls[2 * layerIndex];
    }
    // Counter word 2 distinguishes initialization (1) from fitting row order (0).
    for (let parameter = weightOffset; parameter < biasOffset; parameter += 4) {
      const words = getPhilox4x32(
        [parameter, layerIndex, 1, PHILOX_PURPOSES.fittingMinibatchOrder.id],
        seed
      );
      for (let lane = 0; lane < Math.min(4, biasOffset - parameter); lane++) {
        parameters[parameter + lane] = bound * (2 * getPhiloxUnitFloat(words[lane]) - 1);
      }
    }
    if (scaleOffset !== undefined) parameters.fill(1, scaleOffset, shiftOffset);
  }
  return parameters;
}
