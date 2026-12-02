// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUDenseNetworkLayout,
  type GPUDenseNetworkLayer,
  type GPUDenseNetworkLayout
} from '../../analysis-core/dense-network/index';
import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {PHILOX_PURPOSES} from '../../analysis-core/kernels/philox-random';

export const NEURAL_CELLULAR_AUTOMATON_ID = 'neural-cellular-automaton';
/** Bounds the per-cell channel loop and keeps the dense perception width at most 96. */
export const MAXIMUM_NEURAL_CELLULAR_AUTOMATON_CHANNELS = 32;
/** With 32 state channels, the two dense layers then fit under the dense parameter limit. */
export const MAXIMUM_NEURAL_CELLULAR_AUTOMATON_HIDDEN_WIDTH = 256;
/** Limits the number of unrolled simulation steps in one submission. */
export const MAXIMUM_NEURAL_CELLULAR_AUTOMATON_STEPS = 64;

export const NEURAL_CELLULAR_AUTOMATON_PARAMETER_COUNT = 5;
export const NEURAL_CELLULAR_AUTOMATON_PROBABILITY_SCALE = 2 ** 24;
export const NEURAL_CELLULAR_AUTOMATON_PHILOX_PURPOSE =
  PHILOX_PURPOSES.neuralCellularAutomatonUpdate.id;

export type GPUNeuralCellularAutomatonParameterOptions = {
  /** Number of steps requested this submission, at most the contributor's maximumSteps. */
  stepCount: number;
  /** Unsigned 32-bit seed for the cell update mask. Defaults to zero. */
  seed?: number;
  /** Probability of adding the full residual vector to a cell. Defaults to 0.5. */
  updateProbability?: number;
  /** A cell is mature when its alpha strictly exceeds this value. Defaults to 0.1. */
  aliveThreshold?: number;
  /** Channel name or index. Defaults to the channel named 'alpha', then index 3 or the last channel. */
  alphaChannel?: string | number;
};

export type GPUNeuralCellularAutomatonNetworkLayout = GPUDenseNetworkLayout & {
  /** Unique channel names in state order. The first dense input row for channel c is 3*c. */
  readonly channelNames: readonly string[];
};

/**
 * Pack step count, seed, probability, float32 threshold bits and the resolved alpha index.
 * @param layout - The same network layout used to pack model weights.
 */
export function getGPUNeuralCellularAutomatonParameterValues(
  layout: GPUNeuralCellularAutomatonNetworkLayout,
  settings: GPUNeuralCellularAutomatonParameterOptions
): Uint32Array {
  const {stepCount, seed = 0, updateProbability = 0.5, aliveThreshold = 0.1} = settings;
  const {channelNames} = layout;
  const namedAlpha = channelNames.indexOf('alpha');
  const {alphaChannel = namedAlpha < 0 ? Math.min(3, channelNames.length - 1) : namedAlpha} =
    settings;
  const id = NEURAL_CELLULAR_AUTOMATON_ID;
  validateCapacity(id, 'stepCount', stepCount, 0, MAXIMUM_NEURAL_CELLULAR_AUTOMATON_STEPS);
  validateCapacity(id, 'seed', seed, 0, 0xffffffff);
  validateRequirement(
    id,
    Number.isFinite(updateProbability) && updateProbability >= 0 && updateProbability <= 1,
    'updateProbability must be a finite number in [0, 1]'
  );
  validateFiniteNumber(id, 'aliveThreshold', aliveThreshold, 0, 1);
  const alphaIndex =
    typeof alphaChannel === 'string' ? channelNames.indexOf(alphaChannel) : alphaChannel;
  if (typeof alphaChannel === 'string') {
    validateRequirement(id, alphaIndex >= 0, 'alphaChannel must match one of layout.channelNames');
  }
  validateCapacity(id, 'alphaChannel', alphaIndex, 0, channelNames.length - 1);
  const thresholdBits = new Uint32Array(Float32Array.of(aliveThreshold).buffer)[0];
  return Uint32Array.of(
    stepCount,
    seed,
    Math.ceil(updateProbability * NEURAL_CELLULAR_AUTOMATON_PROBABILITY_SCALE),
    thresholdBits,
    alphaIndex
  );
}

export function getNeuralCellularAutomatonLayers(
  channelCount: number,
  hiddenWidth: number
): readonly GPUDenseNetworkLayer[] {
  return [
    {width: hiddenWidth, activation: 'relu'},
    {width: channelCount, activation: 'identity'}
  ];
}

export function validateNeuralCellularAutomatonNetworkShape(
  id: string,
  channelCount: number,
  hiddenWidth: number
): void {
  validateCapacity(id, 'channelCount', channelCount, 1, MAXIMUM_NEURAL_CELLULAR_AUTOMATON_CHANNELS);
  validateCapacity(
    id,
    'hiddenWidth',
    hiddenWidth,
    1,
    MAXIMUM_NEURAL_CELLULAR_AUTOMATON_HIDDEN_WIDTH
  );
}

/** Obtain the weight and bias offsets for channel-major [identity, Sobel-x, Sobel-y] features. */
export function getGPUNeuralCellularAutomatonNetworkLayout(
  channels: number | readonly string[],
  hiddenWidth: number = 128
): GPUNeuralCellularAutomatonNetworkLayout {
  const channelCount = typeof channels === 'number' ? channels : channels.length;
  validateNeuralCellularAutomatonNetworkShape(
    NEURAL_CELLULAR_AUTOMATON_ID,
    channelCount,
    hiddenWidth
  );
  const channelNames =
    typeof channels === 'number'
      ? Array.from({length: channelCount}, (_, channel) => `channel${channel}`)
      : Array.from(channels);
  validateRequirement(
    NEURAL_CELLULAR_AUTOMATON_ID,
    channelNames.every(name => typeof name === 'string' && name.trim().length > 0) &&
      new Set(channelNames).size === channelCount,
    'channelNames must contain one unique nonempty name per channel'
  );
  const layout = getGPUDenseNetworkLayout(
    3 * channelCount,
    getNeuralCellularAutomatonLayers(channelCount, hiddenWidth)
  );
  return Object.freeze({...layout, channelNames: Object.freeze(channelNames)});
}
