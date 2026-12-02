// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {PHILOX_WGSL} from '../../analysis-core/kernels/philox-random';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  NEURAL_CELLULAR_AUTOMATON_PHILOX_PURPOSE,
  NEURAL_CELLULAR_AUTOMATON_PROBABILITY_SCALE
} from './neural-cellular-automaton-parameters';

// GPUConvolution flips its coefficients spatially. Supply the reversed Sobel stencils so that
// increasing column and row values produce positive x and y responses respectively.
const SOBEL_X_CONVOLUTION = [1, 0, -1, 2, 0, -2, 1, 0, -1].map(tap => tap / 8);
const SOBEL_Y_CONVOLUTION = [1, 2, 1, 0, 0, 0, -1, -2, -1].map(tap => tap / 8);

export function getNeuralCellularAutomatonInitializeBody(
  maximumSteps: number,
  channelCount: number,
  networkControlValues: Float32Array
): string {
  const assignments = (name: string, values: readonly number[] | Float32Array) =>
    Array.from(
      values,
      (value, index) => `${name}[${name}Offset + ${index}u] = f32(${value});`
    ).join('\n');
  return /* wgsl */ `
let requestedSteps = parameters[parametersOffset];
let probability = parameters[parametersOffset + 2u];
let threshold = bitcast<f32>(parameters[parametersOffset + 3u]);
let alphaChannel = parameters[parametersOffset + 4u];
let valid = requestedSteps <= ${maximumSteps}u &&
  probability <= ${NEURAL_CELLULAR_AUTOMATON_PROBABILITY_SCALE}u &&
  isFiniteValue(threshold) && threshold >= 0.0 && threshold <= 1.0 &&
  alphaChannel < ${channelCount}u;

// runState holds the requested step count, the committed step count and the complete flag.
runState[runStateOffset] = requestedSteps;
runState[runStateOffset + 1u] = 0u;
runState[runStateOffset + 2u] = u32(valid);
${assignments('sobelX', SOBEL_X_CONVOLUTION)}
${assignments('sobelY', SOBEL_Y_CONVOLUTION)}
${assignments('networkControls', networkControlValues)}
`;
}

export function getNeuralCellularAutomatonGridDeclarations(
  width: number,
  height: number,
  channelCount: number
): string {
  return /* wgsl */ `
const WIDTH: u32 = ${width}u;
const HEIGHT: u32 = ${height}u;
const CHANNEL_COUNT: u32 = ${channelCount}u;
const PLANE_LENGTH: u32 = ${width * (height + 1)}u;
`;
}

/** Deinterleave into vertically stacked channel images with a zero row between images. */
export const PACK_NEURAL_CELLULAR_AUTOMATON_PLANES_WGSL = /* wgsl */ `
let channel = index / PLANE_LENGTH;
let planeIndex = index % PLANE_LENGTH;
var value = 0.0;
if (planeIndex < WIDTH * HEIGHT) {
  value = state[stateOffset + planeIndex * CHANNEL_COUNT + channel];
}
stacked[stackedOffset + index] = value;
`;

/** Restore the notebook's three consecutive features per channel. */
export const GATHER_NEURAL_CELLULAR_AUTOMATON_PERCEPTION_WGSL = /* wgsl */ `
let cell = index / CHANNEL_COUNT;
let channel = index % CHANNEL_COUNT;
let planeIndex = channel * PLANE_LENGTH + cell;
let featureIndex = perceptionOffset + 3u * index;
perception[featureIndex] = stacked[stackedOffset + planeIndex];
perception[featureIndex + 1u] = gradientX[gradientXOffset + planeIndex];
perception[featureIndex + 2u] = gradientY[gradientYOffset + planeIndex];
`;

export function getNeuralCellularAutomatonLivenessDeclaration(
  binding: 'state' | 'candidate'
): string {
  return /* wgsl */ `
fn hasMatureNeighbor(cell: u32, alphaChannel: u32, threshold: f32) -> bool {
  let column = i32(cell % WIDTH);
  let row = i32(cell / WIDTH);
  for (var rowOffset = -1; rowOffset <= 1; rowOffset++) {
    let neighborRow = row + rowOffset;
    if (neighborRow < 0 || neighborRow >= i32(HEIGHT)) { continue; }
    for (var columnOffset = -1; columnOffset <= 1; columnOffset++) {
      let neighborColumn = column + columnOffset;
      if (neighborColumn < 0 || neighborColumn >= i32(WIDTH)) { continue; }
      let neighborCell = u32(neighborRow) * WIDTH + u32(neighborColumn);
      let alphaIndex = neighborCell * CHANNEL_COUNT + alphaChannel;
      if (${binding}[${binding}Offset + alphaIndex] > threshold) { return true; }
    }
  }
  return false;
}
`;
}

export const NEURAL_CELLULAR_AUTOMATON_CANDIDATE_DECLARATIONS = /* wgsl */ `
${PHILOX_WGSL}
${IS_FINITE_VALUE_WGSL}

struct ResidualSum {
  value: f32,
  valid: bool,
}

// Near the finite limit apply round-to-nearest-even explicitly. A sum between the
// largest finite value and the overflow midpoint rounds down to that finite value.
// Avoid evaluating the actual addition anywhere above the largest finite value.
fn addResidual(stateValue: f32, increment: f32) -> ResidualSum {
  if (!isFiniteValue(stateValue) || !isFiniteValue(increment)) {
    return ResidualSum(0.0, false);
  }
  let stateBits = bitcast<u32>(stateValue);
  let incrementBits = bitcast<u32>(increment);
  let signMask = 0x80000000u;
  let stateMagnitude = stateBits & ~signMask;
  let incrementMagnitude = incrementBits & ~signMask;
  let larger = max(stateMagnitude, incrementMagnitude);
  let smaller = min(stateMagnitude, incrementMagnitude);
  // Opposite signs cannot overflow. If both magnitudes are below 2^127,
  // their sum is at most the largest finite f32.
  if (((stateBits ^ incrementBits) & signMask) == 0u && larger >= 0x7f000000u) {
    let largestFinite = 0x7f7fffffu;
    // Float32 spacing in this binade is 2^104 and the integer difference fits 23 bits.
    let finiteGap = f32(largestFinite - larger) * bitcast<f32>(0x73800000u);
    if (smaller > bitcast<u32>(finiteGap)) {
      // Half a spacing is 2^103. The gap plus half a spacing fits exactly in 24 bits.
      let midpointGap = finiteGap + bitcast<f32>(0x73000000u);
      let rounded = bitcast<f32>((stateBits & signMask) | largestFinite);
      return ResidualSum(rounded, smaller < bitcast<u32>(midpointGap));
    }
  }
  return ResidualSum(stateValue + increment, true);
}
`;

export const NEURAL_CELLULAR_AUTOMATON_CANDIDATE_WGSL = /* wgsl */ `
if (networkComplete[networkCompleteOffset] == 0u) { return; }

let threshold = bitcast<f32>(parameters[parametersOffset + 3u]);
let alphaChannel = parameters[parametersOffset + 4u];
previouslyAlive[previouslyAliveOffset + index] = u32(hasMatureNeighbor(index, alphaChannel, threshold));
let probability = parameters[parametersOffset + 2u];
var updateCell = probability == ${NEURAL_CELLULAR_AUTOMATON_PROBABILITY_SCALE}u;
if (probability > 0u && !updateCell) {
  let committedSteps = atomicLoad(&runState[runStateOffset + 1u]);
  let counter = vec4<u32>(index, generation[generationOffset] + committedSteps, 0u, 0u);
  let key = vec2<u32>(parameters[parametersOffset + 1u], ${NEURAL_CELLULAR_AUTOMATON_PHILOX_PURPOSE}u);
  updateCell = (philox4x32(counter, key).x >> 8u) < probability;
}

let cellOffset = index * CHANNEL_COUNT;
for (var channel = 0u; channel < CHANNEL_COUNT; channel++) {
  let element = cellOffset + channel;
  var value = state[stateOffset + element];
  if (updateCell) {
    let sum = addResidual(value, prediction[predictionOffset + element]);
    if (!sum.valid) {
      atomicAnd(&runState[runStateOffset + 2u], 0u);
      return;
    }
    value = sum.value;
  }
  candidate[candidateOffset + element] = value;
}
`;

export const NEURAL_CELLULAR_AUTOMATON_COMMIT_WGSL = /* wgsl */ `
let threshold = bitcast<f32>(parameters[parametersOffset + 3u]);
let alphaChannel = parameters[parametersOffset + 4u];
let keepCell = previouslyAlive[previouslyAliveOffset + index] != 0u &&
  hasMatureNeighbor(index, alphaChannel, threshold);
let cellOffset = index * CHANNEL_COUNT;
for (var channel = 0u; channel < CHANNEL_COUNT; channel++) {
  let element = cellOffset + channel;
  state[stateOffset + element] = select(0.0, candidate[candidateOffset + element], keepCell);
}
`;
