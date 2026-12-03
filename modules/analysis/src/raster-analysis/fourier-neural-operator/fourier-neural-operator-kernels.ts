// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {FourierNeuralOperatorPlan} from './fourier-neural-operator-parameters';

export function getFourierPackBody(cellCount: number, hiddenChannelCount: number, first: boolean) {
  return /* wgsl */ `
let spatialIndex = index % ${cellCount}u;
let channel = index / ${cellCount}u;
let value = hidden[hiddenOffset + spatialIndex * ${hiddenChannelCount}u + channel];
packed[packedOffset + 2u * index] = value;
packed[packedOffset + 2u * index + 1u] = 0.0;
${
  first
    ? `if (index == 0u && denseComplete[denseCompleteOffset] == 0u) {
  atomicAnd(&complete[completeOffset], 0u);
}`
    : ''
}
`;
}

export function getFourierMixBody(
  plan: FourierNeuralOperatorPlan,
  layer: FourierNeuralOperatorPlan['layers'][number]
): string {
  const {width, height, cellCount, hiddenChannelCount} = plan;
  const {modeCountX, modeCountY, negativeRowModeCount} = layer;
  const firstNegativeRow = height - negativeRowModeCount;
  return /* wgsl */ `
let frequency = index % ${cellCount}u;
let outputChannel = index / ${cellCount}u;
let column = frequency % ${width}u;
let row = frequency / ${width}u;

// Strictly negative x frequencies use the conjugate of (-x, -y). Both x boundary
// columns (DC and Nyquist) are handled directly. After inversion the real part
// projects those two columns onto their Hermitian component.
let mirrored = column > ${width / 2}u;
let storedColumn = select(column, ${width}u - column, mirrored);
let storedRow = select(row, (${height}u - row) % ${height}u, mirrored);
let selfConjugate = (storedColumn == 0u || storedColumn == ${width / 2}u) &&
                   (storedRow == 0u || storedRow == ${height / 2}u);
var mixed = vec2f(0.0);
var finite = isFiniteValue(spectrum[spectrumOffset + 2u * index]) &&
             isFiniteValue(spectrum[spectrumOffset + 2u * index + 1u]);
if (storedColumn < ${modeCountX}u && (storedRow < ${modeCountY}u || storedRow >= ${firstNegativeRow}u)) {
  var rowSlot = storedRow;
  if (storedRow >= ${firstNegativeRow}u) {
    rowSlot = ${modeCountY}u + storedRow - ${firstNegativeRow}u;
  }
  let modeSlot = rowSlot * ${modeCountX}u + storedColumn;
  let storedFrequency = storedRow * ${width}u + storedColumn;
  // The contraction is over at most MAXIMUM_FOURIER_NEURAL_OPERATOR_CHANNEL_COUNT (64) channels.
  for (var inputChannel = 0u; inputChannel < ${hiddenChannelCount}u; inputChannel++) {
    let valueIndex = spectrumOffset + 2u * (inputChannel * ${cellCount}u + storedFrequency);
    let weightIndex = spectralWeightsOffset +
      2u * ((modeSlot * ${hiddenChannelCount}u + inputChannel) * ${hiddenChannelCount}u + outputChannel);
    let valueReal = spectrum[valueIndex];
    let valueImaginary = spectrum[valueIndex + 1u];
    let weightReal = spectralWeights[weightIndex];
    let weightImaginary = spectralWeights[weightIndex + 1u];
    finite = finite && isFiniteValue(weightReal) && isFiniteValue(weightImaginary);
    // Check this product before it can overflow. Its contribution is discarded by the
    // real projection, but the complex transform requires float32 intermediates.
    let maximumFinite = bitcast<f32>(0x7f7fffffu);
    if (selfConjugate && abs(valueReal) >= 1.0 &&
        abs(weightImaginary) > maximumFinite / abs(valueReal)) {
      finite = false;
      continue;
    }
    mixed += vec2f(
      valueReal * weightReal - valueImaginary * weightImaginary,
      valueReal * weightImaginary + valueImaginary * weightReal
    );
  }
}
if (!finite || !isFiniteValue(mixed.x) || !isFiniteValue(mixed.y)) {
  atomicAnd(&complete[completeOffset], 0u);
}
filtered[filteredOffset + 2u * index] = mixed.x;
filtered[filteredOffset + 2u * index + 1u] = select(mixed.y, -mixed.y, mirrored);
`;
}

export function getFourierActivationBody(cellCount: number, hiddenChannelCount: number): string {
  return /* wgsl */ `
let spatialIndex = index / ${hiddenChannelCount}u;
let channel = index % ${hiddenChannelCount}u;
let inverseIndex = inverseOffset + 2u * (channel * ${cellCount}u + spatialIndex);
let preactivation = inverse[inverseIndex] + skipValues[skipValuesOffset + index];
let value = activate(preactivation);
if (!isFiniteValue(inverse[inverseIndex + 1u]) || !isFiniteValue(preactivation) ||
    !isFiniteValue(value) || (index == 0u && denseComplete[denseCompleteOffset] == 0u)) {
  atomicAnd(&complete[completeOffset], 0u);
}
hidden[hiddenOffset + index] = value;
`;
}
