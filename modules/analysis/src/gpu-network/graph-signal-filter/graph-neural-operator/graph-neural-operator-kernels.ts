// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {GRAPH_SIGNAL_CSR_EDGE_WGSL, GRAPH_SIGNAL_CSR_ROW_WGSL} from '../graph-signal-csr-wgsl';
import {GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_ROW_LENGTH} from '../graph-signal-filter-parameters';
import {GPU_GRAPH_NEURAL_OPERATOR_MAXIMUM_OPERAND_MAGNITUDE} from './graph-neural-operator-parameters';

export const ADMIT_NEURAL_OPERANDS_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
const MAXIMUM_OPERAND_MAGNITUDE: f32 = ${GPU_GRAPH_NEURAL_OPERATOR_MAXIMUM_OPERAND_MAGNITUDE}.0;

fn isAdmittedOperand(value: f32) -> bool {
  return isFiniteValue(value) && abs(value) <= MAXIMUM_OPERAND_MAGNITUDE;
}
`;

export const VALIDATE_NEURAL_CSR_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${GRAPH_SIGNAL_CSR_ROW_WGSL}
${GRAPH_SIGNAL_CSR_EDGE_WGSL}
`;

export function getValidateNeuralCSRBody(hasEdges: boolean, hasMask: boolean): string {
  return /* wgsl */ `
let first = offsets[offsetsOffset + index];
let last = offsets[offsetsOffset + index + 1u];
if (!isCSRRowAdmitted(index, first, last)) {
  atomicAnd(&usable[usableOffset], 0u);
  return;
}
${
  hasEdges
    ? /* wgsl */ `
var degree = 0.0;
var previousNeighbor = 0u;
let retainReceiver = ${hasMask ? 'vertexMask[vertexMaskOffset + index] != 0u' : 'true'};
for (var slot = 0u; slot < MAXIMUM_ROW_LENGTH && slot < last - first; slot++) {
  let edge = first + slot;
  let neighbor = neighbors[neighborsOffset + edge];
  let weight = edgeWeights[edgeWeightsOffset + edge];
  if (!isCSREdgeAdmitted(slot, neighbor, previousNeighbor, weight)) {
    atomicAnd(&usable[usableOffset], 0u);
    return;
  }
  previousNeighbor = neighbor;
  if (retainReceiver${hasMask ? ' && vertexMask[vertexMaskOffset + neighbor] != 0u' : ''}) {
    degree += weight;
  }
}
rowDegree[rowDegreeOffset + index] = degree;
`
    : ''
}`;
}

export const NORMALIZE_NEURAL_CSR_WGSL = /* wgsl */ `
override VERTEX_COUNT: u32;
const MAXIMUM_ROW_LENGTH: u32 = ${GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_ROW_LENGTH}u;
`;

export function getNormalizeNeuralCSRBody(hasMask: boolean): string {
  return /* wgsl */ `
// Invalid global CSR can have overlapping spans. Publish only empty offsets on failure,
// and never write a normalized slot until validation has certified all spans.
let admitted = usable[usableOffset] == 1u;
safeOffsets[safeOffsetsOffset + index] = select(0u, offsets[offsetsOffset + index], admitted);
if (!admitted || index == VERTEX_COUNT) { return; }
let first = offsets[offsetsOffset + index];
let last = offsets[offsetsOffset + index + 1u];
let degree = rowDegree[rowDegreeOffset + index];
for (var slot = 0u; slot < MAXIMUM_ROW_LENGTH && slot < last - first; slot++) {
  let edge = first + slot;
  ${hasMask ? 'let neighbor = neighbors[neighborsOffset + edge];' : ''}
  var normalizedWeight = 0.0;
  if (degree > 0.0${hasMask ? ' && vertexMask[vertexMaskOffset + neighbor] != 0u' : ''}) {
    normalizedWeight = edgeWeights[edgeWeightsOffset + edge] / degree;
  }
  normalizedWeights[normalizedWeightsOffset + edge] = normalizedWeight;
}
`;
}

export function getCheckNeuralWeightsBody(
  messageWeightLength: number,
  updateWeightLength: number,
  outputChannelCount: number
): string {
  return /* wgsl */ `
if ((index < ${messageWeightLength}u &&
     !isAdmittedOperand(messageWeights[messageWeightsOffset + index])) ||
    (index < ${updateWeightLength}u &&
     !isAdmittedOperand(updateWeights[updateWeightsOffset + index])) ||
    (index < ${outputChannelCount}u && !isAdmittedOperand(updateBias[updateBiasOffset + index]))) {
  atomicAnd(&usable[usableOffset], 0u);
}
`;
}

export function getPrepareNeuralSelfBody(
  inputChannelCount: number,
  updateChannelCount: number,
  hasMask: boolean
): string {
  return /* wgsl */ `
let vertex = index / ${inputChannelCount}u;
let channel = index % ${inputChannelCount}u;
let retained = ${hasMask ? 'vertexMask[vertexMaskOffset + vertex] != 0u' : 'true'};
let value = features[featuresOffset + index];
let admitted = isAdmittedOperand(value);
if (retained && !admitted) { atomicAnd(&usable[usableOffset], 0u); }
updateInput[updateInputOffset + vertex * ${updateChannelCount}u + channel] =
  select(0.0, value, retained && admitted);
`;
}

export function getStoreNeuralMeanChannelBody(inputChannelCount: number): string {
  return /* wgsl */ `
let value = channelMean[channelMeanOffset + index];
let finite = isFiniteValue(value);
if (!finite) { atomicAnd(&usable[usableOffset], 0u); }
neighborMean[neighborMeanOffset + index * ${inputChannelCount}u + CHANNEL] =
  select(0.0, value, finite);
`;
}

export function getPackNeuralMessagesBody(
  inputChannelCount: number,
  messageChannelCount: number,
  updateChannelCount: number
): string {
  return /* wgsl */ `
if (index == 0u && denseComplete[denseCompleteOffset] != 1u) {
  atomicAnd(&usable[usableOffset], 0u);
}
let vertex = index / ${messageChannelCount}u;
let channel = index % ${messageChannelCount}u;
updateInput[updateInputOffset + vertex * ${updateChannelCount}u + ${inputChannelCount}u + channel] =
  messages[messagesOffset + index];
`;
}

export function getPublishNeuralOutputBody(
  outputChannelCount: number,
  hasMask: boolean,
  relu: boolean
): string {
  return /* wgsl */ `
let vertex = index / ${outputChannelCount}u;
let valid = complete[completeOffset] == 1u${hasMask ? ' && vertexMask[vertexMaskOffset + vertex] != 0u' : ''};
var value = getNaN();
if (valid) {
  value = updateResult[updateResultOffset + index];
  ${relu ? 'value = max(0.0, value);' : ''}
}
values[valuesOffset + index] = value;
if (index % ${outputChannelCount}u == 0u) {
  validity[validityOffset + vertex] = u32(valid);
}
`;
}
