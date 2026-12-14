// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {CLOUD_MASK_CLASS_COUNT, CLOUD_MASK_REDUCTION_WIDTH} from './cloud-mask-parameters';
import type {CloudStep} from './cloud-mask-plan';

type FloatView = GraphDataView<'float32'>;

const MERGE_MOMENTS = /* wgsl */ `
fn mergeMoments(left: vec4<f32>, right: vec4<f32>) -> vec4<f32> {
  if (left.x == 0.0) { return right; }
  if (right.x == 0.0) { return left; }
  let count = left.x + right.x;
  // Store count, anchor, anchor-relative mean and centered sum of squares separately.
  let delta = (right.y - left.y) + (right.z - left.z);
  let fraction = right.x / count;
  return vec4<f32>(
    count, left.y, left.z + delta * fraction, left.w + right.w + delta * delta * left.x * fraction
  );
}`;

function getReductionShader(step: CloudStep) {
  const {kernel, output} = step;
  if (
    kernel.kind !== 'normal-moments' &&
    kernel.kind !== 'spatial-mean' &&
    kernel.kind !== 'covariance-moments'
  ) {
    return undefined;
  }
  const {first, sourceArea} = kernel;
  const words = output.height;
  const width = CLOUD_MASK_REDUCTION_WIDTH;
  let source: string;
  if (kernel.kind === 'normal-moments') {
    source = first
      ? /* wgsl */ `
      let address = group * SOURCE_AREA + position;
      if (tileValidity[tileValidityOffset + address] != 0u) {
        value = vec4<f32>(1.0, sourceValues[sourceValuesOffset + address], 0.0, 0.0);
      }`
      : /* wgsl */ `
      let address = group * 4u * SOURCE_AREA + position;
      value = vec4<f32>(sourceValues[sourceValuesOffset + address],
        sourceValues[sourceValuesOffset + address + SOURCE_AREA],
        sourceValues[sourceValuesOffset + address + 2u * SOURCE_AREA],
        sourceValues[sourceValuesOffset + address + 3u * SOURCE_AREA]);`;
  } else if (kernel.kind === 'covariance-moments') {
    source = first
      ? /* wgsl */ `
      let query = group / HEAD_WIDTH;
      let key = (query / HEAD_WIDTH) * HEAD_WIDTH + group % HEAD_WIDTH;
      let queryValue = sourceValues[sourceValuesOffset + query * SOURCE_AREA + position];
      let keyValue = sourceValues[sourceValuesOffset + (CHANNEL_COUNT + key) * SOURCE_AREA + position];
      value = vec4<f32>(queryValue * keyValue, queryValue * queryValue, keyValue * keyValue, 0.0);`
      : /* wgsl */ `
      let address = group * 3u * SOURCE_AREA + position;
      value = vec4<f32>(sourceValues[sourceValuesOffset + address],
        sourceValues[sourceValuesOffset + address + SOURCE_AREA],
        sourceValues[sourceValuesOffset + address + 2u * SOURCE_AREA], 0.0);`;
  } else {
    source = /* wgsl */ `
      value.x = sourceValues[sourceValuesOffset + group * SOURCE_AREA + position]
        ${first ? '/ f32(SOURCE_AREA)' : ''};`;
  }
  const combine =
    kernel.kind === 'normal-moments'
      ? 'mergeMoments(partials[localInvocationIndex], partials[localInvocationIndex + stride])'
      : 'partials[localInvocationIndex] + partials[localInvocationIndex + stride]';
  const constants = {
    SOURCE_AREA: sourceArea,
    PARTIAL_COUNT: output.width,
    PARTIAL_WORDS: words,
    ...(kernel.kind === 'covariance-moments' && first
      ? {HEAD_WIDTH: kernel.headWidth, CHANNEL_COUNT: output.channels / kernel.headWidth}
      : {})
  };
  return {
    workgroupSize: width,
    guardIndex: false,
    invocationCount: output.channels * output.width * width,
    constants,
    declarations: /* wgsl */ `
${Object.keys(constants)
  .map(name => `override ${name}: u32;`)
  .join('\n')}
var<workgroup> partials: array<vec4<f32>, ${width}>;
${kernel.kind === 'normal-moments' ? MERGE_MOMENTS : ''}`,
    body: /* wgsl */ `
// All lanes in an excess dispatch group take this exit together, before any barrier.
if (workgroupIndex >= INVOCATION_COUNT / ${width}u) { return; }
let group = workgroupIndex / PARTIAL_COUNT;
let partialIndex = workgroupIndex % PARTIAL_COUNT;
let position = partialIndex * ${width}u + localInvocationIndex;
var value = vec4<f32>(0.0);
if (position < SOURCE_AREA) { ${source} }
partials[localInvocationIndex] = value;
workgroupBarrier();
for (var stride = ${width / 2}u; stride > 0u; stride >>= 1u) {
  if (localInvocationIndex < stride) {
    partials[localInvocationIndex] = ${combine};
  }
  workgroupBarrier();
}
if (localInvocationIndex == 0u) {
  let address = resultOffset + group * PARTIAL_WORDS * PARTIAL_COUNT + partialIndex;
  for (var word = 0u; word < PARTIAL_WORDS; word++) {
    result[address + word * PARTIAL_COUNT] = partials[0][word];
  }
}`
  };
}

function getStepBody(step: CloudStep, hasTileStatistics: boolean, hasTileStatus: boolean) {
  const {kernel, output, inputs} = step;
  const [first] = inputs;
  const area = output.width * output.height;
  const read = 'sourceValues[sourceValuesOffset + index]';
  const other = 'otherValues[otherValuesOffset + index]';
  switch (kernel.kind) {
    case 'normal-relative':
      // Materialize the anchor subtraction before normalizing to prevent reassociation with the mean.
      return /* wgsl */ `
let channel = index / ${kernel.area}u;
let anchor = otherValues[otherValuesOffset + channel * 4u + 1u];
result[resultOffset + index] = ${read} - anchor;`;
    case 'normalize':
      return /* wgsl */ `
  let channel = index / ${kernel.area}u;
  let statistics = otherValuesOffset + channel * 4u;
  let count = otherValues[statistics];
  let relativeMean = otherValues[statistics + 2u];
  let variance = otherValues[statistics + 3u] / max(count, 1.0);
  var normalized = 0.0;
  if (tileValidity[tileValidityOffset + index] != 0u && variance > 0.0) {
    normalized = (${read} - relativeMean) * inverseSqrt(variance);
  }
  result[resultOffset + index] = normalized;`;
    case 'gate':
      return `result[resultOffset + index] = ${read} * otherValues[otherValuesOffset + index / ${area}u];`;
    case 'add':
      return `result[resultOffset + index] = ${read} + ${other};`;
    case 'scaled-add':
      return `result[resultOffset + index] = ${read} + weights[weightsOffset + index / ${area}u] * ${other};`;
    case 'relu':
      return `result[resultOffset + index] = max(0.0, ${read});`;
    case 'mish':
      return /* wgsl */ `
let value = ${read};
let exponential = exp(-abs(value));
let softplus = max(value, 0.0) + select(log(1.0 + exponential), exponential, exponential < 0.0001);
result[resultOffset + index] = value * tanh(softplus);`;
    case 'gelu':
      // x * Phi(x). The A&S 7.1.26 erfc polynomial evaluates the smaller tail directly
      // with about 1.5e-7 absolute erfc error, avoiding cancellation for negative inputs.
      return /* wgsl */ `
let value = ${read};
let magnitude = abs(value) * 0.7071067811865476;
let inverse = 1.0 / (1.0 + 0.3275911 * magnitude);
let polynomial = ((((1.061405429 * inverse - 1.453152027) * inverse + 1.421413741) * inverse
  - 0.284496736) * inverse + 0.254829592) * inverse;
let tail = 0.5 * polynomial * exp(-magnitude * magnitude);
result[resultOffset + index] = value * select(1.0 - tail, tail, value < 0.0);`;
    case 'affine':
      return /* wgsl */ `
let channel = index / ${area}u;
result[resultOffset + index] = ${read} * weights[weightsOffset + channel]
  + weights[weightsOffset + ${output.channels}u + channel];`;
    case 'layer-relative':
      // The shared neural LayerNorm uses a separate pass for this subtraction. In NCHW
      // the anchor is channel zero at the same pixel, rather than the first word of a row.
      return /* wgsl */ `
let anchor = sourceValues[sourceValuesOffset + index % ${area}u];
result[resultOffset + index] = ${read} - anchor;`;
    case 'layer-norm':
      // One spatial site per invocation, with only the fixed EdgeNeXt channel axis serial.
      return /* wgsl */ `
var sum = 0.0;
for (var channel = 0u; channel < ${output.channels}u; channel++) {
  sum += sourceValues[sourceValuesOffset + channel * ${area}u + index];
}
let mean = sum / ${output.channels}.0;
var sumSquared = 0.0;
for (var channel = 0u; channel < ${output.channels}u; channel++) {
  let centered = sourceValues[sourceValuesOffset + channel * ${area}u + index] - mean;
  sumSquared += centered * centered;
}
let inverse = inverseSqrt(sumSquared / ${output.channels}.0 + 0.000001);
for (var channel = 0u; channel < ${output.channels}u; channel++) {
  let address = channel * ${area}u + index;
  let centered = sourceValues[sourceValuesOffset + address] - mean;
  result[resultOffset + address] = (centered * inverse) * weights[weightsOffset + channel]
    + weights[weightsOffset + ${output.channels}u + channel];
}`;
    case 'nearest':
      return /* wgsl */ `
let channel = index / ${area}u;
let row = (index % ${area}u) / ${output.width}u;
let column = index % ${output.width}u;
let sourceRow = (row * ${first.height}u) / ${output.height}u;
let sourceColumn = (column * ${first.width}u) / ${output.width}u;
let address = (channel * ${first.height}u + sourceRow) * ${first.width}u + sourceColumn;
result[resultOffset + index] = sourceValues[sourceValuesOffset + address];`;
    case 'shuffle':
      return /* wgsl */ `
let channel = index / ${area}u;
let row = (index % ${area}u) / ${output.width}u;
let column = index % ${output.width}u;
let sourceChannel = channel * 4u + (row % 2u) * 2u + column % 2u;
let address = (sourceChannel * ${first.height}u + row / 2u) * ${first.width}u + column / 2u;
result[resultOffset + index] = sourceValues[sourceValuesOffset + address];`;
    case 'slice':
      return `result[resultOffset + index] = sourceValues[sourceValuesOffset + ${kernel.startChannel! * area}u + index];`;
    case 'concatenate':
      return /* wgsl */ `
if (index < ${first.length}u) {
  result[resultOffset + index] = ${read};
} else {
  result[resultOffset + index] = otherValues[otherValuesOffset + index - ${first.length}u];
}`;
    case 'fourier':
      return /* wgsl */ `
let channel = index / ${area}u;
let frequency = (channel % 32u) / 2u;
let row = (index % ${area}u) / ${output.width}u;
let column = index % ${output.width}u;
let coordinate = select(f32(row + 1u) / (${output.height}.0 + 0.000001),
  f32(column + 1u) / (${output.width}.0 + 0.000001), channel >= 32u);
let angle = coordinate * 6.283185307179586 / pow(10000.0, f32(frequency) / 16.0);
result[resultOffset + index] = select(sin(angle), cos(angle), channel % 2u == 1u);`;
    case 'covariance-softmax':
      return /* wgsl */ `
let address = sourceValuesOffset + index * ${kernel.headWidth * 3}u;
let temperature = weights[weightsOffset + index / ${kernel.headWidth}u];
var logits: array<f32, ${kernel.headWidth}>;
var maximum = -3.402823466e+38;
var finiteRow = isFiniteValue(temperature);
for (var key = 0u; key < ${kernel.headWidth}u; key++) {
  let pair = address + key * 3u;
  let dotProduct = sourceValues[pair];
  let querySquare = sourceValues[pair + 1u];
  let keySquare = sourceValues[pair + 2u];
  finiteRow = finiteRow && isFiniteValue(dotProduct) && isFiniteValue(querySquare)
    && isFiniteValue(keySquare);
  let queryNorm = max(0.000000000001, sqrt(querySquare));
  let keyNorm = max(0.000000000001, sqrt(keySquare));
  let logit = (dotProduct / queryNorm / keyNorm) * temperature;
  finiteRow = finiteRow && isFiniteValue(logit);
  logits[key] = logit;
  maximum = max(maximum, logit);
}
if (!finiteRow) {
  ${hasTileStatus ? 'atomicAnd(&tileComplete[tileCompleteOffset], 0u);' : ''}
  for (var key = 0u; key < ${kernel.headWidth}u; key++) {
    result[resultOffset + index * ${kernel.headWidth}u + key] = 0.0;
  }
  return;
}
var denominator = 0.0;
for (var key = 0u; key < ${kernel.headWidth}u; key++) {
  denominator += exp(logits[key] - maximum);
}
for (var key = 0u; key < ${kernel.headWidth}u; key++) {
  result[resultOffset + index * ${kernel.headWidth}u + key] = exp(logits[key] - maximum) / denominator;
}`;
    case 'covariance-apply':
      return /* wgsl */ `
let query = index / ${area}u;
let pixel = index % ${area}u;
let firstKey = (query / ${kernel.headWidth}u) * ${kernel.headWidth}u;
var value = 0.0;
for (var key = 0u; key < ${kernel.headWidth}u; key++) {
  let valuesAddress = (${output.channels * 2}u + firstKey + key) * ${area}u + pixel;
  let attention = otherValues[otherValuesOffset + query * ${kernel.headWidth}u + key];
  value += attention * sourceValues[sourceValuesOffset + valuesAddress];
}
result[resultOffset + index] = value;`;
    case 'prediction':
      return /* wgsl */ `
let pixel = index % ${area}u;
let supported = tileValidity[tileValidityOffset + pixel] != 0u ||
  tileValidity[tileValidityOffset + ${area}u + pixel] != 0u ||
  tileValidity[tileValidityOffset + ${area * 2}u + pixel] != 0u;
var valid = supported ${hasTileStatus ? '&& tileComplete[tileCompleteOffset] != 0u' : ''};
${
  hasTileStatistics
    ? /* wgsl */ `
for (var band = 0u; band < 3u; band++) {
  let offset = tileStatisticsOffset + band * 4u;
  valid = valid && isFiniteValue(tileStatistics[offset + 1u])
    && isFiniteValue(tileStatistics[offset + 2u]) && isFiniteValue(tileStatistics[offset + 3u]);
}`
    : ''
}
let firstLogit = ${read};
${
  inputs.length === 2
    ? `let secondLogit = ${other};
valid = valid && isFiniteValue(secondLogit);
let logit = 0.5 * firstLogit + 0.5 * secondLogit;`
    : 'let logit = firstLogit;'
}
result[resultOffset + index] = select(getNaN(), logit, valid && isFiniteValue(firstLogit));`;
    default:
      return '';
  }
}

export function createCloudStepNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  step: CloudStep,
  inputs: readonly FloatView[],
  result: FloatView,
  tileValidity: GraphDataView<'uint32'>,
  tileStatistics: FloatView | undefined,
  weights: FloatView | undefined,
  tileComplete?: GraphDataView<'uint32'>
) {
  const {kernel, output} = step;
  const validityNeeded =
    kernel.kind === 'normalize' ||
    kernel.kind === 'prediction' ||
    (kernel.kind === 'normal-moments' && kernel.first);
  const bindings = [
    ...inputs.map((view, index) =>
      getWGSLKernelBinding(index === 0 ? 'sourceValues' : 'otherValues', view)
    ),
    ...(validityNeeded ? [getWGSLKernelBinding('tileValidity', tileValidity)] : []),
    ...(tileStatistics ? [getWGSLKernelBinding('tileStatistics', tileStatistics)] : []),
    ...(weights ? [getWGSLKernelBinding('weights', weights)] : []),
    ...(tileComplete
      ? [
          getWGSLKernelBinding(
            'tileComplete',
            tileComplete,
            kernel.kind === 'covariance-softmax' ? 'atomic' : 'read'
          )
        ]
      : []),
    getWGSLKernelBinding('result', result, 'read_write')
  ];
  const reduction = getReductionShader(step);
  return createWGSLKernelNode(graph, {
    id,
    operation: 'GPURasterCloudMask',
    variant: kernel.kind,
    bindings,
    ...(reduction ?? {
      invocationCount:
        kernel.kind === 'layer-norm'
          ? output.width * output.height
          : kernel.kind === 'covariance-softmax'
            ? output.channels
            : output.length,
      declarations:
        kernel.kind === 'prediction'
          ? `${GET_NAN_WGSL}\n${IS_FINITE_VALUE_WGSL}`
          : kernel.kind === 'covariance-softmax'
            ? IS_FINITE_VALUE_WGSL
            : '',
      body: getStepBody(step, tileStatistics !== undefined, tileComplete !== undefined)
    })
  });
}

export const CLOUD_MASK_POSTPROCESS_WGSL = /* wgsl */ `
if (validity[validityOffset + index] == 0u) { return; }
var maximum = probabilities[probabilitiesOffset + index];
for (var channel = 1u; channel < ${CLOUD_MASK_CLASS_COUNT}u; channel++) {
  maximum = max(maximum, probabilities[probabilitiesOffset + channel * INVOCATION_COUNT + index]);
}
var denominator = 0.0;
for (var channel = 0u; channel < ${CLOUD_MASK_CLASS_COUNT}u; channel++) {
  let offset = probabilitiesOffset + channel * INVOCATION_COUNT + index;
  let exponential = exp(probabilities[offset] - maximum);
  probabilities[offset] = exponential;
  denominator += exponential;
}
for (var channel = 0u; channel < ${CLOUD_MASK_CLASS_COUNT}u; channel++) {
  let offset = probabilitiesOffset + channel * INVOCATION_COUNT + index;
  probabilities[offset] /= denominator;
}`;
