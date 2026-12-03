// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {createTransientView, type GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {createWGSLKernelNode, getWGSLKernelBinding} from '../kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../kernels/wgsl-common';
import {
  NEURAL_POWER_OF_TWO_SCALE_WGSL,
  NEURAL_WORKGROUP_SIZE,
  type NeuralFloatView
} from './neural-kernel';

/** Number of shared float32 partials in the fixed binary reduction tree. */
export const NEURAL_LAYER_NORM_WORKGROUP_BYTES = NEURAL_WORKGROUP_SIZE * 4;

const ROW_MAGNITUDE_WGSL = /* wgsl */ `
var<workgroup> partials: array<u32, ${NEURAL_WORKGROUP_SIZE}>;
fn maxMagnitude(bits: u32, lane: u32) -> u32 {
  partials[lane] = bits;
  workgroupBarrier();
  for (var distance = ${NEURAL_WORKGROUP_SIZE / 2}u; distance > 0u; distance >>= 1u) {
    if (lane < distance) { partials[lane] = max(partials[lane], partials[lane + distance]); }
    workgroupBarrier();
  }
  let maximum = partials[0];
  workgroupBarrier();
  return maximum;
}
`;

export function getNeuralLayerNormNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  rowCount: number,
  width: number,
  views: {
    input: NeuralFloatView;
    residual?: NeuralFloatView;
    residualSum?: NeuralFloatView;
    values: NeuralFloatView;
    parameters: NeuralFloatView;
    scale?: NeuralFloatView;
    shift?: NeuralFloatView;
  }
) {
  const {input, residual, residualSum, values, parameters, scale, shift} = views;
  const nodes = [];
  const sum =
    residualSum ??
    (residual
      ? createTransientView(graph, `${id}-residual-sum-buffer`, 'float32', values.length)
      : input);
  if (residual || residualSum) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-residual-sum`,
        operation: id,
        invocationCount: values.length,
        workgroupSize: NEURAL_WORKGROUP_SIZE,
        bindings: [
          getWGSLKernelBinding('input', input),
          ...(residual ? [getWGSLKernelBinding('residual', residual)] : []),
          getWGSLKernelBinding('sum', sum, 'read_write')
        ],
        body: `
  sum[sumOffset + index] = input[inputOffset + index]${residual ? ' + residual[residualOffset + index]' : ''};
`
      })
    );
  }

  // A row whose rounded input reaches 2^127 needs one bit of headroom for subtraction.
  // Store its input exponent for epsilon and round the relative differences in a separate
  // pass so reassociation cannot fold their mean into the original anchor.
  const inputExponents = createTransientView(graph, `${id}-input-exponents`, 'uint32', rowCount);
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-relative-values`,
      operation: id,
      invocationCount: rowCount * NEURAL_WORKGROUP_SIZE,
      workgroupSize: NEURAL_WORKGROUP_SIZE,
      guardIndex: false,
      bindings: [
        getWGSLKernelBinding('sum', sum),
        getWGSLKernelBinding('values', values, 'read_write'),
        getWGSLKernelBinding('inputExponents', inputExponents, 'read_write')
      ],
      declarations: NEURAL_POWER_OF_TWO_SCALE_WGSL + ROW_MAGNITUDE_WGSL,
      body: `
  let lane = localInvocationIndex;
  let rowBase = workgroupIndex * ${width}u;
  var laneMagnitude = 0u;
  for (var channel = lane; channel < ${width}u; channel += ${NEURAL_WORKGROUP_SIZE}u) {
    laneMagnitude = max(laneMagnitude, bitcast<u32>(sum[sumOffset + rowBase + channel]) & 0x7fffffffu);
  }
  let maximumBits = maxMagnitude(laneMagnitude, lane);
  let exponent = select(0, 1, maximumBits >= 0x7f000000u && maximumBits < 0x7f800000u);
  if (lane == 0u) { inputExponents[inputExponentsOffset + workgroupIndex] = u32(exponent); }
  let anchor = shrinkNeuralValue(sum[sumOffset + rowBase], exponent);
  for (var channel = lane; channel < ${width}u; channel += ${NEURAL_WORKGROUP_SIZE}u) {
    let word = rowBase + channel;
    values[valuesOffset + word] = shrinkNeuralValue(sum[sumOffset + word], exponent) - anchor;
  }
`
    })
  );

  // Each lane owns a distinct strided slice of this row. It can overwrite its own relative
  // values after the workgroup reductions without reading or changing another lane's slice.
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-compute`,
      operation: id,
      invocationCount: rowCount * NEURAL_WORKGROUP_SIZE,
      workgroupSize: NEURAL_WORKGROUP_SIZE,
      guardIndex: false,
      bindings: [
        getWGSLKernelBinding('values', values, 'read_write'),
        getWGSLKernelBinding('parameters', parameters),
        getWGSLKernelBinding('inputExponents', inputExponents),
        ...(scale ? [getWGSLKernelBinding('scale', scale)] : []),
        ...(shift ? [getWGSLKernelBinding('shift', shift)] : [])
      ],
      declarations: `
${IS_FINITE_VALUE_WGSL}
${GET_NAN_WGSL}
${NEURAL_POWER_OF_TWO_SCALE_WGSL}
${ROW_MAGNITUDE_WGSL}
fn sumLanes(value: f32, lane: u32) -> f32 {
  partials[lane] = bitcast<u32>(value);
  workgroupBarrier();
  for (var distance = ${NEURAL_WORKGROUP_SIZE / 2}u; distance > 0u; distance >>= 1u) {
    if (lane < distance) { partials[lane] = bitcast<u32>(bitcast<f32>(partials[lane]) + bitcast<f32>(partials[lane + distance])); }
    workgroupBarrier();
  }
  let total = bitcast<f32>(partials[0]);
  workgroupBarrier();
  return total;
}
`,
      body: `
  if (workgroupIndex >= ${rowCount}u) { return; }
  let lane = localInvocationIndex;
  let rowBase = valuesOffset + workgroupIndex * ${width}u;
  let epsilon = parameters[parametersOffset];
  let validEpsilon = isFiniteValue(epsilon) && epsilon >= 0x1p-126f;
  let inputExponent = i32(inputExponents[inputExponentsOffset + workgroupIndex]);
  var laneMagnitude = 0u;
  for (var channel = lane; channel < ${width}u; channel += ${NEURAL_WORKGROUP_SIZE}u) {
    laneMagnitude = max(laneMagnitude, bitcast<u32>(values[rowBase + channel]) & 0x7fffffffu);
  }
  let maximumBits = maxMagnitude(laneMagnitude, lane);
  let finiteRow = maximumBits < 0x7f800000u;
  // Normalize both the relative input and sqrt(epsilon) to common units. Using the
  // larger exponent allows scaling up tiny rows without overflowing the epsilon term.
  var epsilonRoot = 0.0;
  var exponent = 0;
  if (validEpsilon) {
    epsilonRoot = sqrt(epsilon);
    exponent = frexp(epsilonRoot).exp - inputExponent;
    if (finiteRow && maximumBits != 0u) {
      exponent = max(exponent, frexp(bitcast<f32>(maximumBits)).exp);
    }
  }
  var total = 0.0;
  for (var channel = lane; channel < ${width}u; channel += ${NEURAL_WORKGROUP_SIZE}u) {
    if (finiteRow) { total += shrinkNeuralValue(values[rowBase + channel], exponent); }
  }
  let relativeMean = sumLanes(total, lane) / f32(${width}u);
  var squared = 0.0;
  for (var channel = lane; channel < ${width}u; channel += ${NEURAL_WORKGROUP_SIZE}u) {
    if (finiteRow) {
      let centered = shrinkNeuralValue(values[rowBase + channel], exponent) - relativeMean;
      squared += centered * centered;
    }
  }
  let variance = sumLanes(squared, lane) / f32(${width}u);
  var stabilized = 0.0;
  if (validEpsilon) {
    let totalExponent = inputExponent + exponent;
    if (totalExponent == 0) {
      stabilized = variance + epsilon;
    } else {
      let scaledEpsilon = shrinkNeuralValue(epsilonRoot, totalExponent);
      stabilized = variance + scaledEpsilon * scaledEpsilon;
    }
  }
  for (var channel = lane; channel < ${width}u; channel += ${NEURAL_WORKGROUP_SIZE}u) {
    let word = rowBase + channel;
    var result = getNaN();
    if (finiteRow && validEpsilon && stabilized > 0.0) {
      result = (shrinkNeuralValue(values[word], exponent) - relativeMean) * inverseSqrt(stabilized);
      ${scale ? 'result *= scale[scaleOffset + channel];' : ''}
      ${shift ? 'result += shift[shiftOffset + channel];' : ''}
    }
    values[word] = result;
  }
`
    })
  );
  return nodes;
}
