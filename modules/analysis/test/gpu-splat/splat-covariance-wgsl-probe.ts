// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {createWGSLKernelNode} from '../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {SPLAT_COVARIANCE_WGSL} from '../../src/splat-analysis/operations/splat-covariance-wgsl';

/** Position, scale, quaternion and opacity words in each probe input row. */
export const SPLAT_COVARIANCE_PROBE_INPUT_STRIDE = 11;
/** Quaternion, rotation, covariance, inverse, scaled covariance, shortest axis and baseline rotation. */
export const SPLAT_COVARIANCE_PROBE_OUTPUT_STRIDE = 55;

// Frozen ordinary-input normalization and rotation from e16746b74.
const HISTORICAL_ROTATION_WGSL = /* wgsl */ `
fn getSplatUnitQuaternion(rotation: vec4f) -> vec4f {
  let largest = max(max(abs(rotation.x), abs(rotation.y)), max(abs(rotation.z), abs(rotation.w)));
  if (!(largest > 0.0) || (bitcast<u32>(largest) & 0x7f800000u) == 0x7f800000u) {
    return vec4f(1.0, 0.0, 0.0, 0.0);
  }
  let scaled = rotation * (1.0 / largest);
  return scaled * inverseSqrt(dot(scaled, scaled));
}
fn getSplatRotationMatrix(rotation: vec4f) -> mat3x3f {
  let unit = getSplatUnitQuaternion(rotation);
  let w = unit.x;
  let x = unit.y;
  let y = unit.z;
  let z = unit.w;
  return mat3x3f(
    vec3f(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)),
    vec3f(2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x)),
    vec3f(2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y))
  );
}
`;

/** Runs identical storage and output code against either the frozen or production rotation. */
export function createSplatRotationWordProbe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  inputs: GraphDataView<'float32'>,
  values: GraphDataView<'float32'>,
  historical: boolean
) {
  return createWGSLKernelNode(graph, {
    id: historical ? 'splat-historical-rotation-words' : 'splat-current-rotation-words',
    operation: 'SplatRotationWordProbe',
    bindings: [
      {name: 'inputs', view: inputs, type: 'f32', access: 'read'},
      {name: 'values', view: values, type: 'f32', access: 'read_write'}
    ],
    invocationCount: inputs.length / 4,
    declarations: historical ? HISTORICAL_ROTATION_WGSL : SPLAT_COVARIANCE_WGSL,
    body: `
let inputIndex = inputsOffset + index * 4u;
let axes = getSplatRotationMatrix(vec4f(inputs[inputIndex], inputs[inputIndex + 1u],
  inputs[inputIndex + 2u], inputs[inputIndex + 3u]));
let outputIndex = valuesOffset + index * 9u;
values[outputIndex] = axes[0].x;
values[outputIndex + 1u] = axes[1].x;
values[outputIndex + 2u] = axes[2].x;
values[outputIndex + 3u] = axes[0].y;
values[outputIndex + 4u] = axes[1].y;
values[outputIndex + 5u] = axes[2].y;
values[outputIndex + 6u] = axes[0].z;
values[outputIndex + 7u] = axes[1].z;
values[outputIndex + 8u] = axes[2].z;
`
  });
}

/** Creates the same probe for static audit and for real-device numeric checks. */
export function createSplatCovarianceProbeNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  inputs: GraphDataView<'float32'>,
  values: GraphDataView<'float32'>,
  flags: GraphDataView<'uint32'>
) {
  return createWGSLKernelNode(graph, {
    id: 'splat-covariance-probe',
    operation: 'SplatCovarianceProbe',
    bindings: [
      {name: 'inputs', view: inputs, type: 'f32', access: 'read'},
      {name: 'values', view: values, type: 'f32', access: 'read_write'},
      {name: 'flags', view: flags, type: 'u32', access: 'read_write'}
    ],
    invocationCount: flags.length,
    declarations: `${SPLAT_COVARIANCE_WGSL}
fn writeProbeMatrix(offset: u32, matrix: mat3x3f) {
  values[offset] = matrix[0][0];
  values[offset + 1u] = matrix[1][0];
  values[offset + 2u] = matrix[2][0];
  values[offset + 3u] = matrix[0][1];
  values[offset + 4u] = matrix[1][1];
  values[offset + 5u] = matrix[2][1];
  values[offset + 6u] = matrix[0][2];
  values[offset + 7u] = matrix[1][2];
  values[offset + 8u] = matrix[2][2];
}`,
    body: `
let inputIndex = inputsOffset + index * ${SPLAT_COVARIANCE_PROBE_INPUT_STRIDE}u;
let position = vec3f(inputs[inputIndex], inputs[inputIndex + 1u], inputs[inputIndex + 2u]);
let scale = vec3f(inputs[inputIndex + 3u], inputs[inputIndex + 4u], inputs[inputIndex + 5u]);
let rotation = vec4f(inputs[inputIndex + 6u], inputs[inputIndex + 7u], inputs[inputIndex + 8u], inputs[inputIndex + 9u]);
let opacity = inputs[inputIndex + 10u];
let outputIndex = valuesOffset + index * ${SPLAT_COVARIANCE_PROBE_OUTPUT_STRIDE}u;
let unit = getSplatUnitQuaternion(rotation);
values[outputIndex] = unit.x;
values[outputIndex + 1u] = unit.y;
values[outputIndex + 2u] = unit.z;
values[outputIndex + 3u] = unit.w;
// Use one evaluation so contraction can't give different bits to the same formula.
let baseline = getSplatRotationFromUnitQuaternion(unit);
writeProbeMatrix(outputIndex + 4u, correctSplatRotationDiagonal(rotation, baseline));
writeProbeMatrix(outputIndex + 13u, getSplatCovariance(scale, rotation));
writeProbeMatrix(outputIndex + 22u, getSplatInverseCovariance(scale, rotation));
writeProbeMatrix(outputIndex + 31u, getSplatScaledCovariance(vec3f(1.0, 4.0, 9.0), rotation));
let shortest = getSplatShortestAxis(scale, rotation);
values[outputIndex + 40u] = shortest.x;
values[outputIndex + 41u] = shortest.y;
values[outputIndex + 42u] = shortest.z;
writeProbeMatrix(outputIndex + 43u, baseline);
let direction = getSplatUnitVector(position);
values[outputIndex + 52u] = direction.x;
values[outputIndex + 53u] = direction.y;
values[outputIndex + 54u] = direction.z;
flags[flagsOffset + index] = select(0u, 1u, isSplatRowValid(position, scale, rotation, opacity))
  | select(0u, 2u, isSplatFinite(position.x))
  | select(0u, 4u, isSplatFinite(opacity));
`
  });
}
