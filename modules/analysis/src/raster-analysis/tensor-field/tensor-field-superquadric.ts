// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUTensorFieldEigenOutput} from './gpu-tensor-field-eigen';
import {
  GPU_TENSOR_FIELD_EIGEN_VALIDITY_FLAGS,
  TENSOR_FIELD_EIGEN_ID
} from './tensor-field-eigen-parameters';

// Kindlmann (2004), Eq. 7, with edge sharpness gamma = 1, for same-sign spectra.
// Schultz and Kindlmann (2010), Fig. 3 for the planar shapes and Fig. 5(d) for mixed signs in 3D.
const TENSOR_SUPERQUADRIC_WGSL = /* wgsl */ `
fn getTensorSuperquadric(spectrum: vec3f) -> vec4f {
  let minimum = select(spectrum.y, spectrum.z, DIMENSION == 3u);
  let largest = max(abs(spectrum.x), abs(minimum));
  if (largest == 0.0) { return vec4f(1.0, 1.0, 1.0, 0.0); }
  let exponent = clamp(frexp(largest).exp, -126, 126);
  let normalized = ldexp(spectrum, vec3i(-exponent)) / ldexp(largest, -exponent);
  let mixedSigns = spectrum.x > 0.0 && minimum < 0.0;
  if (DIMENSION == 2u) {
    // Interpolate the signed superellipse power from a circle to a degenerate
    // rectangle for equal signs, or from a diamond to a four-pointed star for mixed signs.
    let ratio = min(abs(normalized.x), abs(normalized.y));
    let power = select(ratio, 2.0 + 2.0 * ratio, mixedSigns);
    return vec4f(power, power, power, 0.0);
  }

  // The shape map is symmetric under negation and reversal of the eigenvalue order.
  let reversed = spectrum.x < -spectrum.z;
  let ordered = select(normalized, -normalized.zyx, reversed);
  var exponents: vec3f;
  var poleAxis: f32;
  if (mixedSigns) {
    // In the positive-dominant half of the (u,v) square, write the normalized
    // spectrum as (1, middle, -opposite). Then (u,v) = ((1+middle)/2, 1-(middle+opposite)/2).
    // These affine formulas are the barycentric blends of the three mixed-sign
    // triangles in this half, including the hybrid (0,4,2) at (u,v) = (0.5,0.5).
    let middle = ordered.y;
    let opposite = -ordered.z;
    let beta = 2.0 + 2.0 * opposite;
    if (select(spectrum.y, -spectrum.y, reversed) < 0.0) {
      exponents = vec3f(1.0 - opposite - middle, beta, 2.0 - 2.0 * middle);
      poleAxis = 0.0;
    } else {
      exponents = vec3f(middle, beta, 2.0 + 2.0 * min(middle, opposite));
      poleAxis = 2.0;
    }
  } else {
    let trace = ordered.x + ordered.y + ordered.z;
    let linear = (ordered.x - ordered.y) / trace;
    let planar = 2.0 * (ordered.y - ordered.z) / trace;
    let beta = max(0.0, 1.0 - max(linear, planar));
    exponents = vec3f(1.0 - min(linear, planar), beta, beta);
    poleAxis = select(2.0, 0.0, linear >= planar);
  }
  return vec4f(exponents, select(poleAxis, 2.0 - poleAxis, reversed));
}
`;

/** @internal Publishes one signed shape tuple per row without adding a storage binding to the solve. */
export function createTensorFieldSuperquadricNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  options: {
    id: string;
    dimension: 2 | 3;
    tensorCount: number;
    output: GPUTensorFieldEigenOutput;
  }
) {
  const {id, dimension, tensorCount, output} = options;
  return createWGSLKernelNode(graph, {
    id: `${id}-superquadric`,
    operation: TENSOR_FIELD_EIGEN_ID,
    invocationCount: tensorCount,
    bindings: [
      {name: 'eigenvalues', view: output.eigenvalues, type: 'f32', access: 'read'},
      {name: 'validity', view: output.validity, type: 'u32', access: 'read'},
      {name: 'superquadric', view: output.superquadric, type: 'f32', access: 'read_write'}
    ],
    declarations: /* wgsl */ `
${GET_NAN_WGSL}
const DIMENSION: u32 = ${dimension}u;
${TENSOR_SUPERQUADRIC_WGSL}
`,
    body: /* wgsl */ `
  let validityWord = validity[validityOffset + index];
  var shape = vec4f(getNaN());
  if ((validityWord & ${GPU_TENSOR_FIELD_EIGEN_VALIDITY_FLAGS.validity}u) != 0u) {
    let source = eigenvaluesOffset + DIMENSION * index;
    let spectrum = vec3f(eigenvalues[source], eigenvalues[source + 1u],
      ${dimension === 3 ? 'eigenvalues[source + 2u]' : '0.0'});
    shape = getTensorSuperquadric(spectrum);
  }
  let destination = superquadricOffset + 4u * index;
  superquadric[destination] = shape.x;
  superquadric[destination + 1u] = shape.y;
  superquadric[destination + 2u] = shape.z;
  superquadric[destination + 3u] = shape.w;
`
  });
}
