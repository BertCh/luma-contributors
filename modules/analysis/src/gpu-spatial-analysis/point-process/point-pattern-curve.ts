// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GraphDataView
} from '@luma.gl/graph/gpu-core';
import {createFillNode, createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {SCALED_QUOTIENT_WGSL} from '../../analysis-core/kernels/scaled-quotient-wgsl';
import {IS_NAN_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import type {GPUInhomogeneousPointPatternProps} from './gpu-inhomogeneous-point-pattern';

/** Validate the entire radius curve once per submission for both edge corrections. */
export function createPointPatternRadiusValidation<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  radii: GraphDataView<'float32'>
) {
  const validity = createTransientView(graph, `${id}-radius-validity`, 'uint32', 1);
  const nodes = [
    createFillNode(graph, {
      id: `${id}-initialize-radius-validity`,
      operation: 'GPUInhomogeneousPointPattern',
      view: validity,
      type: 'u32',
      value: '1u'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-validate-radii`,
      operation: 'GPUInhomogeneousPointPattern',
      variant: 'validate-radii',
      invocationCount: radii.length,
      bindings: [
        {name: 'radii', view: radii, type: 'f32', access: 'read'},
        {name: 'radiusValidity', view: validity, type: 'atomic<u32>', access: 'read_write'}
      ],
      body: `// Positive finite float32 bit patterns are ordered by their unsigned integer values.
  let candidate = bitcast<u32>(radii[radiiOffset + index]);
  var previous = 0u;
  if (index > 0u) { previous = bitcast<u32>(radii[radiiOffset + index - 1u]); }
  if (candidate <= previous || candidate >= 0x7f800000u) {
    atomicStore(&radiusValidity[radiusValidityOffset], 0u);
  }`
    })
  ];
  return {nodes, validity};
}

/** Publish the finite difference of the K curve over each annulus. */
export function createAnnularPairCorrelationNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUInhomogeneousPointPatternProps
) {
  const translation = props.edgeCorrection === 'translation';
  return createWGSLKernelNode(graph, {
    id: `${id}-${translation ? 'translation-annular' : 'pair-correlation'}`,
    operation: 'GPUInhomogeneousPointPattern',
    variant: translation ? 'translation-annular-pcf' : 'annular-pcf',
    invocationCount: props.radii.length,
    bindings: [
      {name: 'radii', view: props.radii, type: 'f32', access: 'read'},
      {name: 'values', view: props.output.k, type: 'f32', access: 'read'},
      {name: 'result', view: props.output.pairCorrelation, type: 'f32', access: 'read_write'}
    ],
    declarations: `${IS_NAN_VALUE_WGSL}
${SCALED_QUOTIENT_WGSL}

fn scaleAnnularValue(value: f32, exponent: i32) -> f32 {
  if (value == 0.0) { return value; }
  let parts = frexp(value);
  return ldexp(parts.fract, parts.exp - exponent);
}

fn getAnnularPairCorrelation(value: f32, previousValue: f32, radius: f32, previousRadius: f32) -> f32 {
  if (isNanValue(value)) { return value; }
  if (isNanValue(previousValue)) { return previousValue; }
  if (value == previousValue) { return value - previousValue; }
  // Within [2^-50, 2^62], the area of even adjacent float32 radii and its reciprocal
  // are normal. Keep the original rounding in this range.
  if (radius >= ${2 ** -50}f && radius <= ${2 ** 62}f) {
    return (value - previousValue) / (3.141592653589793 * (radius * radius - previousRadius * previousRadius));
  }
  let radiusParts = frexp(radius);
  let scaledPrevious = scaleAnnularValue(previousRadius, radiusParts.exp);
  let valueExponent = frexp(max(abs(value), abs(previousValue))).exp;
  let scaledIncrement = scaleAnnularValue(value, valueExponent) - scaleAnnularValue(previousValue, valueExponent);
  // Factor the difference of squares in the scaled domain and restore the area exponent
  // in the quotient. The K increment is also scaled in case its difference is subnormal.
  return getScaledQuotient(scaledIncrement, radiusParts.fract - scaledPrevious,
    3.141592653589793 * (radiusParts.fract + scaledPrevious), valueExponent - 2i * radiusParts.exp);
}`,
    body: `var previousRadius = 0.0;
  var previousValue = 0.0;
  if (index > 0u) {
    previousRadius = radii[radiiOffset + index - 1u];
    previousValue = values[valuesOffset + index - 1u];
  }
  result[resultOffset + index] = getAnnularPairCorrelation(values[valuesOffset + index], previousValue,
    radii[radiiOffset + index], previousRadius);`
  });
}
