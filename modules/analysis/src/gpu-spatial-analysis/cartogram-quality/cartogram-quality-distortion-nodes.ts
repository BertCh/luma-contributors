// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  EXACT_ORIENTATION_MAGNITUDE_WGSL,
  EXACT_ORIENTATION_WGSL
} from '../../analysis-core/kernels/exact-orientation-wgsl';
import {GUARDED_ATAN2_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {CARTOGRAM_QUALITY_NUMERICS_WGSL} from './cartogram-quality-kernels';
import type {GPUCartogramQualityDistortionOutput} from './gpu-cartogram-quality-report';

const TISSOT_DETERMINANT_WGSL = /* wgsl */ `
struct GradientPart { fraction: f32, exponent: i32 }

fn gradientPart(word: u32) -> GradientPart {
  let magnitude = word & 0x7fffffffu;
  if (magnitude == 0u) { return GradientPart(0.0, -512); }
  let exponent = magnitude >> 23u;
  let significand = (magnitude & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
  let bitCount = i32(32u - countLeadingZeros(significand));
  let sign = select(1.0, -1.0, (word >> 31u) != 0u);
  return GradientPart(sign * ldexp(f32(significand), -bitCount), i32(max(exponent, 1u)) - 150 + bitCount);
}

fn scaledPart(component: GradientPart, exponentShift: i32) -> f32 {
  // Keep the normal scaled components, including terms that only affect the small axis gap.
  if (exponentShift < -125 || component.fraction == 0.0) { return 0.0; }
  return ldexp(component.fraction, exponentShift);
}

fn gradientNorm(pair: vec2f) -> f32 {
  let scale = max(abs(pair.x), abs(pair.y));
  if (scale == 0.0) { return 0.0; }
  return scale * length(pair / scale);
}
`;

export function createCartogramQualityDistortionNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  gradients: GraphDataView<'float32x4'>,
  output: GPUCartogramQualityDistortionOutput
): GPUCommandNode<Parameters>[] {
  const count = gradients.length;
  const logRatios = createTransientView(graph, `${id}-tissot-log-ratios`, 'float32', count);
  const angularErrors = createTransientView(graph, `${id}-tissot-angular-errors`, 'float32', count);
  const validity = createTransientView(graph, `${id}-tissot-validity`, 'uint32', count);
  const validCount = createTransientView(graph, `${id}-tissot-valid-count`, 'uint32', 1);
  const nodes = [
    createWGSLKernelNode(graph, {
      id: `${id}-tissot-samples`,
      operation: id,
      bindings: [
        {name: 'gradients', view: gradients, type: 'u32', access: 'read'},
        getWGSLKernelBinding('logRatios', logRatios, 'read_write'),
        getWGSLKernelBinding('angularErrors', angularErrors, 'read_write'),
        getWGSLKernelBinding('validity', validity, 'read_write')
      ],
      invocationCount: count,
      declarations: `${CARTOGRAM_QUALITY_NUMERICS_WGSL}
${EXACT_ORIENTATION_WGSL}
${EXACT_ORIENTATION_MAGNITUDE_WGSL}
${GUARDED_ATAN2_WGSL}
${TISSOT_DETERMINANT_WGSL}`,
      body: /* wgsl */ `
let word = gradientsOffset + 4u * index;
let matrix = vec4u(gradients[word], gradients[word + 1u], gradients[word + 2u], gradients[word + 3u]);
var logRatio = 0.0;
var angularError = 0.0;
var valid = 0u;
if (all((matrix & vec4u(0x7fffffffu)) < vec4u(0x7f800000u))) {
  let topLeft = gradientPart(matrix.x);
  let topRight = gradientPart(matrix.y);
  let bottomLeft = gradientPart(matrix.z);
  let bottomRight = gradientPart(matrix.w);
  let matrixExponent = max(max(topLeft.exponent, topRight.exponent), max(bottomLeft.exponent, bottomRight.exponent));
  let first = vec2f(scaledPart(topLeft, topLeft.exponent - matrixExponent), scaledPart(bottomLeft, bottomLeft.exponent - matrixExponent));
  let second = vec2f(scaledPart(topRight, topRight.exponent - matrixExponent), scaledPart(bottomRight, bottomRight.exponent - matrixExponent));
  let firstNorm = dot(first, first);
  let secondNorm = dot(second, second);
  let correlation = dot(first, second);
  let majorSquared = 0.5 * (firstNorm + secondNorm +
    length(vec2f(firstNorm - secondNorm, 2.0 * correlation)));

  // Scale determinant terms independently of the major axis so small nonzero axes survive.
  let positiveExponent = select(-1024, topLeft.exponent + bottomRight.exponent,
    topLeft.fraction != 0.0 && bottomRight.fraction != 0.0);
  let negativeExponent = select(-1024, bottomLeft.exponent + topRight.exponent,
    bottomLeft.fraction != 0.0 && topRight.fraction != 0.0);
  let productExponent = max(positiveExponent, negativeExponent);
  let firstFactor = vec2f(scaledPart(topLeft, positiveExponent - productExponent),
    scaledPart(bottomLeft, negativeExponent - productExponent));
  let secondFactor = vec2f(topRight.fraction, bottomRight.fraction);
  let positive = firstFactor.x * secondFactor.y;
  let negative = firstFactor.y * secondFactor.x;
  var determinant = positive - negative;
  if (abs(determinant) <= 3.0e-7 * (abs(positive) + abs(negative))) {
    determinant = orientExactDeterminant(vec2f(0.0), firstFactor, secondFactor);
  }
  if (majorSquared > 0.0 && isFiniteValue(determinant) && determinant != 0.0) {
    // For a 2x2 matrix, these two norms are the singular-value sum and difference.
    // A reflection exchanges their roles. Form the small difference before any rounding
    // against the major axis and use the determinant route for highly unequal axes.
    let orientation = sign(determinant);
    let axisSum = gradientNorm(first + orientation * vec2f(second.y, -second.x));
    let axisDifference = gradientNorm(first - orientation * vec2f(second.y, -second.x));
    let anisotropy = axisDifference / axisSum;
    if (anisotropy <= 0.03125) {
      let square = anisotropy * anisotropy;
      // 2 atanh(q) and 2 asin(q), with relative truncation error below 2e-7 here.
      logRatio = 2.0 * anisotropy * (1.0 + square / 3.0);
      angularError = 2.0 * anisotropy * (1.0 + square / 6.0);
    } else {
      let logRatioBaseTwo = max(0.0, log2(majorSquared) - log2(abs(determinant)) +
        f32(2 * matrixExponent - productExponent));
      let reciprocalRatio = exp2(-logRatioBaseTwo);
      logRatio = logRatioBaseTwo * 0.6931471805599453;
      angularError = 2.0 * guardedAtan2(1.0 - reciprocalRatio, 2.0 * sqrt(reciprocalRatio));
    }
    valid = 1u;
  }
}
logRatios[logRatiosOffset + index] = logRatio;
angularErrors[angularErrorsOffset + index] = angularError;
validity[validityOffset + index] = valid;
`
    }),
    ...new GPUReduction({
      id: `${id}-tissot-count`,
      input: validity,
      output: validCount,
      operation: 'sum'
    }).getCommandNodes(graph)
  ];
  for (const [name, values, mean, maximum] of [
    ['log-ratio', logRatios, output.meanLogAxisRatio, output.maximumLogAxisRatio],
    ['angular-error', angularErrors, output.meanAngularDistortion, output.maximumAngularDistortion]
  ] as const) {
    const sum = createTransientView(graph, `${id}-tissot-${name}-sum-value`, 'float32', 1);
    const largest = createTransientView(graph, `${id}-tissot-${name}-max-value`, 'float32', 1);
    for (const [operation, scalar] of [
      ['sum', sum],
      ['max', largest]
    ] as const) {
      nodes.push(
        ...new GPUReduction({
          id: `${id}-tissot-${name}-${operation}`,
          input: values,
          output: scalar,
          operation
        }).getCommandNodes(graph)
      );
    }
    const publishCount = name === 'log-ratio';
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-tissot-publish-${name}`,
        operation: id,
        bindings: [
          getWGSLKernelBinding('sumValues', sum),
          getWGSLKernelBinding('largest', largest),
          getWGSLKernelBinding('validCount', validCount),
          getWGSLKernelBinding('mean', mean, 'read_write'),
          getWGSLKernelBinding('maximum', maximum, 'read_write'),
          ...(publishCount
            ? [
                getWGSLKernelBinding('outValidCount', output.validCount, 'read_write'),
                getWGSLKernelBinding('outUnresolved', output.unresolvedCount, 'read_write'),
                getWGSLKernelBinding('outComplete', output.complete, 'read_write')
              ]
            : [])
        ],
        invocationCount: 1,
        declarations: CARTOGRAM_QUALITY_NUMERICS_WGSL,
        body: /* wgsl */ `
let count = validCount[validCountOffset];
var average = getNaN();
var maxValue = getNaN();
if (count != 0u) {
  average = sumValues[sumValuesOffset] / f32(count);
  maxValue = largest[largestOffset];
}
mean[meanOffset] = average;
maximum[maximumOffset] = maxValue;
${
  publishCount
    ? `outValidCount[outValidCountOffset] = count;
outUnresolved[outUnresolvedOffset] = ${gradients.length}u - count;
outComplete[outCompleteOffset] = u32(count == ${gradients.length}u);`
    : ''
}
`
      })
    );
  }
  return nodes;
}
