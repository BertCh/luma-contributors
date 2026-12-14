// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {ROUNDED_DIFFERENCE_WGSL} from '../../analysis-core/kernels/rounded-difference-wgsl';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {
  ERFC_VALUE_WGSL,
  GET_NAN_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  getVarianceLossShader,
  type getVarianceBandShader,
  type getVarianceInputShader,
  type GPUVarianceProductStatus,
  type VarianceInputLoss
} from './variance-products-inputs';

export const VARIANCE_FINITE_WGSL = /* wgsl */ `
${GET_NAN_WGSL}
${IS_FINITE_VALUE_WGSL}
fn isSubnormalVarianceWord(bits: u32) -> bool {
  let magnitude = bits & 0x7fffffffu;
  return magnitude != 0u && magnitude < 0x00800000u;
}

fn isUsableVariance(value: f32) -> bool {
  let bits = bitcast<u32>(value);
  // Accept signed zeros and positive normals. Subnormal variance words are unsupported.
  return bits == 0u || bits == 0x80000000u || (bits >= 0x00800000u && bits < 0x7f800000u);
}
`;

export const VARIANCE_NORMAL_TAIL_WGSL = /* wgsl */ `
${ERFC_VALUE_WGSL}
fn getVarianceTwoSidedNormalTail(standardized: f32) -> f32 {
  if (standardized == 0.0) { return 1.0; }
  // The normal tail at 15 is below the smallest binary32 subnormal; avoid squaring huge z.
  if (!(standardized < 15.0)) { return 0.0; }
  return clamp(erfcValue(standardized * 0.7071067811865476), 0.0, 1.0);
}

fn getVarianceSmallNormalTail(standardized: f32) -> f32 {
  return 0.5 * getVarianceTwoSidedNormalTail(standardized);
}
`;

export const CHANGE_VARIANCE_RANGE_WGSL = /* wgsl */ `
const MAXIMUM_FINITE_VARIANCE_BITS: u32 = 0x7f7fffffu;
fn hasChangeVarianceHeadroom(beforeVariance: f32, afterVariance: f32) -> bool {
  // With no positive covariance subtraction, either maximum marginal already exhausts the range.
  return bitcast<u32>(beforeVariance) != MAXIMUM_FINITE_VARIANCE_BITS &&
    bitcast<u32>(afterVariance) != MAXIMUM_FINITE_VARIANCE_BITS;
}

fn isUsableChangeVariance(value: f32) -> bool {
  // A multi-term sum can round to the maximum finite value even when the real sum overflows.
  return isUsableVariance(value) && bitcast<u32>(value) != MAXIMUM_FINITE_VARIANCE_BITS;
}
`;

/** Exactly compares the two binary32 magnitude products without float underflow or overflow. */
export const VARIANCE_COVARIANCE_WGSL = /* wgsl */ `
${UINT64_WGSL}
${ROUNDED_DIFFERENCE_WGSL}

struct VarianceMagnitudeProduct {
  power: i32,
  words: vec2<u32>,
}

fn getVarianceSignificand(bits: u32) -> u32 {
  return (bits & 0x007fffffu) | select(0u, 0x00800000u, (bits & 0x7f800000u) != 0u);
}

fn getVarianceMagnitudeProduct(firstBits: u32, secondBits: u32) -> VarianceMagnitudeProduct {
  // Each nonzero significand is moved to [2^23, 2^24). The product's leading bit
  // is then 46 or 47, counting the high and low words from bit zero.
  let firstSignificand = getVarianceSignificand(firstBits);
  let secondSignificand = getVarianceSignificand(secondBits);
  let firstShift = countLeadingZeros(firstSignificand) - 8u;
  let secondShift = countLeadingZeros(secondSignificand) - 8u;
  let firstExponent = max((firstBits >> 23u) & 255u, 1u);
  let secondExponent = max((secondBits >> 23u) & 255u, 1u);
  let words = multiplyUint32Wide(firstSignificand << firstShift, secondSignificand << secondShift);
  let power = i32(firstExponent + secondExponent) - i32(firstShift + secondShift);
  if (words.x < 0x8000u) {
    return VarianceMagnitudeProduct(power - 1, shiftLeftUint64(words, 1u));
  }
  return VarianceMagnitudeProduct(power, words);
}

fn isVarianceCovarianceFeasible(beforeVariance: f32, afterVariance: f32, covarianceValue: f32) -> bool {
  let covarianceBits = bitcast<u32>(covarianceValue) & 0x7fffffffu;
  if (covarianceBits == 0u) { return true; }
  let beforeBits = bitcast<u32>(beforeVariance) & 0x7fffffffu;
  let afterBits = bitcast<u32>(afterVariance) & 0x7fffffffu;
  if (beforeBits == 0u || afterBits == 0u) { return false; }

  // Cov^2 <= Var(before) * Var(after) is necessary and sufficient for the two-by-two PSD case.
  let squaredCovariance = getVarianceMagnitudeProduct(covarianceBits, covarianceBits);
  let varianceProduct = getVarianceMagnitudeProduct(beforeBits, afterBits);
  if (squaredCovariance.power != varianceProduct.power) {
    return squaredCovariance.power < varianceProduct.power;
  }
  return isLessOrEqualUint64(squaredCovariance.words, varianceProduct.words);
}

fn getVarianceOfDifference(
  beforeVariance: f32, afterVariance: f32, covarianceValue: f32, runtimeZero: u32
) -> f32 {
  if (covarianceValue > 0.0) {
    // Center both variances on the covariance before adding. For nearby values each
    // difference is exact by Sterbenz's lemma. Materialize both rounded differences
    // so a compiler cannot regroup them into a lossy or overflowing sum.
    return getRoundedDifference(beforeVariance, covarianceValue, runtimeZero) +
      getRoundedDifference(afterVariance, covarianceValue, runtimeZero);
  }
  // All terms are nonnegative in this branch and overflow means the result is unrepresentable.
  return beforeVariance + afterVariance - 2.0 * covarianceValue;
}
`;

/** 256-byte storage binding alignment, expressed in float32 words. */
const PACKED_ESTIMATE_ALIGNMENT_WORDS = 64;

export function getVarianceChangeScratchLayout(cellCount: number, hasCovariance: boolean) {
  const beforeLength = cellCount * 2 + Number(hasCovariance);
  const afterLength = cellCount * 2;
  const align = (length: number) =>
    Math.ceil(length / PACKED_ESTIMATE_ALIGNMENT_WORDS) * PACKED_ESTIMATE_ALIGNMENT_WORDS;
  const afterOffset = align(beforeLength);
  const covarianceOffset = align(afterOffset + afterLength);
  return {
    beforeLength,
    afterLength,
    afterOffset,
    covarianceOffset,
    allocationLength: hasCovariance ? covarianceOffset + cellCount : afterOffset + afterLength
  };
}

export function createVarianceProductScratch<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  length: number
): GraphDataView<'float32'> {
  return createContributorTransientView(graph, `${id}-internal-estimates`, 'float32', length);
}

export function createPackedVarianceEstimateNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  operation: string,
  epoch: string,
  cellCount: number,
  shader: ReturnType<typeof getVarianceInputShader>,
  packed: GraphDataView<'float32'>,
  inputIncomplete: GraphDataView<'uint32'>,
  includeRuntimeZero = false
) {
  return createWGSLKernelNode(graph, {
    id: `${id}-pack-${epoch}`,
    operation,
    invocationCount: cellCount,
    bindings: [
      ...shader.bindings,
      {name: 'inputIncomplete', view: inputIncomplete, access: 'read', type: 'u32'},
      {name: 'packedEstimate', view: packed, access: 'read_write', type: 'f32'}
    ],
    declarations: VARIANCE_FINITE_WGSL + shader.declarations,
    body: /* wgsl */ `
${
  includeRuntimeZero
    ? `
if (index == 0u) { packedEstimate[packedEstimateOffset + 2u * INVOCATION_COUNT] = 0.0; }
`
    : ''
}
let packedIndex = packedEstimateOffset + index * 2u;
var outputMean = getNaN();
var outputVariance = getNaN();
if (inputIncomplete[inputIncompleteOffset] == 0u && !(${shader.incomplete})) {
  let cellMean = ${shader.mean};
  let cellVariance = ${shader.variance};
  if (isFiniteValue(cellMean) && isUsableVariance(cellVariance)) {
    outputMean = cellMean;
    outputVariance = cellVariance;
  }
}
packedEstimate[packedIndex] = outputMean;
packedEstimate[packedIndex + 1u] = outputVariance;`
  });
}

export function createPackedCovarianceNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  operation: string,
  cellCount: number,
  shader: ReturnType<typeof getVarianceBandShader>,
  covariance: GraphDataView<'float32'>,
  calibration: GraphDataView<'float32'> | undefined
) {
  return createWGSLKernelNode(graph, {
    id: `${id}-pack-covariance`,
    operation,
    invocationCount: cellCount,
    bindings: [
      ...shader.bindings,
      ...(calibration
        ? [{name: 'bandCalibration', view: calibration, access: 'read', type: 'f32'} as const]
        : []),
      {name: 'packedCovariance', view: covariance, access: 'read_write', type: 'f32'}
    ],
    declarations: VARIANCE_FINITE_WGSL + shader.declarations,
    body: 'packedCovariance[packedCovarianceOffset + index] = read_covarianceValues(index);'
  });
}

export function createVarianceProductStatusNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  operation: string,
  status: GPUVarianceProductStatus,
  losses: readonly VarianceInputLoss[]
) {
  const loss = getVarianceLossShader(losses);
  return createWGSLKernelNode(graph, {
    id: `${id}-status`,
    operation,
    invocationCount: 1,
    bindings: [
      ...loss.bindings,
      {name: 'approximation', view: status.approximation, access: 'read_write', type: 'u32'},
      {name: 'inputIncomplete', view: status.inputIncomplete, access: 'read_write', type: 'u32'}
    ],
    body: /* wgsl */ `
approximation[approximationOffset] = 1u;
inputIncomplete[inputIncompleteOffset] = select(0u, 1u, ${loss.incomplete});`
  });
}
