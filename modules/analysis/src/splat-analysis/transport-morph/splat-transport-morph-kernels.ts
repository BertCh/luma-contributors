// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getSegmentTreeSumWGSL,
  SEGMENT_PARTIAL_SUMS_WGSL
} from '../../analysis-core/kernels/sorted-segment-sums';
import {getSymmetricEigenWGSL} from '../../analysis-core/kernels/symmetric-eigen-wgsl';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {SPLAT_COVARIANCE_WGSL} from '../operations/splat-covariance-wgsl';
import {
  MORPH_MAXIMUM_EPSILON,
  MORPH_MAXIMUM_POSITION,
  MORPH_MAXIMUM_SCALE,
  MORPH_MAXIMUM_SCALE_RATIO,
  MORPH_MAXIMUM_SCALED_COST,
  MORPH_MINIMUM_EPSILON,
  MORPH_MINIMUM_SCALE,
  MORPH_MINIMUM_TOLERANCE
} from './splat-transport-morph-parameters';

// Prepared row: position(3), eligibility(1), scale(3), opacity(1), rotation(4), color(4).
export const MORPH_ROW_WORDS = 16;
// Prepared pair: log kernel(1), interpolated scales(3), interpolated rotation(4).
export const MORPH_PAIR_WORDS = 8;
// Shared uint32 state. The error occupies one float32 bit pattern.
export const MORPH_STATE = {
  sourceCount: 0,
  destinationCount: 1,
  invalidCount: 2,
  unresolvedCount: 3,
  canSolve: 4,
  iterationCount: 5,
  converged: 6,
  error: 7
} as const;
export const MORPH_STATE_WORDS = 8;

export const MORPH_LAYOUT_WGSL = /* wgsl */ `
const ROW_WORDS: u32 = ${MORPH_ROW_WORDS}u;
const PAIR_WORDS: u32 = ${MORPH_PAIR_WORDS}u;
const ROW_ELIGIBILITY: u32 = 3u;
const ROW_SCALE: u32 = 4u;
const ROW_OPACITY: u32 = 7u;
const ROW_ROTATION: u32 = 8u;
const ROW_COLOR: u32 = 12u;
const PAIR_SCALES: u32 = 1u;
const PAIR_ROTATION: u32 = 4u;
// Distinct from every supported -cost/epsilon. Kept finite for WebGPU relaxed math.
const NO_PAIR: f32 = -1.0e20;
fn morphMissing() -> f32 {
  var word = 0x7fc00000u;
  return bitcast<f32>(word);
}
`;

export const MORPH_PARAMETERS_WGSL = /* wgsl */ `
fn morphParametersValid() -> bool {
  let fraction = parameters[parametersOffset];
  let epsilon = parameters[parametersOffset + 1u];
  let tolerance = parameters[parametersOffset + 2u];
  return isFiniteValue(fraction) && isFiniteValue(epsilon) && isFiniteValue(tolerance) &&
    fraction >= 0.0 && fraction <= 1.0 &&
    epsilon >= ${getWGSLFloatLiteral(MORPH_MINIMUM_EPSILON)} &&
    epsilon <= ${getWGSLFloatLiteral(MORPH_MAXIMUM_EPSILON)} &&
    tolerance >= ${getWGSLFloatLiteral(MORPH_MINIMUM_TOLERANCE)} && tolerance <= 1.0;
}
`;

export const MORPH_ROW_VALIDITY_WGSL = /* wgsl */ `
${SPLAT_COVARIANCE_WGSL}
fn morphRowValid(position: vec3f, scale: vec3f, rotation: vec4f, opacity: f32, color: vec4f) -> bool {
  return isSplatRowValid(position, scale, rotation, opacity) &&
    all(abs(position) <= vec3f(${getWGSLFloatLiteral(MORPH_MAXIMUM_POSITION)})) &&
    all(scale >= vec3f(${getWGSLFloatLiteral(MORPH_MINIMUM_SCALE)})) &&
    all(scale <= vec3f(${getWGSLFloatLiteral(MORPH_MAXIMUM_SCALE)})) &&
    max(scale.x, max(scale.y, scale.z)) <=
      min(scale.x, min(scale.y, scale.z)) * ${getWGSLFloatLiteral(MORPH_MAXIMUM_SCALE_RATIO)} &&
    isSplatFinite(color.x) && isSplatFinite(color.y) &&
    isSplatFinite(color.z) && isSplatFinite(color.w) &&
    all(color >= vec4f(0.0)) && all(color <= vec4f(1.0));
}
`;

export const MORPH_REDUCTION_WGSL = /* wgsl */ `
${SEGMENT_PARTIAL_SUMS_WGSL}
fn morphSum(partialSum: f32, localInvocationIndex: u32) -> f32 {
  ${getSegmentTreeSumWGSL('sum')}
  let sum = partialSums[0];
  workgroupBarrier(); // All readers finish before another reduction reuses the array.
  return sum;
}
fn morphMax(partialSum: f32, localInvocationIndex: u32) -> f32 {
  ${getSegmentTreeSumWGSL('max')}
  let maximum = partialSums[0];
  workgroupBarrier();
  return maximum;
}
`;

export const MORPH_MASS_WGSL = /* wgsl */ `
fn getMorphMass(logKernel: f32, sourceDual: f32, destinationDual: f32) -> f32 {
  if (logKernel == NO_PAIR) { return 0.0; }
  let logMass = (logKernel + destinationDual) + sourceDual;
  // Explicit normal-float32 cutoff keeps the output independent of subnormal flushing.
  if (logMass < -87.33654) { return 0.0; }
  return exp(logMass);
}
`;

export const MORPH_RESIDUAL_WGSL = /* wgsl */ `
fn getMorphMarginalError(mass: f32, population: u32, lane: u32) -> f32 {
  // Three base-2^16 limbs retain 48 fractional bits of each published probability.
  // Each tree sum is exact: at most 128 terms and at most 17 bits per term (mass < 2).
  let scaled = ldexp(mass, 16);
  let coarse = floor(scaled);
  let scaledRemainder = ldexp(scaled - coarse, 16);
  let middle = floor(scaledRemainder);
  let fine = floor(ldexp(scaledRemainder - middle, 16));
  let fineTotal = u32(morphSum(fine, lane)) * population;
  let middleTotal = u32(morphSum(middle, lane)) * population + (fineTotal >> 16u);
  let coarseTotal = u32(morphSum(coarse, lane)) * population + (middleTotal >> 16u);
  if (population == 0u) { return 0.0; }

  // Subtract one from population * sum: the exact uniform target is 1/population.
  // Form the unsigned magnitude before converting back to float32 to avoid cancellation.
  var whole = i32(coarseTotal) - 65536;
  var remainder = ((middleTotal & 0xffffu) << 16u) | (fineTotal & 0xffffu);
  if (whole < 0) {
    whole = -whole;
    if (remainder != 0u) {
      whole -= 1;
      remainder = 0u - remainder;
    }
  }
  return (ldexp(f32(whole), -16) + ldexp(f32(remainder), -48)) / f32(population);
}
`;

export const MORPH_PAIR_GEOMETRY_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${SPLAT_COVARIANCE_WGSL}
${getSymmetricEigenWGSL(3)}

struct MorphPolar {
  factor: mat3x3f,
  valid: bool,
}

fn morphSquaredNorm(matrix: mat3x3f) -> f32 {
  return dot(matrix[0], matrix[0]) + dot(matrix[1], matrix[1]) + dot(matrix[2], matrix[2]);
}

fn morphCovarianceFactor(axes: mat3x3f, scale: vec3f) -> mat3x3f {
  return mat3x3f(axes[0] * scale.x, axes[1] * scale.y, axes[2] * scale.z);
}

fn getMorphPolar(crossFactor: mat3x3f) -> MorphPolar {
  let identity = mat3x3f(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0));
  var orthogonal = crossFactor;
  // Scaled Newton polar iteration; singular values update by
  // s -> (gamma*s + 1/(gamma*s))/2, preserving the singular vector bases.
  for (var iteration = 0u; iteration < 12u; iteration++) {
    let residual = morphSquaredNorm(transpose(orthogonal) * orthogonal - identity);
    if (iteration > 0u && residual <= 4.0e-14) { break; }
    let first = cross(orthogonal[1], orthogonal[2]);
    let second = cross(orthogonal[2], orthogonal[0]);
    let third = cross(orthogonal[0], orthogonal[1]);
    let determinantValue = dot(orthogonal[0], first);
    if (!(determinantValue > 0.0) || !isFiniteValue(determinantValue)) {
      return MorphPolar(identity, false);
    }
    let inverseTranspose = mat3x3f(first, second, third) * (1.0 / determinantValue);
    let gamma = sqrt(sqrt(morphSquaredNorm(inverseTranspose) / morphSquaredNorm(orthogonal)));
    orthogonal = orthogonal * (0.5 * gamma) + inverseTranspose * (0.5 / gamma);
  }
  let gramError = identity - transpose(orthogonal) * orthogonal;
  let residual = morphSquaredNorm(gramError);
  if (!isFiniteValue(residual) || residual > 4.0e-12) {
    return MorphPolar(identity, false);
  }
  // In the quadratic convergence region, apply the near-identity polar correction before
  // multiplying by the unnormalized scale. An early exit alone can leave a costly scale bias.
  orthogonal = orthogonal + (orthogonal * gramError) * 0.5;
  let refinedResidual = morphSquaredNorm(transpose(orthogonal) * orthogonal - identity);
  return MorphPolar(orthogonal, isFiniteValue(refinedResidual) && refinedResidual <= 9.0e-13);
}

// The symmetric eigenvectors describe an unoriented basis. Reconstruct a right-handed basis
// from its first two axes and choose the largest quaternion component for stable conversion.
fn morphRotation(first: vec3f, second: vec3f) -> vec4f {
  let third = cross(first, second);
  let diagonal = vec3f(first.x, second.y, third.z);
  let trace = diagonal.x + diagonal.y + diagonal.z;
  let scalar = vec3f(second.z - third.y, third.x - first.z, first.y - second.x);
  let components = vec4f(1.0 + trace, vec3f(1.0 - trace) + 2.0 * diagonal);
  let largest = max(max(components.x, components.y), max(components.z, components.w));
  var rotation = vec4f(components.x, scalar);
  if (largest == components.y && largest != components.x) {
    rotation = vec4f(scalar.x, components.y, first.y + second.x, first.z + third.x);
  } else if (largest == components.z && largest != components.x) {
    rotation = vec4f(scalar.y, first.y + second.x, components.z, second.z + third.y);
  } else if (largest == components.w && largest != components.x) {
    rotation = vec4f(scalar.z, first.z + third.x, second.z + third.y, components.w);
  }
  let normalized = getSplatUnitQuaternion(rotation);
  return select(normalized, -normalized, normalized.x < 0.0);
}

struct MorphPair {
  logKernel: f32,
  scale: vec3f,
  rotation: vec4f,
}

fn getMorphPair(
  displacement: vec3f,
  sourceScale: vec3f,
  sourceRotation: vec4f,
  destinationScale: vec3f,
  destinationRotation: vec4f,
  fraction: f32,
  epsilon: f32
) -> MorphPair {
  let missing = MorphPair(NO_PAIR, vec3f(0.0), vec4f(1.0, 0.0, 0.0, 0.0));
  let sourceAxes = getSplatRotationMatrix(sourceRotation);
  let destinationAxes = getSplatRotationMatrix(destinationRotation);
  let centreCost = dot(displacement, displacement);
  if (all(sourceAxes[0] == destinationAxes[0]) &&
      all(sourceAxes[1] == destinationAxes[1]) &&
      all(sourceAxes[2] == destinationAxes[2])) {
    // The common axes cancel exactly. Keep small differences in the original scale words.
    let scaleDifference = destinationScale - sourceScale;
    let scaledCost = (centreCost + dot(scaleDifference, scaleDifference)) / epsilon;
    if (!isFiniteValue(scaledCost) ||
        scaledCost > ${getWGSLFloatLiteral(MORPH_MAXIMUM_SCALED_COST)}) { return missing; }
    // Form the interpolation from the nearer endpoint to preserve thin scales near t = 1.
    let scale = select(
      sourceScale + fraction * scaleDifference,
      destinationScale - (1.0 - fraction) * scaleDifference,
      fraction > 0.5
    );
    let rotation = getSplatUnitQuaternion(select(sourceRotation, destinationRotation, fraction == 1.0));
    return MorphPair(-scaledCost, scale, rotation);
  }
  let sourceMaximum = max(sourceScale.x, max(sourceScale.y, sourceScale.z));
  let destinationMaximum = max(destinationScale.x, max(destinationScale.y, destinationScale.z));
  let sourceFactor = morphCovarianceFactor(sourceAxes, sourceScale);
  let destinationFactor = morphCovarianceFactor(destinationAxes, destinationScale);
  // Q = polar(H^T F). Positive scalar rescaling leaves Q unchanged. F^T H Q is SPD,
  // so ||F-HQ||_F^2 is the Bures term and blending the aligned factors gives the W2 geodesic.
  let polar = getMorphPolar(
    transpose(destinationFactor * (1.0 / destinationMaximum)) *
    (sourceFactor * (1.0 / sourceMaximum))
  );
  if (!polar.valid) { return missing; }
  let aligned = destinationFactor * polar.factor;
  let scaledCost = (centreCost + morphSquaredNorm(sourceFactor - aligned)) / epsilon;
  if (!isFiniteValue(scaledCost) || scaledCost > ${getWGSLFloatLiteral(MORPH_MAXIMUM_SCALED_COST)}) {
    return missing;
  }
  if (fraction == 0.0) {
    return MorphPair(-scaledCost, sourceScale, getSplatUnitQuaternion(sourceRotation));
  }
  if (fraction == 1.0) {
    return MorphPair(-scaledCost, destinationScale, getSplatUnitQuaternion(destinationRotation));
  }
  let normalization = max(sourceMaximum, destinationMaximum);
  let blended = sourceFactor * ((1.0 - fraction) / normalization) + aligned * (fraction / normalization);
  let covariance = blended * transpose(blended);
  // Shared solver uses row-major arrays and reads the lower triangle.
  var triangle = array<f32, 9>(
    covariance[0][0], 0.0, 0.0,
    covariance[0][1], covariance[1][1], 0.0,
    covariance[0][2], covariance[1][2], covariance[2][2]
  );
  var vectors: array<f32, 9>;
  let eigen = getSymmetricEigen_3(&triangle, &vectors, 3u, 12u, 1.0e-7);
  let values = vec3f(eigen.values[0], eigen.values[1], eigen.values[2]);
  if (eigen.status != 0u || !all(values > vec3f(0.0))) { return missing; }
  let first = vec3f(vectors[0], vectors[3], vectors[6]);
  let second = vec3f(vectors[1], vectors[4], vectors[7]);
  return MorphPair(-scaledCost, sqrt(values) * normalization, morphRotation(first, second));
}
`;
