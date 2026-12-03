// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ROUNDED_DIFFERENCE_WGSL} from '../../../analysis-core/kernels/rounded-difference-wgsl';
import {IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {
  GPU_POINT_CLOUD_SINKHORN_MASKED_LOG_MASS,
  POINT_CLOUD_SINKHORN_MAXIMUM_COORDINATE,
  POINT_CLOUD_SINKHORN_MAXIMUM_EPSILON,
  POINT_CLOUD_SINKHORN_MAXIMUM_SCALED_COST,
  POINT_CLOUD_SINKHORN_MINIMUM_DISPLACEMENT,
  POINT_CLOUD_SINKHORN_MINIMUM_NORMAL
} from './point-cloud-sinkhorn-parameters';

/** One lane per point in the streamed tile. */
export const POINT_CLOUD_SINKHORN_TILE_SIZE = 64;
/** Fixed space bound. Each row retains at most this many summaries across passes. */
export const POINT_CLOUD_SINKHORN_MAXIMUM_PARTITIONS = 16;
/** Running maximum, shifted mass sum, log of the weighted cost sum, invalid-pair flag. */
export const POINT_CLOUD_SINKHORN_PARTIAL_STRIDE = 4;
/** Source residual and invalid-result flag for this row. */
export const POINT_CLOUD_SINKHORN_ROW_DIAGNOSTIC_STRIDE = 2;
/** Source residual, count of rows with an invalid result, target residual. */
export const POINT_CLOUD_SINKHORN_DIAGNOSTIC_COUNT = 3;

export const POINT_CLOUD_SINKHORN_STATE_LENGTH = 4;
export const POINT_CLOUD_SINKHORN_STATE_WGSL = /* wgsl */ `
const VALIDITY: u32 = 0u;
const CONVERGED: u32 = 1u;
const ITERATION_COUNT: u32 = 2u;
const INVALID_COUNT: u32 = 3u;
`;

const MASKED_LOG_WGSL = /* wgsl */ `
const MASKED_LOG_MASS: f32 = ${GPU_POINT_CLOUD_SINKHORN_MASKED_LOG_MASS};
`;

export const POINT_CLOUD_SINKHORN_VALIDATE_ROWS_WGSL = /* wgsl */ `
const MAXIMUM_COORDINATE: f32 = ${POINT_CLOUD_SINKHORN_MAXIMUM_COORDINATE}.0;

fn validCoordinate(bits: u32) -> bool {
  let magnitude = bits & 0x7fffffffu;
  return magnitude == 0u ||
    (magnitude >= 0x00800000u && magnitude <= bitcast<u32>(MAXIMUM_COORDINATE));
}
`;

export const POINT_CLOUD_SINKHORN_MASS_RATIO_WGSL = /* wgsl */ `
${MASKED_LOG_WGSL}
// Give subnormal masses the same mantissa/exponent representation as normal ones. Decode by
// bits so mass normalization is independent of hardware flush-to-zero behavior on inputs.
fn decomposeMass(bits: u32) -> vec2<f32> {
  let exponent = bits >> 23u;
  let fraction = bits & 0x007fffffu;
  if (exponent == 0u) {
    let shift = countLeadingZeros(fraction) - 8u;
    let mantissa = bitcast<f32>(0x3f800000u | ((fraction << shift) & 0x007fffffu));
    return vec2<f32>(mantissa, -126.0 - f32(shift));
  }
  return vec2<f32>(bitcast<f32>(0x3f800000u | fraction), f32(exponent) - 127.0);
}

fn logMassRatio(bits: u32, maximumBits: u32) -> f32 {
  let massParts = decomposeMass(bits);
  let maximumParts = decomposeMass(maximumBits);
  return log(massParts.x / maximumParts.x) + (massParts.y - maximumParts.y) * 0.6931471805599453;
}
`;

export const POINT_CLOUD_SINKHORN_NORMALIZE_WGSL = MASKED_LOG_WGSL;

export const POINT_CLOUD_SINKHORN_VALID_PARAMETERS_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
const MINIMUM_NORMAL: f32 = ${POINT_CLOUD_SINKHORN_MINIMUM_NORMAL};
const MAXIMUM_EPSILON: f32 = ${POINT_CLOUD_SINKHORN_MAXIMUM_EPSILON};

fn validParameters(epsilon: f32, tolerance: f32, inverseEpsilon: f32, roundingMask: u32) -> bool {
  if (!isFiniteValue(epsilon) || epsilon < MINIMUM_NORMAL || epsilon > MAXIMUM_EPSILON ||
      !isFiniteValue(tolerance) || tolerance < MINIMUM_NORMAL || tolerance > 2.0 ||
      !isFiniteValue(inverseEpsilon) || inverseEpsilon < MINIMUM_NORMAL ||
      inverseEpsilon > MAXIMUM_EPSILON || roundingMask != 0u) {
    return false;
  }
  // Check exponents before multiplying to reject malformed reciprocal slots without overflow.
  let exponentSum = (bitcast<u32>(epsilon) >> 23u) + (bitcast<u32>(inverseEpsilon) >> 23u);
  return exponentSum >= 252u && exponentSum <= 254u &&
    abs(epsilon * inverseEpsilon - 1.0) <= 0.00000024;
}
`;

export const POINT_CLOUD_SINKHORN_EMPTY_LOG_COST_WGSL = /* wgsl */ `
const EMPTY_LOG_COST: f32 = ${GPU_POINT_CLOUD_SINKHORN_MASKED_LOG_MASS};
`;

export const POINT_CLOUD_SINKHORN_LOG_COST_RANGE_WGSL = /* wgsl */ `
const LOG_MINIMUM_NORMAL_COST: f32 = ${Math.log(POINT_CLOUD_SINKHORN_MINIMUM_NORMAL)};
// Last float32 below log(max finite float32), so exp's input stays in a finite output range.
const LOG_MAXIMUM_FINITE_COST: f32 = 88.72283172607421875;
`;

// Mass and cost have separate scales. A pair weight that rounds to zero on the mass scale can
// still make a normal contribution to cost, whose leaf is log(weight) + log(ground distance²).
const LOG_SUM_WGSL = /* wgsl */ `
const PARTIAL_STRIDE: u32 = ${POINT_CLOUD_SINKHORN_PARTIAL_STRIDE}u;
${POINT_CLOUD_SINKHORN_EMPTY_LOG_COST_WGSL}

fn mergeLogCosts(first: f32, second: f32) -> f32 {
  if (first == EMPTY_LOG_COST) { return second; }
  if (second == EMPTY_LOG_COST) { return first; }
  let largest = max(first, second);
  return largest + log(1.0 + exp(min(first, second) - largest));
}

fn mergeSummaries(first: vec4<f32>, second: vec4<f32>) -> vec4<f32> {
  let badPair = max(first.w, second.w);
  if (first.y == 0.0) {
    return vec4<f32>(second.xyz, badPair);
  }
  if (second.y == 0.0) {
    return vec4<f32>(first.xyz, badPair);
  }
  let largest = max(first.x, second.x);
  let shiftedMass = first.y * exp(first.x - largest) + second.y * exp(second.x - largest);
  return vec4<f32>(largest, shiftedMass, mergeLogCosts(first.z, second.z), badPair);
}
`;

export const POINT_CLOUD_SINKHORN_TILES_WGSL = /* wgsl */ `
override PARTITION_COUNT: u32;
override TILES_PER_PARTITION: u32;
override OPPOSITE_COUNT: u32;
override MEASURE_COUPLING: u32;
override MEASURE_COST: u32;

const TILE_SIZE: u32 = ${POINT_CLOUD_SINKHORN_TILE_SIZE}u;
const MINIMUM_DISPLACEMENT: f32 = ${POINT_CLOUD_SINKHORN_MINIMUM_DISPLACEMENT};
const MAXIMUM_SCALED_COST: f32 = ${POINT_CLOUD_SINKHORN_MAXIMUM_SCALED_COST}.0;
const INVERSE_MAXIMUM_SCALED_COST: f32 = ${1 / POINT_CLOUD_SINKHORN_MAXIMUM_SCALED_COST};
const MINIMUM_NORMAL_COST: f32 = ${POINT_CLOUD_SINKHORN_MINIMUM_NORMAL};
${MASKED_LOG_WGSL}
${LOG_SUM_WGSL}
${ROUNDED_DIFFERENCE_WGSL}

var<workgroup> summaries: array<vec4<f32>, TILE_SIZE>;

fn getCouplingExponent(own: f32, other: f32, scaledCost: f32, roundingMask: u32) -> f32 {
  // Cancel the larger potential against the larger opposing term before adding the small terms.
  // The ordering is symmetric in the two potentials, so both marginal passes see the same score.
  let larger = max(own, other);
  let smaller = min(own, other);
  if (-smaller > scaledCost) {
    let remaining = getRoundedDifference(larger, -smaller, roundingMask);
    return getRoundedDifference(remaining, scaledCost, roundingMask);
  }
  let remaining = getRoundedDifference(larger, scaledCost, roundingMask);
  return getRoundedDifference(remaining, -smaller, roundingMask);
}
`;

export const POINT_CLOUD_SINKHORN_TILES_BODY = /* wgsl */ `
  // All lanes execute the barriers, including the masked tail lanes of a tile.
  if (workgroupIndex >= INVOCATION_COUNT / TILE_SIZE) { return; }
  let row = workgroupIndex / PARTITION_COUNT;
  let partitionIndex = workgroupIndex % PARTITION_COUNT;
  let lane = localInvocationIndex;
  var summary = vec4<f32>(0.0, 0.0, EMPTY_LOG_COST, 0.0);

  let queryLogMass = ownLogMass[ownLogMassOffset + row];
  if (queryLogMass != MASKED_LOG_MASS) {
    let queryOffset = ownPositionsOffset + 2u * row;
    let query = vec2<f32>(ownPositions[queryOffset], ownPositions[queryOffset + 1u]);
    let epsilon = parameters[parametersOffset];
    let inverseEpsilon = parameters[parametersOffset + 2u];
    let roundingMask = bitcast<u32>(parameters[parametersOffset + 3u]);
    let queryPotential = ownPotential[ownPotentialOffset + row];
    for (var tile = 0u; tile < TILES_PER_PARTITION; tile++) {
      let oppositeRow = (tile * PARTITION_COUNT + partitionIndex) * TILE_SIZE + lane;
      if (oppositeRow < OPPOSITE_COUNT) {
        let logMass = otherLogMass[otherLogMassOffset + oppositeRow];
        if (logMass != MASKED_LOG_MASS) {
          let pointOffset = otherPositionsOffset + 2u * oppositeRow;
          let point = vec2<f32>(otherPositions[pointOffset], otherPositions[pointOffset + 1u]);
          let differenceX = getRoundedDifference(query.x, point.x, roundingMask);
          let differenceY = getRoundedDifference(query.y, point.y, roundingMask);
          // Compare the inputs too: the subtraction itself can flush a subnormal difference.
          if ((query.x != point.x && abs(differenceX) < MINIMUM_DISPLACEMENT) ||
              (query.y != point.y && abs(differenceY) < MINIMUM_DISPLACEMENT)) {
            summary.w = 1.0;
            continue;
          }
          let squareX = getRoundedDifference(differenceX * differenceX, 0.0, roundingMask);
          let squareY = getRoundedDifference(differenceY * differenceY, 0.0, roundingMask);
          let cost = getRoundedDifference(squareX, -squareY, roundingMask);
          // Check before multiplying by the reciprocal to avoid overflow on out-of-range pairs.
          if (cost * INVERSE_MAXIMUM_SCALED_COST > epsilon) {
            summary.w = 1.0;
            continue;
          }
          let roundedCost = getRoundedDifference(cost * inverseEpsilon, 0.0, roundingMask);
          if (roundedCost > MAXIMUM_SCALED_COST) {
            summary.w = 1.0;
            continue;
          }
          let scaledCost = select(0.0, roundedCost, roundedCost >= MINIMUM_NORMAL_COST);
          let potential = otherPotential[otherPotentialOffset + oppositeRow];
          var score = logMass + getRoundedDifference(potential, scaledCost, roundingMask);
          if (MEASURE_COUPLING != 0u) {
            let exponent = getCouplingExponent(queryPotential, potential, scaledCost, roundingMask);
            let logMassProduct = getRoundedDifference(queryLogMass, -logMass, roundingMask);
            score = getRoundedDifference(logMassProduct, -exponent, roundingMask);
          }
          var logCost = EMPTY_LOG_COST;
          if (MEASURE_COST != 0u && cost > 0.0) {
            logCost = score + log(cost);
          }
          summary = mergeSummaries(summary, vec4<f32>(score, 1.0, logCost, 0.0));
        }
      }
    }
  }

  summaries[lane] = summary;
  workgroupBarrier();
  for (var stride = TILE_SIZE / 2u; stride > 0u; stride = stride >> 1u) {
    if (lane < stride) {
      summaries[lane] = mergeSummaries(summaries[lane], summaries[lane + stride]);
    }
    workgroupBarrier();
  }

  if (lane == 0u) {
    let result = summaries[0];
    let destination = partialsOffset + workgroupIndex * PARTIAL_STRIDE;
    partials[destination] = result.x;
    partials[destination + 1u] = result.y;
    partials[destination + 2u] = result.z;
    partials[destination + 3u] = result.w;
  }
`;

const MERGE_PARTITIONS_WGSL = /* wgsl */ `
override PARTITION_COUNT: u32;
${MASKED_LOG_WGSL}
${LOG_SUM_WGSL}

fn mergePartitions(row: u32) -> vec4<f32> {
  var summary = vec4<f32>(0.0, 0.0, EMPTY_LOG_COST, 0.0);
  for (var partitionIndex = 0u; partitionIndex < PARTITION_COUNT; partitionIndex++) {
    let base = partialsOffset + (row * PARTITION_COUNT + partitionIndex) * PARTIAL_STRIDE;
    let value = vec4<f32>(partials[base], partials[base + 1u], partials[base + 2u], partials[base + 3u]);
    summary = mergeSummaries(summary, value);
  }
  return summary;
}
`;

export const POINT_CLOUD_SINKHORN_UPDATE_WGSL = MERGE_PARTITIONS_WGSL;

export const POINT_CLOUD_SINKHORN_UPDATE_BODY = /* wgsl */ `
  let summary = mergePartitions(index);
  var nextPotential = 0.0;
  if (summary.y > 0.0) {
    nextPotential = -(summary.x + log(summary.y));
  }
  ownPotential[ownPotentialOffset + index] = nextPotential;
`;

export const POINT_CLOUD_SINKHORN_MEASURE_TARGET_BODY = /* wgsl */ `
  let summary = mergePartitions(index);
  let logMass = ownLogMass[ownLogMassOffset + index];
  var marginal = 0.0;
  var error = 0.0;
  if (logMass != MASKED_LOG_MASS) {
    if (summary.y > 0.0) {
      marginal = exp(summary.x + log(summary.y));
    }
    error = abs(marginal - exp(logMass));
  }
  targetMarginal[targetMarginalOffset + index] = marginal;
  targetError[targetErrorOffset + index] = error;
`;

export const POINT_CLOUD_SINKHORN_MEASURE_WGSL = /* wgsl */ `
${MERGE_PARTITIONS_WGSL}
${IS_FINITE_VALUE_WGSL}
const ROW_DIAGNOSTIC_STRIDE: u32 = ${POINT_CLOUD_SINKHORN_ROW_DIAGNOSTIC_STRIDE}u;
`;

export const POINT_CLOUD_SINKHORN_MEASURE_BODY = /* wgsl */ `
  let summary = mergePartitions(index);
  let logMass = ownLogMass[ownLogMassOffset + index];
  var marginal = 0.0;
  var error = 0.0;
  var badRow = summary.w;
  if (logMass != MASKED_LOG_MASS) {
    let desiredMass = exp(logMass);
    if (summary.y > 0.0) {
      marginal = exp(summary.x + log(summary.y));
      if (!isFiniteValue(summary.z)) {
        badRow = 1.0;
      }
    } else {
      badRow = 1.0;
    }
    error = abs(marginal - desiredMass);
  }
  sourceMarginal[sourceMarginalOffset + index] = marginal;
  rowLogCosts[rowLogCostsOffset + index] = summary.z;
  let destination = rowDiagnosticsOffset + index * ROW_DIAGNOSTIC_STRIDE;
  rowDiagnostics[destination] = error;
  rowDiagnostics[destination + 1u] = badRow;
`;
