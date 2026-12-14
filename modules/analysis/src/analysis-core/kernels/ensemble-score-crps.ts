// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {SCALED_QUOTIENT_WGSL} from './scaled-quotient-wgsl';
import {GET_NAN_WGSL, IS_FINITE_BITS_WGSL} from './wgsl-common';
import {createWGSLKernelNode} from './wgsl-kernel-nodes';

/** Lanes of the per-site CRPS workgroup. */
export const CRPS_LANES = 64;

/** Normalize before overflow, retaining the direct difference when it is representable. */
export const ENSEMBLE_DISTANCE_WGSL = `${IS_FINITE_BITS_WGSL}
${SCALED_QUOTIENT_WGSL}
fn getEnsembleWeightedDifference(first: f32, second: f32, weight: f32) -> f32 {
  let difference = first - second;
  if (!isFiniteBits(first) || !isFiniteBits(second)) {
    let firstMagnitudeBits = bitcast<u32>(first) & 0x7fffffffu;
    let secondMagnitudeBits = bitcast<u32>(second) & 0x7fffffffu;
    if (firstMagnitudeBits > 0x7f800000u || secondMagnitudeBits > 0x7f800000u ||
        (firstMagnitudeBits == 0x7f800000u && secondMagnitudeBits == 0x7f800000u)) { return getNaN(); }
    // Publish an infinite observation distance by bits; never ask finite-math arithmetic to
    // manufacture the exceptional value from nonfinite subtraction.
    return bitcast<f32>(max(firstMagnitudeBits, secondMagnitudeBits));
  }
  if (isFiniteBits(difference)) { return abs(difference) * weight; }
  // Keep scaling ahead of subtraction even under reassociation. All score weights are in
  // (0, 1], and a finite overflowing difference needs weight <= 0.5 for a finite score.
  let divisor = 1.0 / weight;
  return abs(getScaledQuotient(first, divisor, 1.0, 0)
    - getScaledQuotient(second, divisor, 1.0, 0));
}`;

const EMPIRICAL_SCALING_WGSL = /* wgsl */ `
fn getEmpiricalScoreInput(word: u32, scaled: bool) -> f32 {
  if (!scaled) { return bitcast<f32>(word); }
  let magnitude = word & 0x7fffffffu;
  if (magnitude >= 0x00800000u) { return bitcast<f32>(word + (64u << 23u)); }
  let value = ldexp(f32(magnitude), -85);
  return select(value, -value, (word & 0x80000000u) != 0u);
}`;

/** Builds the per-site CRPS kernel for validated member-major inputs. @internal */
export function createEnsembleCRPSNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    ensemble: GraphDataView<'float32'>;
    observations: GraphDataView<'float32'>;
    output: GraphDataView<'float32'>;
    memberCount: number;
    dimension: number;
    fair: boolean;
  }
): GPUCommandNode<Parameters> {
  const {id, ensemble, observations, output, memberCount, dimension, fair} = props;
  const memberCountText = `${memberCount}u`;
  const dimensionText = `${dimension}u`;
  const pairFactor = 1 / (2 * memberCount * (fair ? memberCount - 1 : memberCount));
  const inputType = fair ? 'f32' : 'u32';
  // Select one frame for the entire site before taking either weighted difference.
  const empiricalFrame = /* wgsl */ `
  var largestWord = 0u;
  if (site < ${dimensionText}) {
    largestWord = observations[observationsOffset + site] & 0x7fffffffu;
    for (var member = lane; member < ${memberCountText}; member += ${CRPS_LANES}u) {
      let word = ensemble[ensembleOffset + member * ${dimensionText} + site];
      largestWord = max(largestWord, word & 0x7fffffffu);
    }
  }
  invalidMembers[lane] = largestWord;
  workgroupBarrier();
  for (var stride = ${CRPS_LANES / 2}u; stride > 0u; stride = stride / 2u) {
    if (lane < stride) {
      invalidMembers[lane] = max(invalidMembers[lane], invalidMembers[lane + stride]);
    }
    workgroupBarrier();
  }
  let scaled = invalidMembers[0] < 0x1f800000u;
  workgroupBarrier();
  `;
  const readInput = (word: string) => (fair ? word : `getEmpiricalScoreInput(${word}, scaled)`);

  // Each lane sums its members in order, then a fixed tree reduces the lanes.
  return createWGSLKernelNode<Parameters>(graph, {
    id,
    operation: 'GPUEnsembleScores',
    variant: fair ? 'crps-fair' : 'crps',
    bindings: [
      {name: 'ensemble', view: ensemble, type: inputType, access: 'read'},
      {name: 'observations', view: observations, type: inputType, access: 'read'},
      {name: 'crps', view: output, type: 'f32', access: 'read_write'}
    ],
    workgroupSize: CRPS_LANES,
    invocationCount: dimension * CRPS_LANES,
    guardIndex: false,
    declarations: `${ENSEMBLE_DISTANCE_WGSL}\n${GET_NAN_WGSL}
${fair ? '' : EMPIRICAL_SCALING_WGSL}
var<workgroup> partials: array<f32, ${CRPS_LANES}>;
var<workgroup> invalidMembers: array<u32, ${CRPS_LANES}>;`,
    body: `let site = index / ${CRPS_LANES}u;
  let lane = localInvocationIndex;
  ${fair ? '' : empiricalFrame}
  var laneSum = 0.0;
  var laneInvalid = 0u;
  if (site < ${dimensionText}) {
    let observed = ${readInput('observations[observationsOffset + site]')};
    for (var member = lane; member < ${memberCountText}; member += ${CRPS_LANES}u) {
      let value = ${readInput(`ensemble[ensembleOffset + member * ${dimensionText} + site]`)};
      if (!isFiniteBits(value)) { laneInvalid = 1u; continue; }
      ${
        fair
          ? `
      // Rank ties by member index. Each member owns the interval to its successor;
      // tied intervals have length zero. This avoids subtracting large score means.
      var rank = 0u;
      var nextValue = value;
      var hasNext = false;
      for (var other = 0u; other < ${memberCountText}; other++) {
        let otherValue = ensemble[ensembleOffset + other * ${dimensionText} + site];
        if (!isFiniteBits(otherValue)) { laneInvalid = 1u; continue; }
        if (otherValue < value || (otherValue == value && other < member)) { rank += 1u; }
        if (otherValue > value || (otherValue == value && other > member)) {
          if (!hasNext || otherValue < nextValue) { nextValue = otherValue; hasNext = true; }
        }
      }
      if (rank == 0u && observed < value) {
        laneSum += getEnsembleWeightedDifference(value, observed, 1.0);
      }
      if (rank == ${memberCount - 1}u && observed > value) {
        laneSum += getEnsembleWeightedDifference(observed, value, 1.0);
      }
      if (hasNext) {
        let below = f32(rank + 1u) / f32(${memberCount});
        let above = f32(${memberCount - 1}u - rank) / f32(${memberCount});
        if (observed > value && rank > 0u) {
          laneSum += getEnsembleWeightedDifference(min(observed, nextValue), value,
            below * (f32(rank) / f32(${memberCount - 1})));
        }
        if (observed < nextValue && rank < ${memberCount - 2}u) {
          laneSum += getEnsembleWeightedDifference(nextValue, max(observed, value),
            above * (f32(${memberCount - 2}u - rank) / f32(${memberCount - 1})));
        }
      }
      // A NaN observation must not silently skip every interval comparison.
      if ((bitcast<u32>(observed) & 0x7fffffffu) > 0x7f800000u) { laneSum = getNaN(); }
      `
          : `      var pairSum = 0.0;
      for (var other = 0u; other < ${memberCountText}; other++) {
        let otherValue = getEmpiricalScoreInput(ensemble[ensembleOffset + other * ${dimensionText} + site], scaled);
        pairSum += getEnsembleWeightedDifference(value, otherValue, f32(${pairFactor}));
      }
      laneSum += getEnsembleWeightedDifference(value, observed, 1.0 / f32(${memberCount})) - pairSum;`
      }

    }
  }
  partials[lane] = laneSum;
  invalidMembers[lane] = laneInvalid;
  workgroupBarrier();
  for (var stride = ${CRPS_LANES / 2}u; stride > 0u; stride = stride / 2u) {
    if (lane < stride) {
      partials[lane] = partials[lane] + partials[lane + stride];
      invalidMembers[lane] = invalidMembers[lane] | invalidMembers[lane + stride];
    }
    workgroupBarrier();
  }
  if (lane == 0u && site < ${dimensionText}) {
    if (invalidMembers[0] != 0u) { crps[crpsOffset + site] = getNaN(); }
    ${fair ? '' : 'else if (scaled) { crps[crpsOffset + site] = ldexp(partials[0], -64); }'}
    else { crps[crpsOffset + site] = partials[0]; }
  }`
  });
}
