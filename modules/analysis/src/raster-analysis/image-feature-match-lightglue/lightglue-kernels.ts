// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

export const LIGHTGLUE_WORKGROUP_SIZE = 64;

// Attention computes the maximum, exponential sum and weighted mean in each key tile,
// then merges the means with weights on a common exponential scale.
export const LIGHTGLUE_REDUCTIONS_WGSL = `
const NEGATIVE_FLOOR: f32 = -3.402823e38;
var<workgroup> sharedFloat: array<f32, 64>;
fn groupMaximum(value: f32, lane: u32) -> f32 {
  sharedFloat[lane] = value;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (lane < stride) { sharedFloat[lane] = max(sharedFloat[lane], sharedFloat[lane + stride]); }
    workgroupBarrier();
  }
  let result = sharedFloat[0];
  workgroupBarrier();
  return result;
}
fn groupSum(value: f32, lane: u32) -> f32 {
  sharedFloat[lane] = value;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (lane < stride) { sharedFloat[lane] += sharedFloat[lane + stride]; }
    workgroupBarrier();
  }
  let result = sharedFloat[0];
  workgroupBarrier();
  return result;
}`;

export const LIGHTGLUE_ARGMAX_WGSL = `
const MISSING_ROW: u32 = 0xffffffffu;
var<workgroup> sharedBest: array<f32, 64>;
var<workgroup> sharedRow: array<u32, 64>;
var<workgroup> sharedIndex: array<u32, 64>;
fn better(score: f32, row: u32, best: f32, bestRow: u32) -> bool {
  return score > best || (score == best && row < bestRow);
}
fn groupArgmax(score: f32, row: u32, compactIndex: u32, lane: u32) -> u32 {
  sharedBest[lane] = score;
  sharedRow[lane] = row;
  sharedIndex[lane] = compactIndex;
  workgroupBarrier();
  for (var stride = 32u; stride != 0u; stride >>= 1u) {
    if (lane < stride) {
      let other = lane + stride;
      if (better(sharedBest[other], sharedRow[other], sharedBest[lane], sharedRow[lane])) {
        sharedBest[lane] = sharedBest[other];
        sharedRow[lane] = sharedRow[other];
        sharedIndex[lane] = sharedIndex[other];
      }
    }
    workgroupBarrier();
  }
  return sharedIndex[0];
}`;

// The Rigi CPU and WGSL GELU use the erf definition. This inverse-polynomial approximation
// has absolute erf error below 1.5e-7 over real inputs.
export const LIGHTGLUE_GELU_WGSL = `
fn gelu(value: f32) -> f32 {
  let x = value * 0.7071067811865475;
  let t = 1.0 / (1.0 + 0.3275911 * abs(x));
  let residual = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-x * x);
  return 0.5 * value * select(residual, 2.0 - residual, x >= 0.0);
}`;

/** log(1 + value) near zero, where adding one can round away the correction. */
export const LIGHTGLUE_SMALL_LOG_ONE_PLUS_WGSL = `
fn smallLogOnePlus(value: f32) -> f32 {
  return value * (1.0 + value * (-0.5 + value * (0.3333333333 +
    value * (-0.25 + value * (0.2 - value * 0.1666666667)))));
}`;
