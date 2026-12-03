// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {RASTER_FINITE_WGSL} from '../remote-sensing/raster-kernel-utils';

/** Shared normalized-exponential arithmetic for dense-head inference and labelled loss. */
export const EMBEDDING_HEAD_SOFTMAX_WGSL = /* wgsl */ `
${RASTER_FINITE_WGSL}
fn embeddingHeadSoftmaxTerm(logit: f32, largest: f32) -> f32 {
  // Terms below the float32 subnormal range round to zero. This also handles a
  // negative overflow in the difference of two individually finite logits.
  let difference = logit - largest;
  if (difference < -104.0) { return 0.0; }
  return exp(difference);
}
`;

/** Keeps the linear classifier's dot products and logit differences in the finite f32 range. */
export const EMBEDDING_HEAD_LINEAR_RANGE_WGSL = /* wgsl */ `
fn embeddingHeadLinearValueInRange(value: f32) -> bool {
  // At most 1024 products of magnitude 2^112, plus a bias of magnitude 2^56.
  return (bitcast<u32>(value) & 0x7fffffffu) <= bitcast<u32>(0x1p56f);
}
`;

export const EMBEDDING_HEAD_LOG_ONE_PLUS_WGSL = /* wgsl */ `
fn embeddingHeadLogOnePlus(value: f32) -> f32 {
  if (value > 0.125) { return log(1.0 + value); }
  // For 0 <= value <= 1/8 the eight-term alternating series has relative
  // truncation error below 8e-9. It also preserves tails smaller than one ulp at 1.
  let upper = 1.0 / 5.0 + value * (-1.0 / 6.0 + value * (1.0 / 7.0 - value / 8.0));
  return value * (1.0 + value * (-0.5 + value * (1.0 / 3.0 + value * (-0.25 + value * upper))));
}
`;
