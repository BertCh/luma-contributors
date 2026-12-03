// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  BAYESIAN_CHANGE_LOG_SCALE,
  BAYESIAN_CHANGE_ZERO_COUNT_BITS
} from './bayesian-change-parameters';

// Emit a typed literal because wgsl_reflect evaluates the WGSL constant shift as f32.
const BAYESIAN_CHANGE_ZERO_COUNT_MASK = 2 ** BAYESIAN_CHANGE_ZERO_COUNT_BITS - 1;

const PROBABILITY_WORDS_WGSL = /* wgsl */ `
// Read the original float32 words, including denormals, before any float arithmetic.
fn isZeroProbability(word: u32) -> bool {
  return (word & 0x7fffffffu) == 0u;
}

fn isProbability(word: u32) -> bool {
  return isZeroProbability(word) || word <= 0x3f800000u;
}

fn negativeLogProbability(word: u32) -> f32 {
  if (isZeroProbability(word)) { return 0.0; }
  if (word < 0x00800000u) {
    // A positive subnormal is the unsigned mantissa multiplied by 2^-149.
    return 149.0 - log2(f32(word));
  }
  return max(0.0, -log2(bitcast<f32>(word)));
}
`;

export const BAYESIAN_CHANGE_ENCODE_WGSL = /* wgsl */ `
${PROBABILITY_WORDS_WGSL}

fn encodeLikelihood(word: u32) -> u32 {
  return u32(round(negativeLogProbability(word) * ${BAYESIAN_CHANGE_LOG_SCALE}.0));
}
`;

export const BAYESIAN_CHANGE_PUBLISH_WGSL = /* wgsl */ `
${PROBABILITY_WORDS_WGSL}
${GET_NAN_WGSL}

const ZERO_COUNT_BITS: u32 = ${BAYESIAN_CHANGE_ZERO_COUNT_BITS}u;
const ZERO_COUNT_MASK: u32 = ${BAYESIAN_CHANGE_ZERO_COUNT_MASK}u;
const EXCLUDED_COST: u32 = 0xffffffffu;

fn liveEvidenceCost(prior: u32, zeroCounts: u32, cost: u32) -> u32 {
  return select(cost, EXCLUDED_COST, isZeroProbability(prior) || (zeroCounts & ZERO_COUNT_MASK) != 0u);
}

fn relativeCost(prior: u32, cost: u32, minimumCost: u32) -> f32 {
  if (cost == EXCLUDED_COST) { return 65536.0; }
  // Subtract the common evidence in uint32 before rounding two long prefixes to float32.
  return f32(cost - minimumCost) / ${BAYESIAN_CHANGE_LOG_SCALE}.0 + negativeLogProbability(prior);
}

fn writePosterior(row: u32, probabilities: vec4f, valid: u32) {
  let destination = posteriorOffset + 4u * row;
  posterior[destination] = probabilities.x;
  posterior[destination + 1u] = probabilities.y;
  posterior[destination + 2u] = probabilities.z;
  posterior[destination + 3u] = probabilities.w;
  validity[validityOffset + row] = valid;
}
`;
