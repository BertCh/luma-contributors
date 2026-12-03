// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const MORPH_GLOBAL_SOURCE_COUNT = 0;
export const MORPH_GLOBAL_DESTINATION_COUNT = 1;
export const MORPH_GLOBAL_POPULATION_WORDS = 2;
// Align each independent solver's state to a WebGPU storage binding boundary so every state
// slice uses the same shader offsets. Only the first MORPH_STATE_WORDS of each slot are used.
export const MORPH_BLOCK_STATE_STRIDE = 64;

export const MORPH_BLOCK_MASS_WGSL = /* wgsl */ `
fn morphBlockShare(count: u32, total: u32) -> f32 {
  return f32(count) / f32(max(1u, total));
}

// The block/scene caps keep these cross-products in uint32. Subtract integer numerators
// first so nearly equal scene shares do not lose their difference in float32.
fn morphUnmatchedShare(count: u32, total: u32, otherCount: u32, otherTotal: u32) -> f32 {
  let denominator = max(1u, total);
  let otherDenominator = max(1u, otherTotal);
  let numerator = count * otherDenominator;
  let otherNumerator = otherCount * denominator;
  return f32(max(numerator, otherNumerator) - otherNumerator) / f32(denominator * otherDenominator);
}
`;
