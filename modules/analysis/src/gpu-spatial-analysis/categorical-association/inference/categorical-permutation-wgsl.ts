// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {PHILOX_PURPOSES, PHILOX_WGSL} from '../../../analysis-core/kernels/philox-random';

/** CounterRandomStream word addressing shared by the two small exact Fisher–Yates samplers. */
export function getCategoricalPermutationWGSL(rowCount: number, categoryCount: number): string {
  return /* wgsl */ `
const ROWS: u32 = ${rowCount}u;
const CATEGORIES: u32 = ${categoryCount}u;
const MISSING: u32 = 0xffffffffu;
${PHILOX_WGSL}

// The key words are the caller's CounterRandomStream seed and scenario. Three disjoint
// high cell ranges distinguish global, fixed-focal, and local-composition draws.
fn randomBelow(length: u32, cell: u32, replicate: u32, remaining: u32) -> u32 {
  let key = vec2<u32>(parameters[parametersOffset], parameters[parametersOffset + 1u]);
  let threshold = (0u - length) % length;
  var attempt = 0u;
  loop {
    let draw = (attempt << 6u) | (remaining - 1u);
    let word = philox4x32(vec4<u32>(cell, replicate, draw, ${PHILOX_PURPOSES.counterRandomStream.id}u), key).x;
    let product = philoxMulHiLo(word, length);
    if (product.y >= threshold) { return product.x; }
    attempt++;
  }
  return 0u;
}
fn shuffleCategories(
  labels: ptr<function, array<u32, ${rowCount}>>,
  count: u32,
  cell: u32,
  replicate: u32
) {
  for (var remaining = count; remaining > 1u; remaining--) {
    let chosen = randomBelow(remaining, cell, replicate, remaining);
    let last = remaining - 1u;
    let original = (*labels)[last];
    (*labels)[last] = (*labels)[chosen];
    (*labels)[chosen] = original;
  }
}`;
}
