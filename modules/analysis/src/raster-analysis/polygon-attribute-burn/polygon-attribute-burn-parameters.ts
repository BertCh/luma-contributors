// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {IS_FINITE_VALUE_BITS_WGSL} from '../../analysis-core/kernels/wgsl-common';

/** GPUSort accepts at most 2^31 rows, including the rasterizer's crossing slots. */
export const MAXIMUM_POLYGON_BURN_SORT_LENGTH = 0x80000000;
/** Bounds doubled vertex addresses and the rasterizer's three longitude copies in uint32. */
export const MAXIMUM_POLYGON_BURN_VERTEX_COUNT = Math.floor(0xffffffff / 3);

export const POLYGON_BURN_PRIORITY_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_BITS_WGSL}
fn getPriority(word: u32, included: bool) -> u32 {
  if (!included || !isFiniteValueBits(word)) { return 0xffffffffu; }
  // Ascending unsigned keys order negative floats after positive floats, with larger
  // values first in either sign. Give both signed zeros the same priority.
  let canonical = select(word, 0u, (word & 0x7fffffffu) == 0u);
  return select(canonical ^ 0x7fffffffu, canonical, (canonical & 0x80000000u) != 0u);
}
`;
