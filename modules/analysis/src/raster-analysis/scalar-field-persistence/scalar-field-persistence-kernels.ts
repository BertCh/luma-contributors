// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getSpillCommonWGSL} from '../raster-grid/raster-spill-wgsl';

export function getPersistenceEdgeWGSL(width: number, height: number, connectivity: 4 | 8): string {
  return /* wgsl */ `
${getSpillCommonWGSL(width, height)}
const CELL_COUNT: u32 = ${width * height}u;
const EDGE_SLOTS: u32 = ${connectivity / 2}u;

fn getPersistenceNeighbor(edge: u32) -> u32 {
  // The shared offsets are east, southeast, south, southwest in this half-neighborhood.
  return getSpillNeighbor(edge / EDGE_SLOTS, (edge % EDGE_SLOTS) ${connectivity === 4 ? '* 2u' : ''});
}
`;
}

/** Scatter the minimum birth rank to the current ancestor and double the parent link. */
export const PERSISTENCE_ELDER_JUMP_WGSL = /* wgsl */ `
  let ancestor = table[tableOffset + index];
  var next = NONE;
  if (ancestor != NONE) {
    let candidate = atomicLoad(&elders[eldersOffset + index]);
    if (candidate != NONE) { atomicMin(&elders[eldersOffset + ancestor], candidate); }
    next = table[tableOffset + ancestor];
  }
  scratch[scratchOffset + index] = next;
  if (next != NONE) { atomicOr(&pending[pendingOffset], 1u); }
`;
