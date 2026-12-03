// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {UNREACHED_ACTIVE_SET_ITERATION} from './active-set-parameters';

export const INITIALIZE_PROPAGATION_WGSL = /* wgsl */ `
  let seeded = mask[maskOffset + index] != 0u && seedMask[seedMaskOffset + index] != 0u;
  seedFlags[seedFlagsOffset + index] = select(0u, 1u, seeded);
  arrivalIterations[arrivalIterationsOffset + index] = select(${UNREACHED_ACTIVE_SET_ITERATION}u, 0u, seeded);
  neighborCounts[neighborCountsOffset + index] = 0u;`;

export const EXPAND_PROPAGATION_DECLARATIONS = /* wgsl */ `
override GRID_WIDTH: u32;
override GRID_HEIGHT: u32;
const UNREACHED: u32 = ${UNREACHED_ACTIVE_SET_ITERATION}u;

fn addNeighborContribution(neighbor: u32, nextIteration: u32) {
  if (mask[maskOffset + neighbor] == 0u) { return; }
  // Each source reaches this function at most once per neighbor over the entire execution.
  // Exactly one contribution crosses the threshold of two; atomicMin preserves initial seeds.
  let previousCount = atomicAdd(&neighborCounts[neighborCountsOffset + neighbor], 1u);
  if (previousCount == 1u) {
    let previousArrival = atomicMin(&arrivalIterations[arrivalIterationsOffset + neighbor], nextIteration);
    if (previousArrival == UNREACHED) {
      appendActiveSetRow(neighbor);
    }
  }
}
`;

export const EXPAND_PROPAGATION_WGSL = /* wgsl */ `
  let column = activeRow % GRID_WIDTH;
  let row = activeRow / GRID_WIDTH;
  if (column > 0u) { addNeighborContribution(activeRow - 1u, nextIteration); }
  if (column + 1u < GRID_WIDTH) { addNeighborContribution(activeRow + 1u, nextIteration); }
  if (row > 0u) { addNeighborContribution(activeRow - GRID_WIDTH, nextIteration); }
  if (row + 1u < GRID_HEIGHT) { addNeighborContribution(activeRow + GRID_WIDTH, nextIteration); }`;
