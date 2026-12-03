// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Radius 1.5 selects three adjacent variogram pairs, each with difference of magnitude two.
// Radius 2.5 adds the two distance-two correlogram pairs. The five products sum to -4,
// so Moran's I is (4 / 5) * (-4 / 16). The fourth/second moment ratio is 4 * 64 / 16^2.
export const PAIR_SCRATCH_ORACLE = {
  variogram: {statistics: [4, 3, 5, 0, 6], semivariances: [2], pairCounts: [3]},
  correlogram: {statistics: [4, 3, 4, 16, 1], moransI: [-1 / 5], pairCounts: [5]}
};

// The chain sums eastward inclusive prefixes. The two vertices in the cycle cannot solve their
// dependency; the isolated outlet still publishes its own injection.
export const BRANCHING_SCRATCH_ORACLE = {
  chain: {values: [2, 5, 10], status: [1, 1, 1], unresolvedCount: [0]},
  cycle: {values: [NaN, NaN, 13], status: [2, 2, 1], unresolvedCount: [2]}
};

/** A simple rectangle contributes one segment per edge, in original input order. */
export function getRoundedRectangleEdges(positions: readonly number[], step: number): number[] {
  const rounded = positions.map(value =>
    Math.fround(Math.floor(Math.fround(value) / step + 0.5) * step)
  );
  const edges: number[] = [];
  for (let offset = 0; offset < rounded.length; offset += 2) {
    const next = (offset + 2) % rounded.length;
    edges.push(rounded[offset], rounded[offset + 1], rounded[next], rounded[next + 1]);
  }
  return edges;
}
