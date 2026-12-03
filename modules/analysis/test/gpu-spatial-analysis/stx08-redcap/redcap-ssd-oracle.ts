// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPURedcapSSDConstraint,
  GPURedcapSSDLinkage
} from '../../../src/gpu-spatial-analysis/redcap-regions/ssd-regions/index';
import type {CPUWeights} from '../catchment-accessibility/rig';

type Edge = readonly [number, number];

export function makeContiguity(rowCount: number, edges: readonly Edge[]): CPUWeights {
  const neighborsByRow: number[][] = Array.from({length: rowCount}, () => []);
  for (const [left, right] of edges) {
    neighborsByRow[left].push(right);
    neighborsByRow[right].push(left);
  }
  const neighbors = neighborsByRow.flatMap(row => row.sort((left, right) => left - right));
  const offsets = [0];
  for (const row of neighborsByRow) offsets.push(offsets[offsets.length - 1] + row.length);
  return {offsets, neighbors, weights: neighbors.map(() => 1)};
}

function centroid(rows: number[], values: readonly (readonly number[])[]): number[] {
  return values[0].map(
    (_, column) => rows.reduce((sum, row) => sum + values[row][column], 0) / rows.length
  );
}

function squaredDistance(left: readonly number[], right: readonly number[]) {
  return left.reduce((total, value, column) => total + (value - right[column]) ** 2, 0);
}

/** Literal connected cluster sets and exhaustive edge-removal components in binary64. */
export function referenceRedcapSSD(
  values: readonly (readonly number[])[],
  adjacency: readonly Edge[],
  linkage: GPURedcapSSDLinkage,
  constraint: GPURedcapSSDConstraint,
  regionCount: number,
  minimumRegionSize = 1
) {
  const clusters = values.map((_, row) => [row]);
  const forest: Edge[] = [];
  while (clusters.length > 1) {
    let chosen: {left: number; right: number; bridge: Edge; distance: number} | undefined;
    for (const [left, leftRows] of clusters.entries()) {
      for (let right = left + 1; right < clusters.length; right++) {
        const rightRows = clusters[right];
        const bridges = adjacency
          .filter(
            ([first, second]) =>
              (leftRows.includes(first) && rightRows.includes(second)) ||
              (rightRows.includes(first) && leftRows.includes(second))
          )
          .map(([first, second]) => [Math.min(first, second), Math.max(first, second)] as const);
        if (!bridges.length) continue;
        const bridgeCost = ([first, second]: Edge) =>
          squaredDistance(values[first], values[second]);
        const bridgeDirection = constraint === 'first-order' && linkage === 'complete' ? -1 : 1;
        bridges.sort(
          (first, second) =>
            bridgeDirection * (bridgeCost(first) - bridgeCost(second)) ||
            first[0] - second[0] ||
            first[1] - second[1]
        );
        const pairs =
          constraint === 'first-order'
            ? bridges
            : leftRows.flatMap(first => rightRows.map(second => [first, second] as const));
        const distances = pairs.map(pair => Math.sqrt(bridgeCost(pair)));
        const distance = {
          single: () => Math.min(...distances),
          average: () => distances.reduce((sum, value) => sum + value, 0) / distances.length,
          complete: () => Math.max(...distances),
          ward: () =>
            (squaredDistance(centroid(leftRows, values), centroid(rightRows, values)) *
              leftRows.length *
              rightRows.length) /
            (leftRows.length + rightRows.length)
        }[linkage]();
        if (!chosen || distance < chosen.distance) {
          chosen = {left, right, bridge: bridges[0], distance};
        }
      }
    }
    if (!chosen) break;
    forest.push(chosen.bridge);
    clusters[chosen.left].push(...clusters[chosen.right]);
    clusters.splice(chosen.right, 1);
  }

  let best: {labels: number[]; objective: number} | undefined;
  for (let cut = 0; cut < 2 ** forest.length; cut++) {
    const connected = makeContiguity(
      values.length,
      forest.filter((_, edge) => !(cut & (1 << edge)))
    );
    const labels = values.map(() => -1);
    const components: number[][] = [];
    for (let start = 0; start < values.length; start++) {
      if (labels[start] !== -1) continue;
      const members = [start];
      labels[start] = start;
      for (const member of members) {
        for (const neighbor of connected.neighbors.slice(
          connected.offsets[member],
          connected.offsets[member + 1]
        )) {
          if (labels[neighbor] !== -1) continue;
          labels[neighbor] = start;
          members.push(neighbor);
        }
      }
      components.push(members);
    }
    if (
      components.length !== regionCount ||
      components.some(members => members.length < minimumRegionSize)
    )
      continue;
    let objective = 0;
    for (const members of components) {
      const center = centroid(members, values);
      for (const row of members) objective += squaredDistance(values[row], center);
    }
    if (!best || objective < best.objective) best = {labels, objective};
  }
  return {forest, best};
}

export const SIX_ROW_PATH: readonly Edge[] = [
  [0, 1],
  [1, 2],
  [2, 3],
  [3, 4],
  [4, 5]
];
export const FOUR_ROW_CYCLE: readonly Edge[] = [
  [0, 1],
  [0, 2],
  [1, 3],
  [2, 3]
];
export const WARD_SELECTION_VALUES = [
  [0, 0],
  [2, 0],
  [3.9, 0],
  [2, 3.1]
];
export const COMPLETE_BRIDGE_VALUES = [[0], [1], [4], [-10]];
export const COMPLETE_BRIDGE_EDGES: readonly Edge[] = [
  [0, 1],
  [0, 2],
  [1, 2],
  [0, 3]
];
export const PATH_WITH_ISLAND: readonly Edge[] = [
  [0, 1],
  [1, 2]
];
