// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type RiverReach = readonly [sourceCell: number, targetCell: number, length: number];

export const CATCHMENT_GRID = {
  width: 7,
  height: 7,
  affine: [3, 0, 0, 0, -4, 0] as const,
  pixelInterpretation: 'area' as const
};
export const CATCHMENT_CELL_COUNT = CATCHMENT_GRID.width * CATCHMENT_GRID.height;

/** NetworkX 3.7 output from the three hand-defined profiles below and their 3 × 4 cell steps. */
export const NETWORKX_CATCHMENT = {
  weightedReaches: [
    [9, 24, 9],
    [18, 24, 5],
    [24, 39, 11]
  ],
  adjacency: [
    [9, [24]],
    [18, [24]],
    [24, [39]],
    [39, []]
  ],
  distances: [
    [
      9,
      [
        [9, 0],
        [24, 9],
        [39, 20]
      ]
    ],
    [
      18,
      [
        [18, 0],
        [24, 5],
        [39, 16]
      ]
    ],
    [39, [[39, 0]]]
  ]
} as const;

/**
 * Original, interior D8 channels. The profile cell sequences are [9, 16, 24], [18, 24] and
 * [24, 31, 38, 39]. Cardinal steps have length 3 or 4 and diagonal steps have length 5.
 */
export function createCatchment() {
  const directions = new Uint32Array(CATCHMENT_CELL_COUNT);
  const streams = new Uint32Array(CATCHMENT_CELL_COUNT);
  for (const [cell, direction] of [
    [9, 4],
    [16, 2],
    [18, 8],
    [24, 4],
    [31, 4],
    [38, 1],
    [39, 0]
  ]) {
    directions[cell] = direction;
    streams[cell] = 1;
  }
  return {directions, streams};
}

/** CPU profile oracle for the original acyclic fixture. Paths stop at junctions or the outlet. */
export function extractCatchmentReaches(
  directions: Uint32Array,
  streams: Uint32Array
): RiverReach[] {
  const {width, height, affine} = CATCHMENT_GRID;
  const receivers = new Map<number, number>();
  const donorCounts = new Map<number, number>();
  const steps = new Map([
    [1, [1, 0]],
    [2, [1, 1]],
    [4, [0, 1]],
    [8, [-1, 1]],
    [16, [-1, 0]],
    [32, [-1, -1]],
    [64, [0, -1]],
    [128, [1, -1]]
  ]);
  for (const [cell, direction] of directions.entries()) {
    const step = steps.get(direction);
    if (!streams[cell] || !step) continue;
    const receiverColumn = (cell % width) + step[0];
    const receiverRow = Math.floor(cell / width) + step[1];
    if (receiverColumn < 0 || receiverColumn >= width || receiverRow < 0 || receiverRow >= height)
      continue;
    const receiver = receiverRow * width + receiverColumn;
    if (!streams[receiver]) continue;
    receivers.set(cell, receiver);
    donorCounts.set(receiver, (donorCounts.get(receiver) ?? 0) + 1);
  }
  const reaches: RiverReach[] = [];
  for (const start of receivers.keys()) {
    if (donorCounts.get(start) === 1) continue;
    let length = 0;
    let previous = start;
    let receiver = receivers.get(previous);
    while (receiver !== undefined) {
      const columns = (receiver % width) - (previous % width);
      const rows = Math.floor(receiver / width) - Math.floor(previous / width);
      length += Math.hypot(columns * affine[0], rows * affine[4]);
      previous = receiver;
      if (donorCounts.get(previous) !== 1) break;
      receiver = receivers.get(previous);
    }
    reaches.push([start, previous, length]);
  }
  return reaches;
}

/** Assemble CSR by walking source-cell adjacency lists, with the input row as the edge key. */
export function computeReferenceCSR(
  reaches: readonly RiverReach[],
  options: {cellCount: number; reachCount: number; nodeCapacity: number; edgeCapacity: number}
) {
  const adjacency = new Map<number, {cell: number; length: number; reachId: number}[]>();
  const liveInput = reaches.slice(0, options.reachCount);
  let invalidCount = 0;
  for (const [reachId, [sourceCell, targetCell, length]] of liveInput.entries()) {
    if (
      Math.min(sourceCell, targetCell) < 0 ||
      Math.max(sourceCell, targetCell) >= options.cellCount ||
      !Number.isFinite(length) ||
      length < 0
    ) {
      invalidCount++;
      continue;
    }
    if (!adjacency.has(sourceCell)) adjacency.set(sourceCell, []);
    if (!adjacency.has(targetCell)) adjacency.set(targetCell, []);
    adjacency.get(sourceCell)!.push({cell: targetCell, length, reachId});
  }

  const cellIds = [...adjacency.keys()]
    .sort((first, second) => first - second)
    .slice(0, options.nodeCapacity);
  const offsets = [0];
  const neighbors: number[] = [];
  const weights: number[] = [];
  const reachIds: number[] = [];
  let requiredCount = 0;
  for (const cell of cellIds) {
    for (const edge of adjacency.get(cell)!) {
      const neighbor = cellIds.indexOf(edge.cell);
      if (neighbor < 0) continue;
      requiredCount++;
      if (reachIds.length >= options.edgeCapacity) continue;
      neighbors.push(neighbor);
      weights.push(edge.length);
      reachIds.push(edge.reachId);
    }
    offsets.push(reachIds.length);
  }
  while (offsets.length <= options.nodeCapacity) offsets.push(reachIds.length);
  return {
    cellIds,
    offsets,
    neighbors,
    weights,
    reachIds,
    invalidCount,
    requiredNodeCount: adjacency.size,
    requiredCount
  };
}

/** Independent weighted downstream distances on the fixture's directed endpoint graph. */
export function getDownstreamDistances(reaches: readonly RiverReach[], startCell: number) {
  const adjacency = new Map<number, [number, number][]>();
  for (const [source, destination, length] of reaches) {
    const edges = adjacency.get(source) ?? [];
    edges.push([destination, length]);
    adjacency.set(source, edges);
  }
  const distances = new Map([[startCell, 0]]);
  const pending = new Set([startCell]);
  while (pending.size) {
    const cell = [...pending].reduce((nearest, item) =>
      distances.get(item)! < distances.get(nearest)! ? item : nearest
    );
    pending.delete(cell);
    for (const [destination, length] of adjacency.get(cell) ?? []) {
      const cost = distances.get(cell)! + length;
      if (cost >= (distances.get(destination) ?? Infinity)) continue;
      distances.set(destination, cost);
      pending.add(destination);
    }
  }
  return distances;
}
