// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

const MISSING_CELL = 0xffffffff;
export const MAXIMUM_FINITE_FLOAT32 = (2 - 2 ** -23) * 2 ** 127;

type PersistencePair = {
  birthCell: number;
  deathCell: number;
  birthValue: number;
  deathValue: number;
};

export type PersistenceOracleInput = {
  width: number;
  height: number;
  values: Float32Array;
  validity?: Uint32Array;
  filtration?: 'sublevel' | 'superlevel';
  connectivity?: 4 | 8;
  threshold?: number;
  capacity: number;
};

/** Vertex-at-a-time elder rule with union-find. Each activation merges all distinct earlier roots. */
export function computePersistenceOracle(input: PersistenceOracleInput) {
  const {
    width,
    height,
    values,
    validity,
    capacity,
    filtration = 'sublevel',
    connectivity = 4
  } = input;
  const threshold = Math.fround(input.threshold ?? 0);
  const parent = new Uint32Array(values.length).fill(MISSING_CELL);
  const labels = new Uint32Array(values.length).fill(MISSING_CELL);
  const pairs: PersistencePair[] = [];
  const complete = Number.isFinite(threshold) && threshold >= 0;
  const cellValue = (cell: number) => (values[cell] === 0 ? 0 : values[cell]);
  const compareCells = (first: number, second: number) =>
    (cellValue(first) - cellValue(second)) * (filtration === 'sublevel' ? 1 : -1) || first - second;

  function findRoot(cell: number): number {
    while (parent[cell] !== cell) {
      parent[cell] = parent[parent[cell]];
      cell = parent[cell];
    }
    return cell;
  }

  if (complete) {
    const order = Array.from(values.keys())
      .filter(cell => Number.isFinite(values[cell]) && (validity?.[cell] ?? 1) !== 0)
      .sort(compareCells);
    for (const cell of order) {
      const column = cell % width;
      const row = Math.floor(cell / width);
      const roots = new Set<number>();
      for (let rowOffset = -1; rowOffset <= 1; rowOffset++) {
        for (let columnOffset = -1; columnOffset <= 1; columnOffset++) {
          if (
            (rowOffset === 0 && columnOffset === 0) ||
            (connectivity === 4 && rowOffset !== 0 && columnOffset !== 0)
          )
            continue;
          const neighborColumn = column + columnOffset;
          const neighborRow = row + rowOffset;
          if (
            neighborColumn < 0 ||
            neighborColumn >= width ||
            neighborRow < 0 ||
            neighborRow >= height
          )
            continue;
          const neighbor = neighborRow * width + neighborColumn;
          if (parent[neighbor] !== MISSING_CELL) roots.add(findRoot(neighbor));
        }
      }
      const [elder = cell, ...losers] = [...roots].sort(compareCells);
      parent[cell] = elder;
      for (const loser of losers) {
        parent[loser] = elder;
        const birthValue = cellValue(loser);
        const deathValue = cellValue(cell);
        // Float64 has ample range even when the endpoints span the entire float32 domain.
        const persistence = Math.abs(deathValue - birthValue);
        if (persistence > MAXIMUM_FINITE_FLOAT32 || Math.fround(persistence) >= threshold) {
          pairs.push({birthCell: loser, deathCell: cell, birthValue, deathValue});
        }
      }
    }
    for (const cell of order) {
      if (parent[cell] === cell) {
        pairs.push({
          birthCell: cell,
          deathCell: MISSING_CELL,
          birthValue: cellValue(cell),
          deathValue: filtration === 'sublevel' ? Infinity : -Infinity
        });
      }
    }

    // Independent serial Kruskal pass. Keep each selected adjacency unless it would join
    // two retained seeds. The GPU uses parallel Boruvka contraction for the same edge order.
    const markers = new Uint32Array(values.length).fill(MISSING_CELL);
    const ranks = new Uint32Array(values.length).fill(MISSING_CELL);
    for (const [rank, cell] of order.entries()) {
      parent[cell] = cell;
      ranks[cell] = rank;
    }
    for (const {birthCell} of pairs) markers[birthCell] = birthCell;
    const edges: {first: number; second: number; rank: number}[] = [];
    const directions =
      connectivity === 8
        ? [
            [1, 0],
            [-1, 1],
            [0, 1],
            [1, 1]
          ]
        : [
            [1, 0],
            [0, 1]
          ];
    for (let first = 0; first < values.length; first++) {
      if (ranks[first] === MISSING_CELL) continue;
      for (const [columnOffset, rowOffset] of directions) {
        const column = (first % width) + columnOffset;
        const row = Math.floor(first / width) + rowOffset;
        if (column < 0 || column >= width || row >= height) continue;
        const second = row * width + column;
        if (ranks[second] !== MISSING_CELL) {
          edges.push({first, second, rank: Math.max(ranks[first], ranks[second])});
        }
      }
    }
    // Preserve canonical edge order among ties.
    edges.sort((first, second) => first.rank - second.rank);
    for (const edge of edges) {
      const first = findRoot(edge.first);
      const second = findRoot(edge.second);
      if (first === second || (markers[first] !== MISSING_CELL && markers[second] !== MISSING_CELL))
        continue;
      parent[second] = first;
      if (markers[second] !== MISSING_CELL) markers[first] = markers[second];
    }
    for (const cell of order) labels[cell] = markers[findRoot(cell)];
  }

  pairs.sort((first, second) => first.birthCell - second.birthCell);
  const requiredCount = pairs.length;
  const overflow = Number(requiredCount > capacity);
  return {
    pairs: pairs.slice(0, capacity),
    labels: Array.from(labels),
    status: {
      count: Math.min(requiredCount, capacity),
      requiredCount,
      overflow,
      complete: Number(complete && !overflow)
    }
  };
}

/** Flood in label space from the reported births and return any labeled cell that cannot reach its birth. */
export function getDisconnectedLabelCells(
  labels: readonly number[],
  width: number,
  height: number,
  connectivity = 4
): number[] {
  const reached = new Uint8Array(labels.length);
  for (let birth = 0; birth < labels.length; birth++) {
    if (labels[birth] !== birth) continue;
    const queue = [birth];
    reached[birth] = 1;
    for (let position = 0; position < queue.length; position++) {
      const cell = queue[position];
      for (
        let neighborRow = Math.max(0, Math.floor(cell / width) - 1);
        neighborRow <= Math.min(height - 1, Math.floor(cell / width) + 1);
        neighborRow++
      ) {
        for (
          let neighborColumn = Math.max(0, (cell % width) - 1);
          neighborColumn <= Math.min(width - 1, (cell % width) + 1);
          neighborColumn++
        ) {
          if (
            connectivity === 4 &&
            neighborColumn !== cell % width &&
            neighborRow !== Math.floor(cell / width)
          )
            continue;
          const neighbor = neighborRow * width + neighborColumn;
          if (labels[neighbor] === birth && reached[neighbor] === 0) {
            reached[neighbor] = 1;
            queue.push(neighbor);
          }
        }
      }
    }
  }
  return labels.flatMap((label, cell) =>
    label !== MISSING_CELL && reached[cell] === 0 ? [cell] : []
  );
}
