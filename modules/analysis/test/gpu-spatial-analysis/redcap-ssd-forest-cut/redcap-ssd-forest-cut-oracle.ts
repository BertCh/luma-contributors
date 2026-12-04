// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type Edge = readonly [number, number];

/** Constructs the preorder port from the explicit edges of a small test forest. */
export function makeForestFixture(rowCount: number, edges: readonly Edge[], firstRoot = 0) {
  const adjacency: {neighbor: number; edge: number}[][] = Array.from({length: rowCount}, () => []);
  for (const [index, [first, second]] of edges.entries()) {
    adjacency[first].push({neighbor: second, edge: index});
    adjacency[second].push({neighbor: first, edge: index});
  }
  const rowOrder: number[] = [];
  const parentPositions: number[] = [];
  const subtreeEnds: number[] = [];
  const orderedEdges: number[] = [];
  const visited = new Set<number>();
  function visit(row: number, parentPosition: number, incoming: number) {
    visited.add(row);
    if (incoming >= 0) orderedEdges.push(incoming);
    const position = rowOrder.length;
    rowOrder.push(row);
    parentPositions.push(parentPosition);
    for (const {neighbor, edge} of adjacency[row]) {
      if (!visited.has(neighbor)) visit(neighbor, position, edge);
    }
    subtreeEnds[position] = rowOrder.length;
  }
  for (const row of [firstRoot, ...adjacency.keys()]) {
    if (!visited.has(row)) visit(row, rowOrder.length, -1);
  }
  return {rowOrder, parentPositions, subtreeEnds, orderedEdges};
}

/** Exhaustive binary64 zero/one-edge enumeration with fresh graph traversal and residual SSD. */
export function enumerateForestCuts(
  values: readonly (readonly number[])[],
  edges: readonly Edge[],
  orderedEdges: readonly number[],
  regionCount: number,
  minimumRegionSize: number
) {
  function traverse(cut: number) {
    const adjacency: number[][] = Array.from({length: values.length}, () => []);
    for (const [index, [first, second]] of edges.entries()) {
      if (index === cut) continue;
      adjacency[first].push(second);
      adjacency[second].push(first);
    }
    const labels = values.map(() => -1);
    const regions: number[][] = [];
    for (const [row, label] of labels.entries()) {
      if (label >= 0) continue;
      const region = [row];
      labels[row] = row;
      for (const member of region) {
        for (const neighbor of adjacency[member]) {
          if (labels[neighbor] >= 0) continue;
          labels[neighbor] = row;
          region.push(neighbor);
        }
      }
      regions.push(region);
    }
    return {labels, regions};
  }

  function residualSum(region: number[]) {
    let objective = 0;
    for (const [column] of values[0].entries()) {
      const origin = values[region[0]][column];
      const mean =
        region.reduce((sum, row) => sum + (values[row][column] - origin), 0) / region.length;
      for (const row of region) objective += (values[row][column] - origin - mean) ** 2;
    }
    return objective;
  }

  const original = traverse(-1);
  if (original.regions.some(region => region.length < minimumRegionSize)) return undefined;
  if (original.regions.length === regionCount) {
    return {
      cut: -1,
      labels: original.labels,
      objective: original.regions.reduce((sum, region) => sum + residualSum(region), 0)
    };
  }
  if (original.regions.length + 1 !== regionCount) return undefined;

  const originalResiduals = new Map(
    original.regions.map(region => [region[0], residualSum(region)])
  );
  let best:
    | {
        cut: number;
        component: number;
        improvement: number;
        localObjective: number;
        partition: ReturnType<typeof traverse>;
      }
    | undefined;
  for (const cut of orderedEdges) {
    const partition = traverse(cut);
    if (partition.regions.some(region => region.length < minimumRegionSize)) continue;
    const component = original.labels[edges[cut][0]];
    let localObjective = 0;
    for (const region of partition.regions) {
      if (original.labels[region[0]] === component) localObjective += residualSum(region);
    }
    const improvement = originalResiduals.get(component)! - localObjective;
    if (
      !best ||
      (component === best.component
        ? localObjective < best.localObjective
        : improvement > best.improvement)
    ) {
      best = {cut, component, improvement, localObjective, partition};
    }
  }
  if (best) {
    let objective = best.localObjective;
    for (const [component, residual] of originalResiduals) {
      if (component !== best.component) {
        objective += residual;
      }
    }
    return {cut: best.cut, labels: best.partition.labels, objective};
  }
  return undefined;
}

export function makePathEdges(first: number, last: number): Edge[] {
  return Array.from(
    {length: last - first},
    (_, offset): Edge => [first + offset, first + offset + 1]
  );
}

export const TIE_EDGES = [
  [3, 2],
  [3, 1],
  [3, 0]
] as const;
export const ISLAND_EDGES = [...makePathEdges(0, 3), [4, 5] as const];
export const BRANCHED_EDGES = [
  [0, 1] as const,
  ...makePathEdges(1, 18),
  [0, 19] as const,
  ...makePathEdges(19, 64),
  [0, 65] as const,
  ...makePathEdges(65, 66),
  [67, 68] as const
];
