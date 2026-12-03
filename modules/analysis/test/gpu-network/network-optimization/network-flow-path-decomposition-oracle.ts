// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const MISSING_EDGE = 0xffffffff;
export const MERGE_EDGES = Uint32Array.of(2, 3, 0, 1, 1, 3, 0, 2, 3, 4, 0, 4, 0, 4);
export const MERGE_FLOW = Uint32Array.of(2, 5, 5, 2, 7, 0, 0);
export const CYCLIC_EDGES = Uint32Array.of(0, 1, 1, 2, 2, 3, 3, 0, 2, 1, 0, 3);
export const CYCLIC_FLOW = Uint32Array.of(5, 6, 5, 3, 1, 0);
export const LAYERED_EDGES = Uint32Array.of(0, 1, 0, 2, 1, 3, 1, 4, 2, 3, 3, 5, 4, 5);
export const LAYERED_FLOW = Uint32Array.of(5, 3, 2, 3, 3, 5, 3);

/**
 * Exhaustively enumerate simple paths on small fixtures. At equal lengths, compare edge rows
 * from sink to source. This gives the order induced by taking the lowest incoming row at each
 * hop, without implementing either a FIFO or a parallel frontier search.
 */
export function enumerateFlowPaths({
  nodeCount,
  edges,
  flow,
  source,
  sink,
  value,
  pathCapacity,
  maximumIterations,
  maximumSearchDepth,
  solverValid = true,
  solverComplete = true
}: {
  nodeCount: number;
  edges: Uint32Array;
  flow: Uint32Array;
  source: number;
  sink: number;
  value: number;
  pathCapacity: number;
  maximumIterations: number;
  maximumSearchDepth: number;
  solverValid?: boolean;
  solverComplete?: boolean;
}) {
  const residual = flow.slice();
  const stride = nodeCount - 1;
  const pathEdges = new Uint32Array(pathCapacity * stride).fill(MISSING_EDGE);
  const pathLengths = new Uint32Array(pathCapacity);
  const pathVolumes = new Uint32Array(pathCapacity);
  let extracted = 0;
  let remainingValue = value;
  let valid = solverValid;
  while (valid && remainingValue > 0 && extracted < maximumIterations) {
    const candidates: number[][] = [];
    const minimumHop = new Array<number>(nodeCount).fill(Infinity);
    const visit = (origin: number, path: number[], visited: Set<number>) => {
      minimumHop[origin] = Math.min(minimumHop[origin], path.length);
      if (origin === sink) {
        candidates.push(path);
        return;
      }
      if (path.length === maximumSearchDepth) return;
      for (let edge = 0; edge < residual.length; edge++) {
        const destination = edges[2 * edge + 1];
        if (!residual[edge] || edges[2 * edge] !== origin || visited.has(destination)) continue;
        visit(destination, [...path, edge], new Set([...visited, destination]));
      }
    };
    visit(source, [], new Set([source]));
    candidates.sort((left, right) => {
      if (left.length !== right.length) return left.length - right.length;
      for (let slot = left.length - 1; slot >= 0; slot--) {
        if (left[slot] !== right[slot]) return left[slot] - right[slot];
      }
      return 0;
    });
    const path = candidates[0];
    if (!path) {
      valid = minimumHop.includes(maximumSearchDepth);
      break;
    }
    const volume = Math.min(remainingValue, ...path.map(edge => residual[edge]));
    for (const edge of path) residual[edge] -= volume;
    if (extracted < pathCapacity) {
      pathEdges.set(path, extracted * stride);
      pathLengths[extracted] = path.length;
      pathVolumes[extracted] = volume;
    }
    remainingValue -= volume;
    extracted++;
  }
  const complete = solverComplete && remainingValue === 0;
  return {
    pathEdges,
    pathLengths,
    pathVolumes,
    pathCount: Uint32Array.of(Math.min(pathCapacity, extracted)),
    pathRequired: Uint32Array.of(extracted),
    pathIterations: Uint32Array.of(extracted),
    pathOverflow: Uint32Array.of(Number(extracted > pathCapacity)),
    pathInvalid: Uint32Array.of(Number(!valid)),
    pathConverged: Uint32Array.of(Number(valid && complete)),
    pathLimited: Uint32Array.of(Number(valid && !complete))
  };
}

export function reconstructFlowFromPaths(
  edgeCount: number,
  edgeRows: Uint32Array,
  lengths: Uint32Array,
  volumes: Uint32Array,
  stride: number
): Uint32Array {
  const flow = new Uint32Array(edgeCount);
  for (let row = 0; row < lengths.length; row++) {
    for (let slot = 0; slot < lengths[row]; slot++) {
      flow[edgeRows[row * stride + slot]] += volumes[row];
    }
  }
  return flow;
}

export const PATH_NAMES = {
  edgeRows: 'pathEdges',
  lengths: 'pathLengths',
  volumes: 'pathVolumes',
  status: {
    count: 'pathCount',
    requiredCount: 'pathRequired',
    iterationCount: 'pathIterations',
    overflow: 'pathOverflow',
    invalidCount: 'pathInvalid',
    converged: 'pathConverged',
    iterationLimitReached: 'pathLimited'
  }
} as const;
