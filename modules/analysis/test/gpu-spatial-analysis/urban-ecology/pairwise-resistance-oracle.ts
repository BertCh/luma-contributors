// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const RESISTANCE_NETWORK = {
  vertexCount: 6,
  edges: Uint32Array.of(0, 1, 2, 1, 0, 2, 2, 0, 1, 1, 2, 3, 3, 4),
  conductances: Float32Array.of(1, 1, 0.25, 0.25, 7, 0, 2)
};

export const FOCAL_NODES = Uint32Array.of(2, 4, 0, 3, 1);

export const SINK_RESIDUAL_NETWORK = {
  vertexCount: 4,
  edges: Uint32Array.of(0, 1, 0, 2, 0, 3),
  conductances: Float32Array.of(10, 1, 1),
  source: 0,
  sink: 1,
  tolerance: 0.125,
  maximumIterations: 2
};

type Network = {vertexCount: number; edges: Uint32Array; conductances: Float32Array};

/** A small dense grounded Laplacian, solved by elimination with no iteration or preconditioner. */
export function solveDenseResistanceReference(network: Network, source: number, sink: number) {
  const {vertexCount, edges, conductances} = network;
  const matrix = Array.from({length: vertexCount}, () => new Array<number>(vertexCount).fill(0));
  for (let edge = 0; edge < conductances.length; edge++) {
    const first = edges[2 * edge];
    const second = edges[2 * edge + 1];
    const conductance = conductances[edge];
    if (first === second) continue;
    matrix[first][first] += conductance;
    matrix[second][second] += conductance;
    matrix[first][second] -= conductance;
    matrix[second][first] -= conductance;
  }

  const component = new Set([sink]);
  const queue = [sink];
  for (let row = 0; row < queue.length; row++) {
    matrix[queue[row]].forEach((coefficient, column) => {
      if (coefficient < 0 && !component.has(column)) {
        component.add(column);
        queue.push(column);
      }
    });
  }
  const potentials = new Array<number>(vertexCount).fill(NaN);
  const currents = new Array<number>(conductances.length).fill(NaN);
  if (!component.has(source)) return {potentials, currents, resistance: NaN};

  const unknowns = queue.slice(1);
  const size = unknowns.length;
  const rows = unknowns.map(vertex => [
    ...unknowns.map(other => matrix[vertex][other]),
    Number(vertex === source)
  ]);
  // Each leading principal block of this grounded connected Laplacian is positive definite.
  for (let pivot = 0; pivot < size; pivot++) {
    for (let row = pivot + 1; row < size; row++) {
      const ratio = rows[row][pivot] / rows[pivot][pivot];
      for (let column = pivot + 1; column <= size; column++) {
        rows[row][column] -= ratio * rows[pivot][column];
      }
    }
  }
  potentials[sink] = 0;
  for (let row = size - 1; row >= 0; row--) {
    let balance = rows[row][size];
    for (let column = row + 1; column < size; column++) {
      balance -= rows[row][column] * potentials[unknowns[column]];
    }
    potentials[unknowns[row]] = balance / rows[row][row];
  }
  for (let edge = 0; edge < conductances.length; edge++) {
    const first = edges[2 * edge];
    const second = edges[2 * edge + 1];
    currents[edge] =
      conductances[edge] === 0 ? 0 : conductances[edge] * (potentials[first] - potentials[second]);
  }
  return {potentials, currents, resistance: potentials[source]};
}
