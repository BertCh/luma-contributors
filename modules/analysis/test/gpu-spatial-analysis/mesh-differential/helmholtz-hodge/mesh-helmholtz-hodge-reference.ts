// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  assembleMeshReference,
  type TriangleMesh,
  type Triple
} from '../mesh-differential-reference';

export function measureMeshHodgeResidual(mesh: TriangleMesh, vectors: readonly Triple[]) {
  const {faces} = assembleMeshReference(mesh);
  const adjoint = Array<number>(mesh.positions.length).fill(0);
  for (const [triangle, face] of faces.entries()) {
    if (!face) throw new Error('Oracle requires valid triangles');
    const vector = vectors[triangle];
    for (const [corner, vertex] of face.vertices.entries()) {
      const basis = face.basis[corner];
      const dot = basis[0] * vector[0] + basis[1] * vector[1] + basis[2] * vector[2];
      adjoint[vertex] += face.area * dot;
    }
  }
  return {
    adjoint,
    squaredNorm: adjoint.reduce((sum, component) => sum + component ** 2, 0)
  };
}

/** Float64, partial-pivot Gaussian elimination of a dense system with gauge multipliers. */
function solveDenseWithConstraints(matrix: number[][], rightHandSide: number[]): number[] {
  const size = rightHandSide.length;
  const augmented = matrix.map((row, index) => [...row, rightHandSide[index]]);
  for (let column = 0; column < size; column++) {
    let pivotRow = column;
    for (let row = column + 1; row < size; row++) {
      if (Math.abs(augmented[row][column]) > Math.abs(augmented[pivotRow][column])) {
        pivotRow = row;
      }
    }
    [augmented[column], augmented[pivotRow]] = [augmented[pivotRow], augmented[column]];
    const pivot = augmented[column][column];
    if (!pivot) throw new Error('Oracle system is singular');
    for (let word = column; word <= size; word++) augmented[column][word] /= pivot;
    for (let row = 0; row < size; row++) {
      if (row === column) continue;
      const multiplier = augmented[row][column];
      for (let word = column; word <= size; word++) {
        augmented[row][word] -= multiplier * augmented[column][word];
      }
    }
  }
  return augmented.map(row => row[size]);
}

/** Uses opposite-angle cotangents and the Gram basis from the independent mesh oracle. */
export function computeMeshHodgeReference(mesh: TriangleMesh, vectors: readonly Triple[]) {
  const {stiffness, columns, faces} = assembleMeshReference(mesh);
  const vertexCount = mesh.positions.length;
  const visited = new Set<number>();
  const roots: number[] = [];
  for (let vertex = 0; vertex < vertexCount; vertex++) {
    if (visited.has(vertex)) continue;
    roots.push(vertex);
    visited.add(vertex);
    const pending = [vertex];
    while (pending.length) {
      for (const neighbor of columns[pending.pop()!]) {
        if (!visited.has(neighbor)) {
          visited.add(neighbor);
          pending.push(neighbor);
        }
      }
    }
  }
  // Solve [K C; C^T 0][potential; multiplier] = [G^T A X; 0].
  // C selects one root per component, including zero-mass singleton components.
  const size = vertexCount + roots.length;
  const matrix = [
    ...stiffness.map(row => [...row, ...Array<number>(roots.length).fill(0)]),
    ...roots.map(() => Array<number>(size).fill(0))
  ];
  for (const [constraint, root] of roots.entries()) {
    matrix[root][vertexCount + constraint] = 1;
    matrix[vertexCount + constraint][root] = 1;
  }
  const {adjoint} = measureMeshHodgeResidual(mesh, vectors);
  const potential = solveDenseWithConstraints(matrix, [...adjoint, ...roots.map(() => 0)]).slice(
    0,
    vertexCount
  );
  const gradient = faces.map((face): Triple => {
    if (!face) throw new Error('Oracle requires valid triangles');
    const [first, second, third] = face.vertices;
    const [firstBasis, secondBasis, thirdBasis] = face.basis;
    const component = (axis: number) =>
      firstBasis[axis] * potential[first] +
      secondBasis[axis] * potential[second] +
      thirdBasis[axis] * potential[third];
    return [component(0), component(1), component(2)];
  });
  const residual = vectors.map(
    ([first, second, third], index): Triple => [
      first - gradient[index][0],
      second - gradient[index][1],
      third - gradient[index][2]
    ]
  );
  return {
    potential,
    gradient,
    residual,
    residualSquared: measureMeshHodgeResidual(mesh, residual).squaredNorm
  };
}

export const DISCONNECTED_GRADIENT_MESH: TriangleMesh = {
  positions: [
    [0, 0, 0],
    [4, 0, 0],
    [2, 0, 0],
    [4, 0, 2],
    [0, 1, 0],
    [5, 0, 0],
    [9, 0, 0]
  ],
  triangles: [
    [2, 0, 4],
    [3, 5, 1]
  ]
};
export const DISCONNECTED_GRADIENT_FIELD: Triple[] = [
  [2, -3, 0],
  [-1, 0, 4]
];

export const CIRCULATION_MESH: TriangleMesh = {
  positions: [
    [0, 0, 0],
    [4, 0, 0],
    [4, 2, 0],
    [0, 2, 0],
    [1, 1, 0]
  ],
  triangles: [
    [0, 1, 4],
    [1, 2, 4],
    [3, 2, 4],
    [3, 0, 4]
  ]
};
// Rotated gradient of the piecewise-linear hat at (1, 1), with areas 2, 3, 2, 1.
// The stream function is constant on the boundary. Its rotated gradient has zero weak adjoint.
export const CIRCULATION_FIELD: Triple[] = [
  [-1, 0, 0],
  [0, -1 / 3, 0],
  [1, 0, 0],
  [0, 1, 0]
];
export const MIXED_FIELD = CIRCULATION_FIELD.map(
  ([first, second], index): Triple => [first + 2, second - 1, index - 2]
);

export const LIMITED_MESH: TriangleMesh = {
  positions: [
    [1, 0, 0],
    [0, 0, 0],
    [0, 1, 0]
  ],
  triangles: [[0, 1, 2]]
};
export const LIMITED_FIELD: Triple[] = [[2, -3, 0]];
