// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type Triple = readonly [number, number, number];
export type TriangleMesh = {positions: Triple[]; triangles: Triple[]};

function subtract(first: Triple, second: Triple): Triple {
  return [first[0] - second[0], first[1] - second[1], first[2] - second[2]];
}

function dot(first: Triple, second: Triple): number {
  return first[0] * second[0] + first[1] * second[1] + first[2] * second[2];
}

type ReferenceFace = {vertices: Triple; area: number; basis: readonly [Triple, Triple, Triple]};

/** Independent float64 reference. Stiffness uses opposite-angle dot products, and basis vectors
 * are obtained by solving the two-dimensional edge Gram system. */
export function assembleMeshReference(mesh: TriangleMesh) {
  const {positions, triangles} = mesh;
  const size = positions.length;
  const mass = Array<number>(size).fill(0);
  const stiffness = Array.from({length: size}, () => Array<number>(size).fill(0));
  const columns = Array.from({length: size}, (_, vertex) => new Set([vertex]));
  const faces = triangles.map((vertices): ReferenceFace | undefined => {
    const [first, second, third] = vertices.map(vertex => positions[vertex]);
    if (!first || !second || !third) return undefined;
    const edgeOne = subtract(second, first);
    const edgeTwo = subtract(third, first);
    const thirdEdge = subtract(third, second);
    const scale = Math.max(...[...edgeOne, ...edgeTwo, ...thirdEdge].map(Math.abs));
    if (!Number.isFinite(scale) || scale < 1e-8 || scale > 1e8) return undefined;
    const doubleArea = Math.hypot(
      edgeOne[1] * edgeTwo[2] - edgeOne[2] * edgeTwo[1],
      edgeOne[2] * edgeTwo[0] - edgeOne[0] * edgeTwo[2],
      edgeOne[0] * edgeTwo[1] - edgeOne[1] * edgeTwo[0]
    );
    if (doubleArea < 1e-6 * scale ** 2) return undefined;
    const firstSquared = dot(edgeOne, edgeOne);
    const secondSquared = dot(edgeTwo, edgeTwo);
    const mixed = dot(edgeOne, edgeTwo);
    const determinant = doubleArea ** 2;
    const area = doubleArea / 2;
    const basisOne: Triple = [
      (secondSquared * edgeOne[0] - mixed * edgeTwo[0]) / determinant,
      (secondSquared * edgeOne[1] - mixed * edgeTwo[1]) / determinant,
      (secondSquared * edgeOne[2] - mixed * edgeTwo[2]) / determinant
    ];
    const basisTwo: Triple = [
      (firstSquared * edgeTwo[0] - mixed * edgeOne[0]) / determinant,
      (firstSquared * edgeTwo[1] - mixed * edgeOne[1]) / determinant,
      (firstSquared * edgeTwo[2] - mixed * edgeOne[2]) / determinant
    ];

    for (const vertex of vertices) mass[vertex] += area / 3;
    for (let opposite = 0; opposite < 3; opposite++) {
      const center = vertices[opposite];
      const left = vertices[(opposite + 1) % 3];
      const right = vertices[(opposite + 2) % 3];
      const weight =
        dot(
          subtract(positions[left], positions[center]),
          subtract(positions[right], positions[center])
        ) /
        (2 * doubleArea);
      stiffness[left][left] += weight;
      stiffness[right][right] += weight;
      stiffness[left][right] -= weight;
      stiffness[right][left] -= weight;
      columns[left].add(right);
      columns[right].add(left);
    }
    const basisZero = subtract([-basisOne[0], -basisOne[1], -basisOne[2]], basisTwo);
    return {vertices, area, basis: [basisZero, basisOne, basisTwo]};
  });
  return {mass, stiffness, columns, faces};
}

function getFaceGradient(face: ReferenceFace, field: readonly number[]): Triple {
  const gradient = [0, 0, 0];
  for (let local = 0; local < 3; local++) {
    for (let component = 0; component < 3; component++) {
      gradient[component] += field[face.vertices[local]] * face.basis[local][component];
    }
  }
  return [gradient[0], gradient[1], gradient[2]];
}

function integrateField(
  faces: readonly (ReferenceFace | undefined)[],
  vectors: readonly Triple[],
  vertexCount: number
) {
  const load = Array<number>(vertexCount).fill(0);
  for (const [triangle, face] of faces.entries()) {
    if (!face) continue;
    for (let corner = 0; corner < 3; corner++) {
      load[face.vertices[corner]] += face.area * dot(face.basis[corner], vectors[triangle]);
    }
  }
  return load;
}

export function computeMeshFieldReference(
  mesh: TriangleMesh,
  values: readonly number[],
  vectors: readonly Triple[]
) {
  const {faces, mass} = assembleMeshReference(mesh);
  const gradients = faces.map(face => (face ? getFaceGradient(face, values) : [NaN, NaN, NaN]));
  const integrated = integrateField(faces, vectors, mesh.positions.length);
  const divergence = integrated.map((value, vertex) =>
    mass[vertex] > 0 ? -value / mass[vertex] : NaN
  );
  return {gradients, divergence};
}

/** Dense float64 Cholesky, chosen to be independent of the GPU's CSR Jacobi PCG. */
function solvePositiveDefinite(matrix: number[][], rightHandSide: number[]): number[] {
  const size = rightHandSide.length;
  const factor = Array.from({length: size}, (_, row) => Array<number>(row + 1).fill(0));
  for (let row = 0; row < size; row++) {
    for (let column = 0; column <= row; column++) {
      let value = matrix[row][column];
      for (let previous = 0; previous < column; previous++) {
        value -= factor[row][previous] * factor[column][previous];
      }
      if (row === column) {
        if (!(value > 0)) throw new Error('Reference matrix must be positive definite');
        factor[row][column] = Math.sqrt(value);
      } else {
        factor[row][column] = value / factor[column][column];
      }
    }
  }

  const solution = rightHandSide.slice();
  for (let row = 0; row < size; row++) {
    for (let column = 0; column < row; column++)
      solution[row] -= factor[row][column] * solution[column];
    solution[row] /= factor[row][row];
  }
  for (let row = size - 1; row >= 0; row--) {
    for (let column = row + 1; column < size; column++)
      solution[row] -= factor[column][row] * solution[column];
    solution[row] /= factor[row][row];
  }
  return solution;
}

export function computeHeatPotentialReference(
  mesh: TriangleMesh,
  source: number,
  timeStep: number
) {
  const {mass, stiffness, columns, faces} = assembleMeshReference(mesh);
  const size = mass.length;
  if (!(mass[source] > 0)) return Array<number>(size).fill(NaN);
  const reachable = new Set([source]);
  const queue = [source];
  for (let next = 0; next < queue.length; next++) {
    for (const neighbor of columns[queue[next]]) {
      if (!reachable.has(neighbor)) {
        reachable.add(neighbor);
        queue.push(neighbor);
      }
    }
  }
  const heatMatrix = stiffness.map((entries, row) =>
    entries.map((value, column) => {
      if (!reachable.has(row)) return Number(row === column);
      return timeStep * value + (row === column ? mass[row] : 0);
    })
  );
  const heat = solvePositiveDefinite(
    heatMatrix,
    mass.map((_, vertex) => Number(vertex === source))
  );
  const directions = faces.map((face): Triple => {
    if (!face) return [0, 0, 0];
    const gradient = getFaceGradient(face, heat);
    const magnitude = Math.hypot(...gradient);
    return magnitude === 0
      ? [0, 0, 0]
      : [-gradient[0] / magnitude, -gradient[1] / magnitude, -gradient[2] / magnitude];
  });
  const load = integrateField(faces, directions, size);
  const free = (vertex: number) => reachable.has(vertex) && vertex !== source;
  const poisson = stiffness.map((entries, row) =>
    entries.map((value, column) => (free(row) && free(column) ? value : Number(row === column)))
  );
  const potential = solvePositiveDefinite(
    poisson,
    load.map((value, vertex) => (free(vertex) ? value : 0))
  );
  return potential.map((value, vertex) => (reachable.has(vertex) ? value : NaN));
}

export function computeHeatDistanceReference(mesh: TriangleMesh, source: number, timeStep: number) {
  const potential = computeHeatPotentialReference(mesh, source, timeStep);
  const minimum = potential.reduce(
    (current, value) => (Number.isFinite(value) ? Math.min(current, value) : current),
    0
  );
  return potential.map(value => value - minimum);
}

export const OBTUSE_PATCH: TriangleMesh = {
  positions: [
    [0, 0, 0],
    [2, 0, 0],
    [0.5, 0.5, 0],
    [2, 1, 0]
  ],
  // The second triangle uses the opposite winding from the first.
  triangles: [
    [0, 1, 2],
    [2, 3, 1]
  ]
};

export const DISCONNECTED_PATCH: TriangleMesh = {
  positions: [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [4, 0, 0],
    [5, 0, 0],
    [4, 1, 0],
    [9, 0, 0]
  ],
  triangles: [
    [0, 1, 2],
    [3, 4, 5]
  ]
};

export const RIGHT_TRIANGLE: TriangleMesh = {
  positions: [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0]
  ],
  triangles: [[0, 1, 2]]
};

export const RIGHT_TRIANGLE_SQUARE: TriangleMesh = {
  positions: [...RIGHT_TRIANGLE.positions, [1, 1, 0]],
  triangles: [
    [0, 1, 2],
    [2, 1, 3]
  ]
};

export const ASYMMETRIC_TRIANGLE: TriangleMesh = {
  positions: [
    [0, 0, 0],
    [1, 0, 0],
    [-2, 1, 0]
  ],
  triangles: [[0, 1, 2]]
};

export function createThinTriangle(height: number): TriangleMesh {
  return {
    positions: [
      [0, 0, 0],
      [1, 0, 0],
      [0, height, 0]
    ],
    triangles: [[0, 1, 2]]
  };
}

export function createPlanarGrid(): TriangleMesh {
  const side = 7;
  const positions: Triple[] = [];
  const triangles: Triple[] = [];
  for (let row = 0; row < side; row++) {
    for (let column = 0; column < side; column++) {
      positions.push([column - 3, row - 3, 0]);
      if (row === side - 1 || column === side - 1) continue;
      const corner = row * side + column;
      if ((row + column) % 2 === 0) {
        triangles.push(
          [corner, corner + 1, corner + side + 1],
          [corner, corner + side + 1, corner + side]
        );
      } else {
        triangles.push(
          [corner, corner + 1, corner + side],
          [corner + 1, corner + side + 1, corner + side]
        );
      }
    }
  }
  return {positions, triangles};
}

export function createUnitSphereMesh(): TriangleMesh {
  const positions: Triple[] = [
    [0, 0, 1],
    [0, 0, -1],
    [1, 0, 0],
    [0, 1, 0],
    [-1, 0, 0],
    [0, -1, 0]
  ];
  let triangles: Triple[] = [
    [0, 2, 3],
    [0, 3, 4],
    [0, 4, 5],
    [0, 5, 2],
    [1, 3, 2],
    [1, 4, 3],
    [1, 5, 4],
    [1, 2, 5]
  ];
  for (let refinement = 0; refinement < 2; refinement++) {
    const midpoints = new Map<string, number>();
    const midpoint = (first: number, second: number) => {
      const key = [Math.min(first, second), Math.max(first, second)].join('-');
      const existing = midpoints.get(key);
      if (existing !== undefined) return existing;
      const left = positions[first];
      const right = positions[second];
      const halfway: Triple = [left[0] + right[0], left[1] + right[1], left[2] + right[2]];
      const length = Math.hypot(...halfway);
      const index = positions.length;
      positions.push([halfway[0] / length, halfway[1] / length, halfway[2] / length]);
      midpoints.set(key, index);
      return index;
    };
    triangles = triangles.flatMap(([first, second, third]): Triple[] => {
      const edgeOne = midpoint(first, second);
      const edgeTwo = midpoint(second, third);
      const edgeThree = midpoint(third, first);
      return [
        [first, edgeOne, edgeThree],
        [second, edgeTwo, edgeOne],
        [third, edgeThree, edgeTwo],
        [edgeOne, edgeTwo, edgeThree]
      ];
    });
  }
  return {positions, triangles};
}
