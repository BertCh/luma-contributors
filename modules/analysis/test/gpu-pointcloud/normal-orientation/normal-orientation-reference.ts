// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

const MISSING = 0xffffffff;

type ReferenceInput = {
  normals: Float32Array;
  indices: Uint32Array;
  counts: Uint32Array;
  capacity: number;
  euclideanTreeEdges?: readonly (readonly [number, number])[];
  neighborhoodStatus?: Uint32Array;
  featureStatus?: Uint32Array;
};

type ReferenceResult = {
  normals: Float32Array;
  validity: Uint32Array;
  componentRows: Uint32Array;
  candidateOverflow: number;
  inputIncomplete: number;
};

export function getInputDotSign(words: Uint32Array, source: number, neighbor: number): number {
  // Express all products in units of 2^-298, then sum them with arbitrary-precision integers.
  // This uses neither the GPU comparison-and-difference algorithm nor rounded unit axes.
  let sum = 0n;
  for (let axis = 0; axis < 3; axis++) {
    const first = words[source * 3 + axis];
    const second = words[neighbor * 3 + axis];
    const firstExponent = (first >>> 23) & 0xff;
    const secondExponent = (second >>> 23) & 0xff;
    const firstSignificand = (first & 0x007fffff) + (firstExponent === 0 ? 0 : 0x00800000);
    const secondSignificand = (second & 0x007fffff) + (secondExponent === 0 ? 0 : 0x00800000);
    const shift = Math.max(firstExponent, 1) + Math.max(secondExponent, 1) - 2;
    const product = (BigInt(firstSignificand) * BigInt(secondSignificand)) << BigInt(shift);
    sum += (first ^ second) < 0 ? -product : product;
  }
  return sum < 0n ? -1 : 1;
}

/** Independent full-budget oracle: float64 affinities, sorted Kruskal edges, explicit tree walks. */
export function orientNormalsOnCPU(input: ReferenceInput): ReferenceResult {
  const {
    normals,
    indices,
    counts,
    capacity,
    euclideanTreeEdges,
    neighborhoodStatus,
    featureStatus
  } = input;
  const normalWords = new Uint32Array(normals.buffer, normals.byteOffset, normals.length);
  const pointCount = counts.length;
  let candidateOverflow = 0;
  let inputIncomplete = 0;
  const axes = Array.from({length: pointCount}, (_, row) => {
    const vector = Array.from(normals.subarray(row * 3, row * 3 + 3));
    const neighborhoodFlags = neighborhoodStatus?.[row] ?? 0;
    const featureFlags = featureStatus?.[row] ?? 0;
    if (counts[row] > capacity || (neighborhoodFlags & 2) !== 0 || (featureFlags & 2) !== 0) {
      candidateOverflow = 1;
    }
    const finite = vector.every(Number.isFinite);
    if (!finite || (neighborhoodFlags & 5) !== 0 || (featureFlags & 12) !== 0) {
      inputIncomplete = 1;
    }
    if (
      !finite ||
      (neighborhoodFlags & 1) !== 0 ||
      (featureFlags & 5) !== 0 ||
      Math.max(...vector.map(Math.abs)) < 2 ** -126
    ) {
      return null;
    }
    const magnitude = Math.hypot(...vector);
    return vector.map(lane => lane / magnitude);
  });
  const edges: {source: number; neighbor: number; slot: number; affinity: number; sign: number}[] =
    [];
  const addEdge = (source: number, neighbor: number, slot: number, auxiliary: boolean): void => {
    if (source >= pointCount || neighbor >= pointCount || (auxiliary && source === neighbor)) {
      inputIncomplete = 1;
      return;
    }
    const first = axes[source];
    const second = axes[neighbor];
    if (neighbor === source || !first || !second) return;
    const agreement = first.reduce((sum, lane, axis) => sum + lane * second[axis], 0);
    edges.push({
      source,
      neighbor,
      slot,
      affinity: Math.min(1, Math.abs(agreement)),
      sign: getInputDotSign(normalWords, source, neighbor)
    });
  };
  for (let source = 0; source < pointCount; source++) {
    for (let offset = 0; offset < Math.min(counts[source], capacity); offset++) {
      const slot = source * capacity + offset;
      addEdge(source, indices[slot], slot, false);
    }
  }
  euclideanTreeEdges?.forEach(([source, neighbor], row) =>
    addEdge(source, neighbor, indices.length + row, true)
  );
  edges.sort((first, second) => second.affinity - first.affinity || first.slot - second.slot);

  const groups = axes.map((_, row) => row);
  const tree: {neighbor: number; sign: number}[][] = axes.map(() => []);
  for (const edge of edges) {
    const sourceGroup = groups[edge.source];
    const neighborGroup = groups[edge.neighbor];
    if (sourceGroup === neighborGroup) continue;
    for (let row = 0; row < pointCount; row++) {
      if (groups[row] === neighborGroup) groups[row] = sourceGroup;
    }
    tree[edge.source].push({neighbor: edge.neighbor, sign: edge.sign});
    tree[edge.neighbor].push({neighbor: edge.source, sign: edge.sign});
  }

  const result = new Float32Array(normals.length);
  const validity = new Uint32Array(pointCount);
  const componentRows = new Uint32Array(pointCount).fill(MISSING);
  for (let anchor = 0; anchor < pointCount; anchor++) {
    if (!axes[anchor] || validity[anchor]) continue;
    const stack = [{row: anchor, sign: 1}];
    while (stack.length) {
      const current = stack.pop()!;
      if (validity[current.row]) continue;
      validity[current.row] = 1;
      componentRows[current.row] = anchor;
      const start = current.row * 3;
      for (let axis = 0; axis < 3; axis++) {
        result[start + axis] = current.sign * normals[start + axis];
      }
      for (const link of tree[current.row]) {
        stack.push({row: link.neighbor, sign: current.sign * link.sign});
      }
    }
  }
  return {normals: result, validity, componentRows, candidateOverflow, inputIncomplete};
}

export function makeOrientationInput(
  normals: readonly (readonly [number, number, number])[],
  adjacency: readonly (readonly number[])[],
  capacity = 2
): ReferenceInput {
  const indices = new Uint32Array(normals.length * capacity).fill(MISSING);
  adjacency.forEach((neighbors, row) => indices.set(neighbors, row * capacity));
  return {
    normals: Float32Array.from(normals.flat()),
    indices,
    counts: Uint32Array.from(adjacency, neighbors => neighbors.length),
    capacity
  };
}

export function makeWeightedOrientationInput(): ReferenceInput {
  return makeOrientationInput(
    [
      [10, 0, 0],
      [3, 4, 0],
      [-3, 7, 0],
      [3, 4, 0],
      [-2, 0, 0],
      [4, 0, 0],
      [-6, -8, 0],
      [3, 4, 0],
      [0, 0, -1],
      [0, 0, 0]
    ],
    [[2, 1], [2], [], [4], [], [4, 6], [7], [], [], [8]]
  );
}

export function makeTiedOrientationInput(): ReferenceInput {
  // All three unit-axis dots are -1/2. Only two can be made positive.
  return makeOrientationInput(
    [
      [1, 1, 0],
      [0, -1, 1],
      [-1, 0, -1]
    ],
    [[2], [2, 0], [0]]
  );
}

export function makeEuclideanBridgeInput() {
  // At x = 0, 1, 10, 11, all within-pair neighbor distances are 1. The Euclidean MST
  // uses both unit-length edges and the unique minimum cross-pair link of length 9.
  const input = makeOrientationInput(
    [
      [0, 0, 1],
      [0, 0, 1],
      [0, 0, -1],
      [0, 0, -1]
    ],
    [[1], [0], [3], [2]],
    1
  );
  return {
    ...input,
    euclideanTreeEdges: [
      [0, 1],
      [1, 2],
      [2, 3]
    ] as const
  };
}

export function makeNormalSignInput() {
  const difference = 2 ** -23;
  const input = makeOrientationInput(
    [
      [1.5 + difference, 1.5 + 2 * difference, 3],
      [1, -1, 0],
      [1.5 + 2 * difference, 1.5 + difference, 3],
      [1, -1, 0],
      [2 ** 100, -(2 ** -100), 0],
      [0, 1, 0],
      [3, -2, -1],
      [1, 1, 1],
      [3, -2, -(1 + difference)],
      [1, 1, 1],
      [3, -2, -(1 - difference)],
      [1, 1, 1],
      [2 ** 100, -(2 ** -100), -(2 ** 100)],
      [1, 1, 1],
      [7, -3, -2],
      [1, 1, 1]
    ],
    [[1], [], [3], [], [5], [], [7], [], [9], [], [11], [], [13], [], [15], []],
    1
  );
  // Dot products by pair: -d, +d, -2^-100, 0, -d, +d, -2^-100 and +2.
  const normals = input.normals.slice();
  const componentRows = new Uint32Array(input.counts.length);
  for (let row = 0; row < input.counts.length; row++) componentRows[row] = row - (row % 2);
  for (const row of [1, 5, 9, 13]) {
    normals.set(
      Array.from(input.normals.subarray(3 * row, 3 * row + 3), value => -value),
      3 * row
    );
  }
  return {
    input,
    expected: {
      normals,
      componentRows,
      validity: new Uint32Array(input.counts.length).fill(1),
      candidateOverflow: 0,
      inputIncomplete: 0
    }
  };
}
