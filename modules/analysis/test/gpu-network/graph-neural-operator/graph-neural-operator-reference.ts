// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type DenseMatrix = readonly (readonly number[])[];

export type DenseGraphNeuralFixture = {
  adjacency: DenseMatrix;
  features: DenseMatrix;
  messageWeights: DenseMatrix;
  updateWeights: DenseMatrix;
  updateBias: readonly number[];
  mask?: readonly number[];
  activation?: 'identity' | 'relu';
};

export function makeDenseGraphNeuralFixture(): DenseGraphNeuralFixture {
  return {
    adjacency: [
      [1, 3, 4, 0],
      [2, 0, 0, 0],
      [0, 4, 0, 0],
      [0, 0, 0, 0]
    ],
    features: [
      [2, -1],
      [4, 3],
      [-2, 5],
      [6, 2]
    ],
    messageWeights: [
      [2, -1, 1],
      [1, 3, -2]
    ],
    updateWeights: [
      [1, -2, 0, 2],
      [-1, 1, 1, 0],
      [2, 0, 0, -1],
      [0, 1, 1, 0],
      [1, -1, 0, 1]
    ],
    updateBias: [0.5, -1, 2, -0.5]
  };
}

function multiplyDense(left: DenseMatrix, right: DenseMatrix): number[][] {
  const columns = right[0].map((_, column) => right.map(row => row[column]));
  return left.map(row =>
    columns.map(column => row.reduce((sum, value, inner) => sum + value * column[inner], 0))
  );
}

/**
 * Dense float64 reference in matrix notation. It transforms source features first, masks
 * the dense adjacency and normalizes its rows, then multiplies by the transformed sources.
 * The GPU instead computes sparse neighbor means before the linear message map.
 */
export function evaluateDenseGraphNeuralOperator(fixture: DenseGraphNeuralFixture) {
  const {adjacency, features, messageWeights, updateWeights, updateBias, mask, activation} =
    fixture;
  const validity = features.map((_, vertex) => Number(mask === undefined || mask[vertex] !== 0));
  const retainedFeatures = features.map((row, vertex) =>
    validity[vertex] ? row : row.map(() => 0)
  );
  const normalized = adjacency.map((row, receiver) => {
    const retained = row.map((weight, source) => weight * validity[receiver] * validity[source]);
    const degree = retained.reduce((sum, weight) => sum + weight, 0);
    return degree > 0 ? retained.map(weight => weight / degree) : retained;
  });
  const sourceMessages = multiplyDense(retainedFeatures, messageWeights);
  const messages = multiplyDense(normalized, sourceMessages);
  const combined = retainedFeatures.map((row, vertex) => [...row, ...messages[vertex]]);
  const reduced = multiplyDense(combined, updateWeights);
  const values = reduced.flatMap((row, vertex) =>
    row.map((value, channel) => {
      if (!validity[vertex]) return NaN;
      const biased = value + updateBias[channel];
      return activation === 'relu' ? Math.max(0, biased) : biased;
    })
  );
  return {values, validity};
}

export function packDenseGraphNeuralAdjacency(adjacency: DenseMatrix) {
  const offsets = [0];
  const neighbors: number[] = [];
  const weights: number[] = [];
  for (const row of adjacency) {
    for (const [source, weight] of row.entries()) {
      if (weight === 0) continue;
      neighbors.push(source);
      weights.push(weight);
    }
    offsets.push(neighbors.length);
  }
  return {
    offsets: Uint32Array.from(offsets),
    neighbors: Uint32Array.from(neighbors),
    weights: Float32Array.from(weights)
  };
}
