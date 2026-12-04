// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/**
 * Dense float64 coefficients. For norm checks, round the sum once before applying the float32
 * cutoff. Use well-separated norms for general comparisons because the GPU rounds partial sums.
 */
export function projectGraphSignal(
  signal: Float32Array,
  basis: Float32Array,
  certificate?: number
) {
  const modeCount = basis.length / signal.length;
  const coefficients = new Float64Array(modeCount);
  const basisNormSquared = new Float64Array(modeCount);
  const validity = new Uint32Array(modeCount);
  const invalidCount = signal.filter(
    value => !Number.isFinite(value) || Math.abs(value) > 2 ** 60
  ).length;
  const inputIncomplete = Number(certificate !== undefined && certificate !== 1);
  for (const [vertex, value] of signal.entries()) {
    for (let mode = 0; mode < modeCount; mode++) {
      const entry = basis[mode * signal.length + vertex];
      basisNormSquared[mode] += entry ** 2;
      coefficients[mode] += value * entry;
    }
  }
  for (let mode = 0; mode < modeCount; mode++) {
    const roundedNorm = Math.fround(basisNormSquared[mode]);
    const unitNorm = Math.abs(Math.fround(roundedNorm - 1)) <= Math.fround(1e-4);
    basisNormSquared[mode] = unitNorm ? roundedNorm : NaN;
    validity[mode] = Number(unitNorm && invalidCount === 0 && inputIncomplete === 0);
    if (!validity[mode]) coefficients[mode] = NaN;
  }
  return {
    coefficients,
    basisNormSquared,
    validity,
    complete: Number(validity.every(value => value === 1)),
    invalidCount,
    inputIncomplete
  };
}

/** Synthesis with the same ordered modes recovers the signal or its orthogonal projection. */
export function reconstructGraphSignal(
  vertexCount: number,
  basis: Float32Array,
  coefficients: ArrayLike<number>
): Float64Array {
  return Float64Array.from({length: vertexCount}, (_, vertex) => {
    let sum = 0;
    for (let mode = 0; mode < coefficients.length; mode++) {
      sum += coefficients[mode] * basis[mode * vertexCount + vertex];
    }
    return sum;
  });
}

export function getWeightedPathFourierFixture() {
  // Path 0–1–2 with edge weights 2 and 3, plus isolated vertex 3. The two
  // nonzero entries in adjacency row 1 are normalized by sqrt(2*5) and sqrt(3*5).
  const firstEdge = Math.sqrt(2 / 5);
  const secondEdge = Math.sqrt(3 / 5);
  const inverseSquareRootTwo = Math.SQRT1_2;
  return {
    signal: Float32Array.of(1, -3, 2, 7),
    eigenvalues: [0, 0, 1, 2],
    laplacian: [
      [1, -firstEdge, 0, 0],
      [-firstEdge, 1, -secondEdge, 0],
      [0, -secondEdge, 1, 0],
      [0, 0, 0, 0]
    ],
    basis: Float32Array.from(
      [
        [
          firstEdge * inverseSquareRootTwo,
          inverseSquareRootTwo,
          secondEdge * inverseSquareRootTwo,
          0
        ],
        [0, 0, 0, 1],
        [secondEdge, 0, -firstEdge, 0],
        [
          firstEdge * inverseSquareRootTwo,
          -inverseSquareRootTwo,
          secondEdge * inverseSquareRootTwo,
          0
        ]
      ].flat()
    )
  };
}

export function getCycleFourierFixture(rotated: boolean) {
  // C4, with every edge of weight 2. D = 4I, so L = I - W/4. The two eigenvectors
  // at eigenvalue 1 can rotate by 45 degrees without changing the eigenspace.
  const diagonalMode = [0.5, -0.5, 0.5, -0.5];
  const first = rotated ? [0.5, 0.5, -0.5, -0.5] : [Math.SQRT1_2, 0, -Math.SQRT1_2, 0];
  const second = rotated ? [-0.5, 0.5, 0.5, -0.5] : [0, Math.SQRT1_2, 0, -Math.SQRT1_2];
  return {
    signal: Float32Array.of(3, -2, 1, 4),
    basis: Float32Array.of(0.5, 0.5, 0.5, 0.5, ...first, ...second, ...diagonalMode)
  };
}
