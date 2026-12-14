// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {computeSymmetricEigendecomposition} from '../linear-algebra/dense-matrix';

/** Numerical controls for real skew-symmetric Schur decomposition. */
export interface SkewSymmetricSchurOptions {
  /** Dimensionless relative tolerance for clustering squared angular frequencies, default 1e-8. */
  relativeClusterTolerance?: number;
  /** Absolute cutoff in rad/s for treating an angular frequency as zero, default 1e-8. */
  zeroFrequencyTolerance?: number;
}

/** Real rotation pairs and a null basis for a row-major skew-symmetric generator in s⁻¹. */
export interface SkewSymmetricSchurDecomposition {
  /** Angular frequencies in rad/s, ascending, one per pair. */
  frequencies: Float64Array;
  /** Unit vectors e, f, packed pair × phase × component, with Ae = ωf and Af = −ωe. */
  pairVectors: Float64Array;
  /** Unit null vectors packed vector × component. */
  nullVectors: Float64Array;
  /** Maximum Euclidean norm of a pair or null equation residual in s⁻¹. */
  maximumResidual: number;
}

/** Computes orthonormal real rotation pairs and null vectors for a skew generator in s⁻¹.
 * In the ordered basis [e, f], the block is [[0, −ω], [ω, 0]] with ω in rad/s. */
export function computeSkewSymmetricSchurDecomposition(
  matrix: Float64Array,
  size: number,
  options: SkewSymmetricSchurOptions = {}
): SkewSymmetricSchurDecomposition {
  const {relativeClusterTolerance = 1e-8, zeroFrequencyTolerance = 1e-8} = options;
  if (!Number.isSafeInteger(size) || size < 0 || matrix.length !== size ** 2) {
    throw new RangeError('Skew Schur matrix must be square and match size.');
  }
  if (
    !Number.isFinite(relativeClusterTolerance) ||
    relativeClusterTolerance <= 0 ||
    relativeClusterTolerance >= 1 ||
    !Number.isFinite(zeroFrequencyTolerance) ||
    zeroFrequencyTolerance < 0
  ) {
    throw new RangeError(
      'Skew Schur needs a relative cluster tolerance in (0, 1) and a finite nonnegative zero cutoff.'
    );
  }

  let scale = 0;
  for (const value of matrix) {
    scale = Math.max(scale, Math.abs(value));
  }
  if (!Number.isFinite(scale)) {
    throw new RangeError('Skew Schur matrix entries must be finite.');
  }
  const normalized = scale > 0 ? matrix.map(value => value / scale) : matrix;
  const gram = computeSkewGramMatrix(normalized, size);
  const {eigenvalues, eigenvectors} = computeSymmetricEigendecomposition(gram, size);
  const eigenvalueScale = eigenvalues[size - 1] ?? 0;
  const roundoff = 64 * Number.EPSILON * Math.max(1, size);
  const zeroCutoff = Math.max(
    scale > 0 ? zeroFrequencyTolerance / scale : 0,
    roundoff * Math.sqrt(eigenvalueScale)
  );
  const independentVectorCutoff = Math.sqrt(Number.EPSILON);
  const basis: Float64Array[] = [];
  const pairs: {frequency: number; first: Float64Array; second: Float64Array}[] = [];
  let maximumResidual = 0;

  // A and AᵀA commute, so each positive-frequency eigenspace is invariant under A.
  // Work downward to remove high-frequency components from subsequent, smaller clusters.
  for (let end = size; end > 0; ) {
    const eigenvalue = eigenvalues[end - 1];
    const clusterWidth = Math.max(
      relativeClusterTolerance * Math.abs(eigenvalue),
      4 * Number.EPSILON * eigenvalueScale
    );
    let start = end - 1;
    while (start > 0 && eigenvalue - eigenvalues[start - 1] <= clusterWidth) {
      start--;
    }

    for (let column = start; column < end; column++) {
      const first = readEigenvector(eigenvectors, column, size);
      if (orthonormalizeVector(first, basis) <= independentVectorCutoff) {
        continue;
      }
      const action = multiplyMatrixVector(normalized, first);
      const second = action.slice();
      const frequency = orthonormalizeVector(second, basis, first);
      // Use the action of A itself to recognize zero modes. AᵀA can have spurious
      // small positive eigenvalues from roundoff even for an exact null space.
      if (frequency <= zeroCutoff) {
        continue;
      }
      maximumResidual = Math.max(
        maximumResidual,
        computePairResidual(action, second, frequency),
        computePairResidual(multiplyMatrixVector(normalized, second), first, -frequency)
      );
      basis.push(first, second);
      pairs.push({frequency: frequency * scale, first, second});
    }
    end = start;
  }

  const nullVectors = new Float64Array((size - basis.length) * size);
  let nullOffset = 0;
  for (let column = 0; column < size && nullOffset < nullVectors.length; column++) {
    const vector = readEigenvector(eigenvectors, column, size);
    if (orthonormalizeVector(vector, basis) <= independentVectorCutoff) {
      continue;
    }
    const action = multiplyMatrixVector(normalized, vector);
    maximumResidual = Math.max(maximumResidual, Math.sqrt(computeDot(action, action)));
    nullVectors.set(vector, nullOffset);
    nullOffset += size;
    basis.push(vector);
  }

  const residualLimit = Math.max(
    zeroCutoff,
    (relativeClusterTolerance + roundoff) * Math.sqrt(eigenvalueScale)
  );
  if (nullOffset !== nullVectors.length || maximumResidual > residualLimit) {
    throw new Error(
      `Skew Schur could not resolve rotation pairs (maximum residual ${maximumResidual * scale} s⁻¹).`
    );
  }

  pairs.sort((first, second) => first.frequency - second.frequency);
  const pairVectors = new Float64Array(pairs.length * 2 * size);
  pairs.forEach(({first, second}, pair) => {
    pairVectors.set(first, 2 * pair * size);
    pairVectors.set(second, (2 * pair + 1) * size);
  });
  return {
    frequencies: Float64Array.from(pairs, pair => pair.frequency),
    pairVectors,
    nullVectors,
    maximumResidual: maximumResidual * scale
  };
}

function computeSkewGramMatrix(matrix: Float64Array, size: number): Float64Array {
  const gram = new Float64Array(size ** 2);
  for (let row = 0; row < size; row++) {
    const offset = row * size;
    for (let first = 0; first < size; first++) {
      const value = matrix[offset + first];
      if (matrix[first * size + row] !== -value) {
        throw new RangeError('Skew Schur matrix must be skew-symmetric.');
      }
      if (value !== 0) {
        for (let second = first; second < size; second++) {
          gram[first * size + second] += value * matrix[offset + second];
        }
      }
    }
  }
  for (let row = 0; row < size; row++) {
    for (let column = 0; column < row; column++) {
      gram[row * size + column] = gram[column * size + row];
    }
  }
  return gram;
}

function readEigenvector(matrix: Float64Array, column: number, size: number): Float64Array {
  return Float64Array.from({length: size}, (_, row) => matrix[row * size + column]);
}

function computeDot(first: Float64Array, second: Float64Array): number {
  let product = 0;
  for (let index = 0; index < first.length; index++) {
    product += first[index] * second[index];
  }
  return product;
}

function subtractProjection(vector: Float64Array, direction: Float64Array): void {
  const projection = computeDot(vector, direction);
  for (let index = 0; index < vector.length; index++) {
    vector[index] -= projection * direction[index];
  }
}

function orthonormalizeVector(
  vector: Float64Array,
  basis: Float64Array[],
  extraDirection?: Float64Array
): number {
  for (let pass = 0; pass < 2; pass++) {
    for (const direction of basis) {
      subtractProjection(vector, direction);
    }
    if (extraDirection) {
      subtractProjection(vector, extraDirection);
    }
  }
  const norm = Math.sqrt(computeDot(vector, vector));
  if (norm > 0) {
    for (let index = 0; index < vector.length; index++) {
      vector[index] /= norm;
    }
  }
  return norm;
}

function multiplyMatrixVector(matrix: Float64Array, vector: Float64Array): Float64Array {
  const size = vector.length;
  const product = new Float64Array(size);
  for (let row = 0; row < size; row++) {
    for (let column = 0; column < size; column++) {
      product[row] += matrix[row * size + column] * vector[column];
    }
  }
  return product;
}

function computePairResidual(
  action: Float64Array,
  vector: Float64Array,
  signedFrequency: number
): number {
  let residualSquared = 0;
  for (let index = 0; index < vector.length; index++) {
    residualSquared += (action[index] - signedFrequency * vector[index]) ** 2;
  }
  return Math.sqrt(residualSquared);
}
