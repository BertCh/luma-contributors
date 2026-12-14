// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Factors a row-major SPD matrix as L Lᵀ, with a zero upper triangle and a zero-based pivot index in errors. */
export function computeCholeskyFactorization(matrix: Float64Array, size: number): Float64Array {
  validateMatrixSize(matrix, size);
  const factor = new Float64Array(matrix.length);
  for (let row = 0; row < size; row++) {
    const rowOffset = row * size;
    for (let column = 0; column <= row; column++) {
      const columnOffset = column * size;
      let value = matrix[rowOffset + column];
      for (let inner = 0; inner < column; inner++) {
        value -= factor[rowOffset + inner] * factor[columnOffset + inner];
      }
      if (row === column) {
        if (!(value > 0) || !Number.isFinite(value)) {
          throw new Error(`Cholesky factorization failed at pivot ${row}: ${value}`);
        }
        factor[rowOffset + row] = Math.sqrt(value);
      } else {
        factor[rowOffset + column] = value / factor[columnOffset + column];
      }
    }
  }
  return factor;
}

/** Solves L Lᵀ x = b with row-major L. The result may alias the right-hand side. */
export function solveCholeskySystem(
  factor: Float64Array,
  size: number,
  rightHandSide: Float64Array,
  result = new Float64Array(size)
): Float64Array {
  validateMatrixSize(factor, size);
  if (rightHandSide.length !== size || result.length !== size) {
    throw new RangeError('Cholesky vector lengths must equal the matrix size.');
  }
  for (let row = 0; row < size; row++) {
    let value = rightHandSide[row];
    for (let column = 0; column < row; column++) {
      value -= factor[row * size + column] * result[column];
    }
    result[row] = value / factor[row * size + row];
  }
  for (let row = size - 1; row >= 0; row--) {
    result[row] /= factor[row * size + row];
    for (let column = 0; column < row; column++) {
      result[column] -= factor[row * size + column] * result[row];
    }
  }
  return result;
}

/** Sorted ascending eigenvalues (s⁻² for vibration), with eigenvectors in columns of a row-major matrix. */
export interface SymmetricEigendecomposition {
  eigenvalues: Float64Array;
  eigenvectors: Float64Array;
  size: number;
  /** Number of Jacobi sweeps or implicit QL steps. */
  sweepCount: number;
}

function validateMatrixSize(matrix: Float64Array, size: number): void {
  if (!Number.isSafeInteger(size) || size < 0 || matrix.length !== size * size) {
    throw new RangeError('Expected a square row-major matrix of the given size.');
  }
}

function createIdentity(size: number): Float64Array {
  const identity = new Float64Array(size * size);
  for (let index = 0; index < size; index++) {
    identity[index * size + index] = 1;
  }
  return identity;
}

function sortEigenpairs(
  diagonal: Float64Array,
  vectors: Float64Array,
  sweepCount: number
): SymmetricEigendecomposition {
  const size = diagonal.length;
  const order = Int32Array.from(diagonal, (_, index) => index);
  order.sort((first, second) => diagonal[first] - diagonal[second]);
  const eigenvectors = new Float64Array(vectors.length);
  for (let column = 0; column < size; column++) {
    const offset = order[column] * size;
    for (let row = 0; row < size; row++) {
      eigenvectors[row * size + column] = vectors[offset + row];
    }
  }
  return {
    eigenvalues: Float64Array.from(order, index => diagonal[index]),
    eigenvectors,
    size,
    sweepCount
  };
}

// Eigenvectors are stored in contiguous rows during rotations, then transposed on output.
function rotateVectors(
  vectors: Float64Array,
  size: number,
  first: number,
  second: number,
  cosine: number,
  sine: number
): void {
  const firstOffset = first * size;
  const secondOffset = second * size;
  for (let index = 0; index < size; index++) {
    const left = vectors[firstOffset + index];
    const right = vectors[secondOffset + index];
    vectors[firstOffset + index] = cosine * left - sine * right;
    vectors[secondOffset + index] = sine * left + cosine * right;
  }
}

/**
 * Diagonalizes a symmetric row-major matrix by thresholded cyclic Jacobi sweeps.
 * Tolerance is relative to the matrix scale. Throws if the sweep budget is exhausted.
 */
export function computeSymmetricEigendecomposition(
  matrix: Float64Array,
  size: number,
  options: {tolerance?: number; maximumSweepCount?: number} = {}
): SymmetricEigendecomposition {
  validateMatrixSize(matrix, size);
  const {tolerance = Number.EPSILON, maximumSweepCount = 100} = options;
  if (
    !(tolerance > 0) ||
    !Number.isFinite(tolerance) ||
    !Number.isSafeInteger(maximumSweepCount) ||
    maximumSweepCount < 0
  ) {
    throw new RangeError('Jacobi needs a positive tolerance and a nonnegative sweep budget.');
  }
  const entries = matrix.slice();
  const vectors = createIdentity(size);
  const diagonal = new Float64Array(size);
  let scale = 0;
  for (let row = 0; row < size; row++) {
    diagonal[row] = entries[row * size + row];
    for (let column = row; column < size; column++) {
      scale = Math.max(scale, Math.abs(entries[row * size + column]));
    }
  }
  if (!Number.isFinite(scale)) {
    throw new RangeError('Jacobi matrix entries must be finite.');
  }
  for (let sweepCount = 0; ; sweepCount++) {
    let maximum = 0;
    for (let row = 0; row < size; row++) {
      for (let column = row + 1; column < size; column++) {
        maximum = Math.max(maximum, Math.abs(entries[row * size + column]));
      }
    }
    if (maximum <= tolerance * scale) {
      return sortEigenpairs(diagonal, vectors, sweepCount);
    }
    if (sweepCount === maximumSweepCount) {
      throw new Error(`Jacobi eigendecomposition did not converge in ${sweepCount} sweeps.`);
    }
    const threshold = Math.max(tolerance * scale, maximum * 0.1);
    for (let first = 0; first < size; first++) {
      const firstOffset = first * size;
      for (let second = first + 1; second < size; second++) {
        const secondOffset = second * size;
        const offDiagonal = entries[firstOffset + second];
        if (Math.abs(offDiagonal) < threshold) {
          continue;
        }
        const difference = (diagonal[second] - diagonal[first]) / 2;
        const tangent =
          offDiagonal /
          (difference + (difference < 0 ? -1 : 1) * Math.hypot(difference, offDiagonal));
        const cosine = 1 / Math.sqrt(1 + tangent * tangent);
        const sine = tangent * cosine;
        diagonal[first] -= tangent * offDiagonal;
        diagonal[second] += tangent * offDiagonal;
        entries[firstOffset + second] = 0;
        // Maintain both triangles so rotations can read two contiguous rows.
        entries[secondOffset + first] = 0;
        for (let index = 0; index < size; index++) {
          if (index !== first && index !== second) {
            const left = entries[firstOffset + index];
            const right = entries[secondOffset + index];
            entries[index * size + first] = entries[firstOffset + index] =
              cosine * left - sine * right;
            entries[index * size + second] = entries[secondOffset + index] =
              sine * left + cosine * right;
          }
        }
        rotateVectors(vectors, size, first, second, cosine, sine);
      }
    }
  }
}

/** Solves Kφ = λMφ for symmetric K and positive-definite M, with φᵀMφ = 1 per column. */
export function solveGeneralizedSymmetricEigenproblem(
  stiffness: Float64Array,
  mass: Float64Array,
  size: number
): SymmetricEigendecomposition {
  validateMatrixSize(stiffness, size);
  const factor = computeCholeskyFactorization(mass, size);
  const transformed = stiffness.slice();
  // Left solve, then right solve by Lᵀ.
  for (let row = 0; row < size; row++) {
    const offset = row * size;
    for (let previous = 0; previous < row; previous++) {
      const coefficient = factor[offset + previous];
      if (coefficient !== 0) {
        for (let column = 0; column < size; column++) {
          transformed[offset + column] -= coefficient * transformed[previous * size + column];
        }
      }
    }
    for (let column = 0; column < size; column++) {
      transformed[offset + column] /= factor[offset + row];
    }
  }
  for (let row = 0; row < size; row++) {
    const offset = row * size;
    for (let column = 0; column < size; column++) {
      let value = transformed[offset + column];
      for (let previous = 0; previous < column; previous++) {
        value -= transformed[offset + previous] * factor[column * size + previous];
      }
      transformed[offset + column] = value / factor[column * size + column];
    }
  }
  for (let row = 0; row < size; row++) {
    for (let column = row + 1; column < size; column++) {
      const average = (transformed[row * size + column] + transformed[column * size + row]) / 2;
      transformed[row * size + column] = transformed[column * size + row] = average;
    }
  }
  const result = computeSymmetricEigendecomposition(transformed, size);
  const {eigenvectors} = result;
  for (let row = size - 1; row >= 0; row--) {
    const offset = row * size;
    for (let column = 0; column < size; column++) {
      eigenvectors[offset + column] /= factor[offset + row];
    }
    for (let previous = 0; previous < row; previous++) {
      const coefficient = factor[offset + previous];
      if (coefficient !== 0) {
        for (let column = 0; column < size; column++) {
          eigenvectors[previous * size + column] -= coefficient * eigenvectors[offset + column];
        }
      }
    }
  }
  return result;
}

/** Diagonalizes a real symmetric tridiagonal matrix by implicit shifted QL.
 * offDiagonal[k] couples rows k and k + 1. Neither input is modified. */
export function computeTridiagonalEigendecomposition(
  diagonal: Float64Array,
  offDiagonal: Float64Array
): SymmetricEigendecomposition {
  const size = diagonal.length;
  if (
    offDiagonal.length !== Math.max(0, size - 1) ||
    !diagonal.every(Number.isFinite) ||
    !offDiagonal.every(Number.isFinite)
  ) {
    throw new RangeError('Expected finite tridiagonal entries with size − 1 off-diagonals.');
  }
  const values = diagonal.slice();
  const edges = new Float64Array(size);
  edges.set(offDiagonal);
  const vectors = createIdentity(size);
  let stepCount = 0;
  for (let first = 0; first < size; first++) {
    for (let iteration = 0; ; iteration++) {
      let last = first;
      while (
        last < size - 1 &&
        Math.abs(edges[last]) >
          Number.EPSILON * (Math.abs(values[last]) + Math.abs(values[last + 1]))
      ) {
        last++;
      }
      if (first === last) {
        break;
      }
      if (iteration >= 64) {
        throw new Error(`Implicit QL did not converge at index ${first}.`);
      }
      stepCount++;
      const shift = (values[first + 1] - values[first]) / (2 * edges[first]);
      const radius = Math.hypot(shift, 1);
      let carry =
        values[last] - values[first] + edges[first] / (shift + (shift < 0 ? -radius : radius));
      let sine = 1;
      let cosine = 1;
      let adjustment = 0;
      for (let index = last - 1; index >= first; index--) {
        const edge = edges[index];
        const rotated = sine * edge;
        const retained = cosine * edge;
        const magnitude = Math.hypot(rotated, carry);
        edges[index + 1] = magnitude;
        sine = magnitude === 0 ? 0 : rotated / magnitude;
        cosine = magnitude === 0 ? 1 : carry / magnitude;
        carry = values[index + 1] - adjustment;
        const difference = (values[index] - carry) * sine + 2 * cosine * retained;
        adjustment = sine * difference;
        values[index + 1] = carry + adjustment;
        carry = cosine * difference - retained;
        rotateVectors(vectors, size, index, index + 1, cosine, sine);
      }
      values[first] -= adjustment;
      edges[first] = carry;
      edges[last] = 0;
    }
  }
  return sortEigenpairs(values, vectors, stepCount);
}

/** Computes the dimensionless residual ‖Kφ − λMφ‖ / (‖Kφ‖ + |λ|‖Mφ‖) for row-major matrices. */
export function computeEigenResidualNorm(
  stiffness: Float64Array,
  mass: Float64Array,
  eigenvector: Float64Array,
  eigenvalue: number
): number {
  const size = eigenvector.length;
  validateMatrixSize(stiffness, size);
  validateMatrixSize(mass, size);
  let stiffnessSquared = 0;
  let massSquared = 0;
  let residualSquared = 0;
  for (let row = 0; row < size; row++) {
    let stiffnessValue = 0;
    let massValue = 0;
    for (let column = 0; column < size; column++) {
      stiffnessValue += stiffness[row * size + column] * eigenvector[column];
      massValue += mass[row * size + column] * eigenvector[column];
    }
    stiffnessSquared += stiffnessValue ** 2;
    massSquared += massValue ** 2;
    residualSquared += (stiffnessValue - eigenvalue * massValue) ** 2;
  }
  const scale = Math.sqrt(stiffnessSquared) + Math.abs(eigenvalue) * Math.sqrt(massSquared);
  return scale === 0 ? 0 : Math.sqrt(residualSquared) / scale;
}
