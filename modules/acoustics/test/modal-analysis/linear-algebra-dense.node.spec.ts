// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  computeCholeskyFactorization,
  computeEigenResidualNorm,
  computeSymmetricEigendecomposition,
  computeTridiagonalEigendecomposition,
  solveCholeskySystem,
  solveGeneralizedSymmetricEigenproblem
} from '@luma-contributors/acoustics/modal-analysis';
import {describe, expect, test} from 'vitest';

function createRandomValues(length: number, seed: number): Float64Array {
  let state = seed;
  return Float64Array.from({length}, () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 2 ** 32 - 0.5;
  });
}

function createPositiveMatrix(size: number, seed: number): Float64Array {
  const entries = createRandomValues(size ** 2, seed);
  return Float64Array.from(entries, (_, index) => {
    const row = Math.floor(index / size);
    const column = index % size;
    let value = Number(row === column);
    for (let inner = 0; inner < size; inner++) {
      value += entries[row * size + inner] * entries[column * size + inner];
    }
    return value;
  });
}

function multiplyDenseVector(matrix: Float64Array, vector: Float64Array): Float64Array {
  const size = vector.length;
  return Float64Array.from(vector, (_, row) =>
    vector.reduce((sum, value, column) => sum + value * matrix[row * size + column], 0)
  );
}

function computeRelativeError(actual: Float64Array, reference: Float64Array): number {
  return Math.sqrt(
    actual.reduce((sum, value, index) => sum + (value - reference[index]) ** 2, 0) /
      reference.reduce((sum, value) => sum + value ** 2, 0)
  );
}

function readColumn(matrix: Float64Array, size: number, column: number): Float64Array {
  return Float64Array.from({length: size}, (_, row) => matrix[row * size + column]);
}

describe('dense linear algebra', () => {
  test.each([1, 12, 50])('factors and solves a random SPD matrix of size %s', size => {
    const matrix = createPositiveMatrix(size, 19);
    const factor = computeCholeskyFactorization(matrix, size);
    const reconstructed = Float64Array.from(matrix, (_, index) => {
      const row = Math.floor(index / size);
      const column = index % size;
      let entry = 0;
      for (let inner = 0; inner < size; inner++) {
        entry += factor[row * size + inner] * factor[column * size + inner];
        if (inner > row) {
          expect(factor[row * size + inner]).toBe(0);
        }
      }
      return entry;
    });
    expect(computeRelativeError(reconstructed, matrix)).toBeLessThan(1e-12);
    const rightHandSide = createRandomValues(size, 42);
    const solution = solveCholeskySystem(factor, size, rightHandSide);
    expect(computeRelativeError(multiplyDenseVector(matrix, solution), rightHandSide)).toBeLessThan(
      1e-12
    );
    expect(() => computeCholeskyFactorization(Float64Array.of(1, 2, 2, 1), 2)).toThrow(/pivot 1/);
  });

  test('diagonalizes a random indefinite 50 × 50 matrix without modifying it', () => {
    const size = 50;
    const random = createRandomValues(size * size, 5);
    const matrix = random.map(
      (value, index) => (value + random[(index % size) * size + Math.floor(index / size)]) / 2
    );
    const original = matrix.slice();
    const {eigenvalues, eigenvectors} = computeSymmetricEigendecomposition(matrix, size);
    expect(matrix).toEqual(original);
    let squaredError = 0;
    for (let mode = 0; mode < size; mode++) {
      const vector = readColumn(eigenvectors, size, mode);
      const product = multiplyDenseVector(matrix, vector);
      squaredError += product.reduce(
        (sum, value, row) => sum + (value - eigenvalues[mode] * vector[row]) ** 2,
        0
      );
      for (let other = 0; other <= mode; other++) {
        const dot = vector.reduce(
          (sum, value, row) => sum + value * eigenvectors[row * size + other],
          0
        );
        expect(Math.abs(dot - Number(mode === other))).toBeLessThan(1e-10);
      }
      if (mode > 0) {
        expect(eigenvalues[mode]).toBeGreaterThanOrEqual(eigenvalues[mode - 1]);
      }
    }
    expect(
      Math.sqrt(squaredError / matrix.reduce((sum, value) => sum + value ** 2, 0))
    ).toBeLessThan(1e-10);
  });

  test('back-transforms generalized eigenvectors to a mass-orthonormal basis', () => {
    const size = 28;
    const stiffness = createPositiveMatrix(size, 17);
    const mass = createPositiveMatrix(size, 29);
    const {eigenvalues, eigenvectors} = solveGeneralizedSymmetricEigenproblem(
      stiffness,
      mass,
      size
    );
    for (let mode = 0; mode < size; mode++) {
      const vector = readColumn(eigenvectors, size, mode);
      expect(computeEigenResidualNorm(stiffness, mass, vector, eigenvalues[mode])).toBeLessThan(
        1e-10
      );
      const product = multiplyDenseVector(mass, vector);
      for (let other = 0; other <= mode; other++) {
        const inner = product.reduce(
          (sum, value, row) => sum + value * eigenvectors[row * size + other],
          0
        );
        expect(Math.abs(inner - Number(mode === other))).toBeLessThan(1e-10);
      }
    }
  });

  test('matches Jacobi and satisfies the tridiagonal eigenvector equation, including a split block', () => {
    const size = 37;
    const diagonal = createRandomValues(size, 100);
    const offDiagonal = createRandomValues(size - 1, 206);
    offDiagonal[9] = 0;
    const matrix = new Float64Array(size * size);
    for (let index = 0; index < size; index++) {
      matrix[index * size + index] = diagonal[index];
      if (index < size - 1) {
        matrix[index * size + index + 1] = matrix[(index + 1) * size + index] = offDiagonal[index];
      }
    }
    const result = computeTridiagonalEigendecomposition(diagonal, offDiagonal);
    expect(
      computeRelativeError(
        result.eigenvalues,
        computeSymmetricEigendecomposition(matrix, size).eigenvalues
      )
    ).toBeLessThan(1e-12);
    for (let mode = 0; mode < size; mode++) {
      const vector = readColumn(result.eigenvectors, size, mode);
      expect(
        computeRelativeError(
          multiplyDenseVector(matrix, vector),
          vector.map(value => value * result.eigenvalues[mode])
        )
      ).toBeLessThan(1e-10);
    }
  });
});
