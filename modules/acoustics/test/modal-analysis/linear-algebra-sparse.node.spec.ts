// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  addScaledSparseMatrices,
  applyDirichletConstraints,
  computeSparseCholeskyFactorization,
  computeSparseEigenResidualNorm,
  convertSparseToDense,
  multiplySparseMatrixVector,
  reduceSparseMatrix,
  solveSparseCholeskySystem,
  solveSparseGeneralizedEigenproblem,
  SparseMatrixBuilder
} from '@luma-contributors/acoustics/modal-analysis';
import {describe, expect, test} from 'vitest';

function createGrid(edgeLength: number, dimensionCount: number, neumann = false) {
  const size = edgeLength ** dimensionCount;
  const builder = new SparseMatrixBuilder(size, size);
  for (let row = 0; row < size; row++) {
    let degree = 0;
    for (let stride = 1; stride < size; stride *= edgeLength) {
      const coordinate = Math.floor(row / stride) % edgeLength;
      if (coordinate > 0) {
        builder.add(row, row - stride, -1);
        degree++;
      }
      if (coordinate + 1 < edgeLength) {
        builder.add(row, row + stride, -1);
        degree++;
      }
    }
    builder.add(row, row, neumann ? degree : 2 * dimensionCount);
  }
  return builder.build();
}

function computeGridEigenvalues(edgeLength: number, dimensionCount: number, neumann: boolean) {
  const axis = Array.from(
    {length: edgeLength},
    (_, index) =>
      4 *
      Math.sin(
        (Math.PI * (neumann ? index : index + 1)) / (2 * (neumann ? edgeLength : edgeLength + 1))
      ) **
        2
  );
  let values = [0];
  for (let dimension = 0; dimension < dimensionCount; dimension++) {
    values = values.flatMap(value => axis.map(axisValue => value + axisValue));
  }
  return values.sort((first, second) => first - second);
}

describe('sparse linear algebra', () => {
  test('sums unsorted and duplicate triplets, multiplies, merges and reduces', () => {
    const builder = new SparseMatrixBuilder(3, 3);
    builder.add(2, 0, 2);
    builder.add(0, 2, 2);
    builder.addBlock([2, 1], Float64Array.of(6, -2, -2, 5));
    builder.add(0, 0, 1);
    builder.add(0, 0, 3);
    const matrix = builder.build();
    const dense = convertSparseToDense(matrix);
    expect(Array.from(dense)).toEqual([4, 0, 2, 0, 5, -2, 2, -2, 6]);
    const vector = Float64Array.of(1, -2, 3);
    const result = new Float64Array(3);
    multiplySparseMatrixVector(matrix, vector, result);
    for (let row = 0; row < 3; row++) {
      expect(result[row]).toBe(
        vector.reduce((sum, value, column) => sum + dense[3 * row + column] * value, 0)
      );
    }
    const reduced = applyDirichletConstraints(matrix, Uint8Array.of(0, 1, 0));
    expect(reduced.keptDegrees).toEqual(Int32Array.of(0, 2));
    expect(convertSparseToDense(reduced.matrix)).toEqual(Float64Array.of(4, 2, 2, 6));
    expect(convertSparseToDense(reduceSparseMatrix(matrix, Int32Array.of(2, 1)))).toEqual(
      Float64Array.of(6, -2, -2, 5)
    );
    const diagonal = new SparseMatrixBuilder(3, 3);
    diagonal.add(0, 1, 7);
    const merged = addScaledSparseMatrices(matrix, 2, diagonal.build(), -1);
    expect(convertSparseToDense(merged)).toEqual(Float64Array.of(8, -7, 4, 0, 10, -4, 4, -4, 12));
    const factor = computeSparseCholeskyFactorization(matrix, {ordering: Int32Array.of(2, 0, 1)});
    solveSparseCholeskySystem(factor, result, result);
    expect(Math.hypot(...result.map((value, index) => value - vector[index]))).toBeLessThan(1e-13);
    expect(() => computeSparseCholeskyFactorization(diagonal.build())).toThrow(/pivot/);
  });

  test('factors a 32³ Dirichlet grid with less fill under AMD than RCM', () => {
    const matrix = createGrid(32, 3);
    const size = matrix.rowCount;
    const rightHandSide = Float64Array.from({length: size}, (_, index) => Math.sin(index * 0.123));
    const result = new Float64Array(size);
    const product = new Float64Array(size);
    const counts: number[] = [];
    for (const ordering of ['approximate-minimum-degree', 'reverse-cuthill-mckee'] as const) {
      const start = performance.now();
      const factor = computeSparseCholeskyFactorization(matrix, {ordering});
      const milliseconds = performance.now() - start;
      console.log(
        `32³ ${ordering}: ${milliseconds.toFixed(1)} ms, ${factor.nonzeroCount} nonzeros in L`
      );
      expect(milliseconds).toBeLessThan(10_000);
      counts.push(factor.nonzeroCount);
      solveSparseCholeskySystem(factor, rightHandSide, result);
      multiplySparseMatrixVector(matrix, result, product);
      const residual = product.reduce(
        (sum, value, index) => sum + (value - rightHandSide[index]) ** 2,
        0
      );
      const reference = rightHandSide.reduce((sum, value) => sum + value ** 2, 0);
      expect(Math.sqrt(residual / reference)).toBeLessThan(1e-10);
    }
    expect(counts[0]).toBeLessThan(counts[1]);
  }, 40_000);

  test.each([
    {edgeLength: 80, dimensionCount: 1, massScale: 1, neumann: false},
    {edgeLength: 15, dimensionCount: 2, massScale: 2.5, neumann: false},
    {edgeLength: 9, dimensionCount: 3, massScale: 1, neumann: false},
    {edgeLength: 80, dimensionCount: 1, massScale: 1, neumann: true}
  ])('solves the $dimensionCount-D Laplacian (Neumann=$neumann, mass=$massScale)', ({
    edgeLength,
    dimensionCount,
    massScale,
    neumann
  }) => {
    const stiffness = createGrid(edgeLength, dimensionCount, neumann);
    const size = stiffness.rowCount;
    const builder = new SparseMatrixBuilder(size, size);
    for (let degree = 0; degree < size; degree++) {
      builder.add(degree, degree, massScale);
    }
    const mass = builder.build();
    const modeCount = 10;
    const tolerance = 1e-9;
    const result = solveSparseGeneralizedEigenproblem(stiffness, mass, {
      modeCount,
      tolerance,
      ...(neumann ? {shift: -0.001} : {})
    });
    const reference = computeGridEigenvalues(edgeLength, dimensionCount, neumann);
    expect(result.converged, `residuals: ${result.residualNorms}`).toBe(true);
    for (let mode = 0; mode < modeCount; mode++) {
      const expected = reference[mode] / massScale;
      expect(Math.abs(result.eigenvalues[mode] - expected)).toBeLessThan(
        expected === 0 ? 1e-12 : expected * 1e-8
      );
      expect(result.residualNorms[mode]).toBeLessThan(tolerance);
      for (let other = 0; other <= mode; other++) {
        let dot = 0;
        for (let degree = 0; degree < size; degree++) {
          dot +=
            result.eigenvectors[mode * size + degree] *
            result.eigenvectors[other * size + degree] *
            massScale;
        }
        expect(Math.abs(dot - Number(mode === other))).toBeLessThan(1e-8);
      }
    }
  });
  test('resolves a varying diagonal mass by congruence with a Dirichlet grid', () => {
    const grid = createGrid(15, 2);
    const size = grid.rowCount;
    const stiffnessBuilder = new SparseMatrixBuilder(size, size);
    const massBuilder = new SparseMatrixBuilder(size, size);
    const factors = Float64Array.from({length: size}, (_, index) => 0.75 + (index % 17) / 20);
    for (let row = 0; row < size; row++) {
      massBuilder.add(row, row, factors[row] ** 2);
      for (let entry = grid.rowOffsets[row]; entry < grid.rowOffsets[row + 1]; entry++) {
        const column = grid.columnIndices[entry];
        stiffnessBuilder.add(row, column, factors[row] * grid.values[entry] * factors[column]);
      }
    }
    const stiffness = stiffnessBuilder.build();
    const mass = massBuilder.build();
    const result = solveSparseGeneralizedEigenproblem(stiffness, mass, {
      modeCount: 10,
      lanczosVectorCount: 32,
      tolerance: 1e-9
    });
    expect(
      result.converged,
      `iterations ${result.iterationCount}, eigenvalues ${result.eigenvalues}, residuals ${result.residualNorms}`
    ).toBe(true);
    expect(result.iterationCount).toBeGreaterThan(32);
    const expected = computeGridEigenvalues(15, 2, false);
    const product = new Float64Array(size);
    for (let mode = 0; mode < 10; mode++) {
      const vector = result.eigenvectors.subarray(mode * size, (mode + 1) * size);
      expect(Math.abs(result.eigenvalues[mode] / expected[mode] - 1)).toBeLessThan(1e-8);
      expect(
        computeSparseEigenResidualNorm(stiffness, mass, vector, result.eigenvalues[mode])
      ).toBeLessThan(1e-9);
      multiplySparseMatrixVector(mass, vector, product);
      for (let other = 0; other <= mode; other++) {
        const dot = product.reduce(
          (sum, value, index) => sum + value * result.eigenvectors[other * size + index],
          0
        );
        expect(Math.abs(dot - Number(mode === other))).toBeLessThan(1e-8);
      }
    }
  });

  test('handles consistent mass with known sine eigenvectors', () => {
    const size = 80;
    const stiffness = createGrid(size, 1);
    const builder = new SparseMatrixBuilder(size, size);
    for (let row = 0; row < size; row++) {
      builder.add(row, row, 4 / 6);
      if (row + 1 < size) {
        builder.add(row, row + 1, 1 / 6);
        builder.add(row + 1, row, 1 / 6);
      }
    }
    const mass = builder.build();
    const result = solveSparseGeneralizedEigenproblem(stiffness, mass, {modeCount: 10});
    expect(result.converged).toBe(true);
    for (let mode = 0; mode < 10; mode++) {
      const angle = (Math.PI * (mode + 1)) / (size + 1);
      const expected = (2 - 2 * Math.cos(angle)) / ((2 + Math.cos(angle)) / 3);
      expect(Math.abs(result.eigenvalues[mode] / expected - 1)).toBeLessThan(1e-8);
      expect(result.residualNorms[mode]).toBeLessThan(1e-8);
    }
  });
});
