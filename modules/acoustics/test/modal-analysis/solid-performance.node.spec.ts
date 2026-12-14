// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  addScaledSparseMatrices,
  assembleSolidMatrices,
  computeSolidModesForMesh,
  computeSparseCholeskyFactorization,
  computeSparseEigenResidualNorm,
  createBoxTetrahedralMesh,
  MATERIALS,
  multiplySparseMatrixVector
} from '@luma-contributors/acoustics/modal-analysis';
import {expect, test, describe} from 'vitest';

describe('solid modal FEM performance', () => {
  test('solves the lowest 20 elastic modes of a four-thousand-node mesh in under 60 seconds', () => {
    const mesh = createBoxTetrahedralMesh({size: [0.5, 0.24, 0.17], divisions: [25, 12, 11]});
    const modes = computeSolidModesForMesh({
      mesh,
      material: MATERIALS.steel,
      elementOrder: 'linear',
      modeCount: 20
    });
    const {statistics, eigenvectors, eigenvalues, frequencies, shift} = modes;
    const {stiffness, mass, degreeCount} = assembleSolidMatrices(mesh, MATERIALS.steel);
    if (shift === undefined) {
      throw new Error('The benchmark requires a shift-invert solve.');
    }
    // The solver owns its internal timing. Repeat its factorization on the same shifted
    // operator to measure this phase separately from the inclusive solve time.
    const shifted = addScaledSparseMatrices(stiffness, 1, mass, -shift);
    const factorizationStart = performance.now();
    const factor = computeSparseCholeskyFactorization(shifted);
    const factorizationSeconds = (performance.now() - factorizationStart) / 1000;
    console.log('Solid FEM performance', {
      ...statistics,
      factorizationSeconds,
      factorNonzeroCount: factor.nonzeroCount
    });
    expect(mesh.nodeCount).toBe(4056);
    expect(frequencies).toHaveLength(20);
    expect(frequencies[0]).toBeGreaterThan(0);
    expect(
      frequencies.every((frequency, index) => index === 0 || frequency >= frequencies[index - 1])
    ).toBe(true);
    expect(statistics.maximumResidualNorm).toBeLessThan(1e-6);
    expect(statistics.eigenSolveSeconds).toBeLessThan(60);

    const massVector = new Float64Array(degreeCount);
    for (let mode = 0; mode < eigenvalues.length; mode++) {
      const vector = eigenvectors.subarray(mode * degreeCount, (mode + 1) * degreeCount);
      expect(
        computeSparseEigenResidualNorm(stiffness, mass, vector, eigenvalues[mode])
      ).toBeLessThan(1e-6);
      multiplySparseMatrixVector(mass, vector, massVector);
      for (let other = 0; other <= mode; other++) {
        let product = 0;
        for (let degree = 0; degree < degreeCount; degree++) {
          product += eigenvectors[other * degreeCount + degree] * massVector[degree];
        }
        // Reapply the original mass operator to check normalization and orthogonality after restart.
        expect(Math.abs(product - Number(other === mode))).toBeLessThan(1e-8);
      }
    }
  }, 120000);
});
