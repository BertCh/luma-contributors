// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {
  assembleSolidMatrices,
  computeSolidModesForMesh,
  createBoxTetrahedralMesh,
  MATERIALS
} from '../../src/modal-analysis/index';
import type {CompressedSparseRowMatrix} from '../../src/modal-analysis/linear-algebra/sparse-matrix';

test.each([
  {sectionDivisions: 3, degreeCount: 31605},
  {sectionDivisions: 4, degreeCount: 52245}
])('default eigensolve resolves the undercut T10 bar at $degreeCount DOFs', ({
  sectionDivisions,
  degreeCount: expectedDegreeCount
}) => {
  const length = 0.536;
  const thickness = 0.02;
  const mesh = createBoxTetrahedralMesh({
    size: [length, 0.055, thickness],
    divisions: [107, sectionDivisions, sectionDivisions]
  });
  const positions = mesh.nodePositions;
  for (let offset = 0; offset < positions.length; offset += 3) {
    const axialFraction = Math.abs(positions[offset] / length - 0.5) / 0.2203857421875;
    const cut = 0.011161800384521484 * Math.max(0, 1 - axialFraction ** 4);
    positions[offset + 2] += cut * (1 - positions[offset + 2] / thickness);
  }
  const material = MATERIALS['wood-rosewood'];
  const result = computeSolidModesForMesh({mesh, material, modeCount: 14});
  const {stiffness, mass, degreeCount} = assembleSolidMatrices(result.mesh, material);
  expect(degreeCount).toBe(expectedDegreeCount);
  const stiffnessNorm = computeInfinityNorm(stiffness);
  const massNorm = computeInfinityNorm(mass);
  const residuals = result.eigenvalues.map((eigenvalue, mode) => {
    const vector = result.eigenvectors.subarray(mode * degreeCount, (mode + 1) * degreeCount);
    let residual = 0;
    for (let row = 0; row < degreeCount; row++) {
      let equation = 0;
      for (let entry = stiffness.rowOffsets[row]; entry < stiffness.rowOffsets[row + 1]; entry++) {
        equation += stiffness.values[entry] * vector[stiffness.columnIndices[entry]];
      }
      for (let entry = mass.rowOffsets[row]; entry < mass.rowOffsets[row + 1]; entry++) {
        equation -= eigenvalue * mass.values[entry] * vector[mass.columnIndices[entry]];
      }
      residual = Math.max(residual, Math.abs(equation));
    }
    return (
      residual /
      ((stiffnessNorm + Math.abs(eigenvalue) * massNorm) *
        vector.reduce((maximum, value) => Math.max(maximum, Math.abs(value)), 0))
    );
  });
  console.log({
    degreeCount,
    maximumBackwardError: Math.max(...residuals),
    maximumRelativeResidual: result.statistics.maximumResidualNorm,
    seconds: result.statistics.eigenSolveSeconds
  });
  // Direct row equations exclude early termination with an inaccurate low-frequency basis.
  expect(Math.max(...residuals)).toBeLessThan(degreeCount * Number.EPSILON);
}, 60000);

function computeInfinityNorm(matrix: CompressedSparseRowMatrix): number {
  let maximum = 0;
  for (let row = 0; row < matrix.rowCount; row++) {
    let sum = 0;
    for (let entry = matrix.rowOffsets[row]; entry < matrix.rowOffsets[row + 1]; entry++) {
      sum += Math.abs(matrix.values[entry]);
    }
    maximum = Math.max(sum, maximum);
  }
  return maximum;
}
