// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  assembleSolidMatrices,
  computeBarFrequencies,
  computeSolidModesForMesh,
  computeSparseEigenResidualNorm,
  createBoxTetrahedralMesh,
  createSolidModalModel,
  MATERIALS,
  multiplySparseMatrixVector
} from '@luma-contributors/acoustics/modal-analysis';
import {expect, test, describe} from 'vitest';

const LENGTH = 0.5;
const WIDTH = 0.02;
const THICKNESS = 0.02;
const SIZE = [LENGTH, WIDTH, THICKNESS] as const;
const MATERIAL = MATERIALS.steel;
const BAR = {length: LENGTH, width: WIDTH, thickness: THICKNESS, material: MATERIAL};

function expectModelInvariants(
  model: ReturnType<typeof createSolidModalModel>,
  count: number
): void {
  expect(model.modeCount).toBe(count);
  expect(model.frequencies.length).toBe(count);
  expect(model.dampingRatios.length).toBe(count);
  expect(model.radiationWeights.length).toBe(count);
  expect(model.vertexPositions.length).toBe(3 * model.vertexCount);
  expect(model.displacementDirections?.length).toBe(3 * model.vertexCount);
  expect(model.modeShapes.length).toBe(model.vertexCount * count);
  expect(model.modeShapeVectors?.length).toBe(3 * model.vertexCount * count);
  expect(
    model.frequencies.every(
      (frequency, index) =>
        frequency > 0 && (index === 0 || frequency >= model.frequencies[index - 1])
    )
  ).toBe(true);
  expect(model.dampingRatios.every(ratio => ratio > 0 && ratio < 1)).toBe(true);
  expect(model.radiationWeights.every(weight => Number.isFinite(weight) && weight >= 0)).toBe(true);
  expect(model.statistics.maximumResidualNorm).toBeLessThan(1e-6);
}

describe('solid modal FEM', () => {
  test('finds six free rigid modes and two square-bar bending doublets with unit modal mass', () => {
    const mesh = createBoxTetrahedralMesh({size: SIZE, divisions: [36, 2, 2]});
    const options = {mesh, material: MATERIAL};
    const raw = computeSolidModesForMesh({...options, modeCount: 10, excludeRigidBodyModes: false});
    const {stiffness, mass, degreeCount} = assembleSolidMatrices(raw.mesh, MATERIAL);
    const vectors = Array.from({length: raw.eigenvalues.length}, (_, mode) =>
      raw.eigenvectors.subarray(mode * degreeCount, (mode + 1) * degreeCount)
    );
    const massVectors = vectors.map(vector => {
      const massVector = new Float64Array(degreeCount);
      multiplySparseMatrixVector(mass, vector, massVector);
      return massVector;
    });
    expect(raw.mesh.elementNodeCount).toBe(10);
    expect(raw.eigenvalues).toHaveLength(10);
    for (let mode = 0; mode < vectors.length; mode++) {
      if (mode < 6) {
        // Compare with the first elastic eigenvalue (10⁻³ in frequency), and test the
        // numerical nullspace through the solver's normwise backward error.
        expect(Math.abs(raw.eigenvalues[mode]) / raw.eigenvalues[6]).toBeLessThan(1e-6);
      } else {
        expect(
          computeSparseEigenResidualNorm(stiffness, mass, vectors[mode], raw.eigenvalues[mode])
        ).toBeLessThan(1e-6);
      }
      expect(raw.residualNorms[mode]).toBeLessThan(1e-6);
      for (let other = 0; other < vectors.length; other++) {
        const product = vectors[mode].reduce(
          (sum, value, degree) => sum + value * massVectors[other][degree],
          0
        );
        expect(Math.abs(product - Number(mode === other))).toBeLessThan(1e-8);
      }
    }

    const model = createSolidModalModel({...options, modeCount: 4});
    expectModelInvariants(model, 4);
    expect(model.frequencies).toEqual(raw.frequencies.slice(6));
    expect(model.dampingRatios.every(ratio => ratio >= MATERIAL.lossFactor / 2)).toBe(true);
    expect(model.dampingRatios.some(ratio => ratio > MATERIAL.lossFactor / 2)).toBe(true);
    expect(model.radiationWeights.some(weight => weight > 0)).toBe(true);

    const references = computeBarFrequencies({...BAR, boundary: 'free-free', modeCount: 2});
    // Huang's slender free-free approximation as reported by NASA, Appendix I, Eq. 32.
    // https://ntrs.nasa.gov/api/citations/19780012311/downloads/19780012311.pdf#page=34
    const slendernessTerm = (THICKNESS / LENGTH) ** 2 / 12;
    const shearRatio = (2 * (1 + MATERIAL.poissonRatio)) / (5 / 6);
    const timoshenkoReduction =
      (slendernessTerm * (24.74 + 6.15 * shearRatio)) /
      (1 + slendernessTerm * (42.2 + 14.8 * shearRatio));
    expect(timoshenkoReduction).toBeGreaterThan(0.005);
    expect(timoshenkoReduction).toBeLessThan(0.006);
    // The 3D modes and the first-order shear/rotary correction can differ by a few tenths of a percent.
    expect(Math.abs(1 - model.frequencies[0] / references[0] - timoshenkoReduction)).toBeLessThan(
      0.003
    );
    console.log('Free-free bar (Hz)', {
      finiteElement: [...model.frequencies],
      eulerBernoulli: [...references],
      timoshenkoFirstModeReductionPercent: 100 * timoshenkoReduction
    });

    const shapes = model.modeShapeVectors ?? new Float32Array();
    for (let pair = 0; pair < 2; pair++) {
      const combinedTransverseEnergy = [0, 0];
      for (let polarization = 0; polarization < 2; polarization++) {
        const mode = 2 * pair + polarization;
        // Allow discretization, shear and rotary inertia, which lower the first pair by ~0.6%.
        expect(Math.abs(model.frequencies[mode] / references[pair] - 1)).toBeLessThan(0.03);
        const componentEnergy = [0, 0, 0];
        for (let vertex = 0; vertex < model.vertexCount; vertex++) {
          const offset = 3 * (vertex * model.modeCount + mode);
          for (let axis = 0; axis < 3; axis++) {
            componentEnergy[axis] += shapes[offset + axis] ** 2;
          }
        }
        // The two transverse polarizations may mix y and z within a nearly repeated
        // eigenspace. Either transverse component dominates the axial component.
        expect(componentEnergy[0] / (componentEnergy[1] + componentEnergy[2])).toBeLessThan(0.04);
        combinedTransverseEnergy[0] += componentEnergy[1];
        combinedTransverseEnergy[1] += componentEnergy[2];
      }
      const polarizationBalance = combinedTransverseEnergy[0] / combinedTransverseEnergy[1];
      expect(Math.abs(polarizationBalance - 1)).toBeLessThan(0.05);
    }
  }, 19000);

  test('clamps the elevated end face of a cantilever and projects sampled displacement', () => {
    const mesh = createBoxTetrahedralMesh({size: SIZE, divisions: [30, 2, 2]});
    const fixedNodes = Uint32Array.from(
      Array.from({length: mesh.nodeCount}, (_, node) => node).filter(
        node => mesh.nodePositions[3 * node] === 0
      )
    );
    // Includes a T10 fixed-face midpoint, an interior point, and its identical projection from outside.
    const vertexPositions = Float32Array.of(
      0,
      0.005,
      0,
      LENGTH,
      0.01,
      0.01,
      LENGTH + 0.005,
      0.01,
      0.01
    );
    const vertexNormals = Float32Array.of(0, 2, 0, 0, 2, 0, 0, 2, 0);
    const model = createSolidModalModel({
      mesh,
      material: MATERIAL,
      modeCount: 2,
      fixedNodes,
      vertexPositions,
      vertexNormals,
      includeRadiationDamping: false
    });
    const [expected] = computeBarFrequencies({...BAR, boundary: 'clamped-free', modeCount: 1});
    // The 3D clamp and bending/shear details at the root allow up to 3% from the beam idealization.
    expect(Math.abs(model.frequencies[0] / expected - 1)).toBeLessThan(0.03);
    expectModelInvariants(model, 2);
    expect([...model.dampingRatios]).toEqual([MATERIAL.lossFactor / 2, MATERIAL.lossFactor / 2]);
    expect(model.displacementDirections).toEqual(Float32Array.of(0, 1, 0, 0, 1, 0, 0, 1, 0));
    const shapes = model.modeShapeVectors ?? new Float32Array();
    expect([...shapes.subarray(0, 6)]).toEqual([0, 0, 0, 0, 0, 0]);
    // Both samples land at the same surface position; allow Float32 and barycentric roundoff.
    for (let component = 0; component < 6; component++) {
      expect(Math.abs(shapes[6 + component] - shapes[12 + component])).toBeLessThan(1e-7);
    }
    expect(model.modeShapes).toEqual(
      Float32Array.from({length: 6}, (_, sample) => shapes[3 * sample + 1])
    );
    console.log('Cantilever fundamental (Hz)', {
      finiteElement: model.frequencies[0],
      eulerBernoulli: expected
    });
  }, 19000);

  test('shows the linear tetrahedron bending error falling with refinement', () => {
    const reference = computeBarFrequencies({...BAR, modeCount: 1})[0];
    const coarse = createBoxTetrahedralMesh({size: SIZE, divisions: [24, 2, 2]});
    const refined = createBoxTetrahedralMesh({size: SIZE, divisions: [48, 3, 3]});
    const coarseLinear = computeSolidModesForMesh({
      mesh: coarse,
      material: MATERIAL,
      modeCount: 1,
      elementOrder: 'linear'
    });
    const refinedLinear = computeSolidModesForMesh({
      mesh: refined,
      material: MATERIAL,
      modeCount: 1,
      elementOrder: 'linear'
    });
    const quadratic = computeSolidModesForMesh({
      mesh: createBoxTetrahedralMesh({size: SIZE, divisions: [30, 2, 2]}),
      material: MATERIAL,
      modeCount: 1
    });
    const coarseError = coarseLinear.frequencies[0] / reference - 1;
    const refinedError = refinedLinear.frequencies[0] / reference - 1;
    const quadraticError = Math.abs(quadratic.frequencies[0] / reference - 1);
    console.log('Bar fundamental error versus Euler–Bernoulli', {
      coarseLinearPercent: 100 * coarseError,
      refinedLinearPercent: 100 * refinedError,
      quadraticAbsolutePercent: 100 * quadraticError
    });
    expect(coarseLinear.mesh.elementNodeCount).toBe(4);
    expect(coarseError).toBeGreaterThan(0);
    expect(refinedError).toBeGreaterThan(quadraticError);
    expect(refinedError).toBeLessThan(coarseError);
  }, 19000);
});
