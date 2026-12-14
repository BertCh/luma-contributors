// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  assembleSolidMatrices,
  convertToQuadraticTetrahedralMesh,
  createBoxTetrahedralMesh,
  MATERIALS,
  multiplySparseMatrixVector,
  type TetrahedralMesh
} from '@luma-contributors/acoustics/modal-analysis';
import {expect, test, describe} from 'vitest';

const MATERIAL = MATERIALS.steel;
const SIZE = [0.9, 0.7, 0.5] as const;

function computeNorm(values: Float64Array): number {
  return Math.sqrt(values.reduce((sum, value) => sum + value ** 2, 0));
}

function computeRelativeDifference(actual: Float64Array, reference: Float64Array): number {
  return (
    computeNorm(actual.map((value, index) => value - reference[index])) / computeNorm(reference)
  );
}

function createPatchMesh(quadratic: boolean): TetrahedralMesh {
  const mesh = createBoxTetrahedralMesh({size: SIZE, divisions: [2, 2, 2]});
  return quadratic ? convertToQuadraticTetrahedralMesh(mesh) : mesh;
}

describe.each([false, true])('solid element patch tests (quadratic = %s)', quadratic => {
  test('annihilates the three translations and three infinitesimal rotations', () => {
    const mesh = createPatchMesh(quadratic);
    const {degreeCount, stiffness} = assembleSolidMatrices(mesh, MATERIAL);
    const stiffnessNorm = computeNorm(stiffness.values);
    for (let axis = 0; axis < 3; axis++) {
      const translation = new Float64Array(degreeCount);
      const rotation = new Float64Array(degreeCount);
      const second = (axis + 1) % 3;
      const third = (axis + 2) % 3;
      for (let node = 0; node < mesh.nodeCount; node++) {
        const offset = 3 * node;
        translation[offset + axis] = 1;
        rotation[offset + second] = -mesh.nodePositions[offset + third];
        rotation[offset + third] = mesh.nodePositions[offset + second];
      }
      for (const displacement of [translation, rotation]) {
        const force = new Float64Array(degreeCount);
        multiplySparseMatrixVector(stiffness, displacement, force);
        // Stiffness cancels for rigid fields. Scale the absolute numerical remainder by ‖K‖F ‖u‖₂.
        expect(computeNorm(force) / (stiffnessNorm * computeNorm(displacement))).toBeLessThan(
          1e-10
        );
      }
    }
  });

  test('conserves translational mass and integrates a polynomial kinetic energy', () => {
    const mesh = createPatchMesh(quadratic);
    const volume = SIZE[0] * SIZE[1] * SIZE[2];
    const totalMass = MATERIAL.density * volume;
    const power = quadratic ? 2 : 1;
    for (const kind of ['consistent', 'lumped'] as const) {
      const {degreeCount, mass} = assembleSolidMatrices(mesh, MATERIAL, {mass: kind});
      for (let axis = 0; axis < 3; axis++) {
        const translation = Float64Array.from({length: degreeCount}, (_, degree) =>
          Number(degree % 3 === axis)
        );
        const momentum = new Float64Array(degreeCount);
        multiplySparseMatrixVector(mass, translation, momentum);
        const effectiveMass = momentum.reduce(
          (sum, value, degree) => sum + value * translation[degree],
          0
        );
        // Integration of a constant is exact for both mass formulations.
        expect(Math.abs(effectiveMass / totalMass - 1)).toBeLessThan(1e-12);
      }
      if (kind === 'lumped') {
        expect(mass.values.length).toBe(degreeCount);
        expect(mass.values.every(value => value > 0)).toBe(true);
      } else {
        const velocity = Float64Array.from({length: degreeCount}, (_, degree) =>
          degree % 3 === 0 ? mesh.nodePositions[degree] ** power : 0
        );
        const momentum = new Float64Array(degreeCount);
        multiplySparseMatrixVector(mass, velocity, momentum);
        const energy = momentum.reduce((sum, value, degree) => sum + value * velocity[degree], 0);
        const expected = (totalMass * SIZE[0] ** (2 * power)) / (2 * power + 1);
        // This probes degree four for T10 and rules out using the four stiffness points for mass.
        expect(Math.abs(energy / expected - 1)).toBeLessThan(1e-12);
      }
    }
  });

  test('balances the exact surface traction of an affine three-dimensional strain', () => {
    const mesh = createPatchMesh(quadratic);
    const {stiffness, degreeCount} = assembleSolidMatrices(mesh, MATERIAL);
    const strain = [
      [0.013, 0.004, -0.003],
      [0.004, -0.007, 0.006],
      [-0.003, 0.006, 0.001]
    ];
    const displacement = new Float64Array(degreeCount);
    for (let node = 0; node < mesh.nodeCount; node++) {
      for (let axis = 0; axis < 3; axis++) {
        displacement[3 * node + axis] = strain[axis].reduce(
          (sum, value, component) => sum + value * mesh.nodePositions[3 * node + component],
          0
        );
      }
    }

    const {poissonRatio, youngsModulus} = MATERIAL;
    const shearModulus = youngsModulus / (2 + 2 * poissonRatio);
    const bulkModulus = youngsModulus / (3 - 6 * poissonRatio);
    const meanStrain = (strain[0][0] + strain[1][1] + strain[2][2]) / 3;
    const stress = strain.map((row, axis) =>
      row.map((value, component) =>
        axis === component
          ? 2 * shearModulus * (value - meanStrain) + 3 * bulkModulus * meanStrain
          : 2 * shearModulus * value
      )
    );
    const tractionForces = new Float64Array(degreeCount);
    const position = mesh.nodePositions;
    const count = mesh.elementNodeCount;
    const midpointByEdge = new Map<string, number>();
    function getEdgeKey(first: number, second: number): string {
      return `${Math.min(first, second)}:${Math.max(first, second)}`;
    }
    if (quadratic) {
      const edges = [
        [0, 1],
        [1, 2],
        [0, 2],
        [0, 3],
        [1, 3],
        [2, 3]
      ];
      for (let offset = 0; offset < mesh.elements.length; offset += count) {
        for (const [edgeIndex, [first, second]] of edges.entries()) {
          midpointByEdge.set(
            getEdgeKey(mesh.elements[offset + first], mesh.elements[offset + second]),
            mesh.elements[offset + 4 + edgeIndex]
          );
        }
      }
    }
    for (let offset = 0; offset < mesh.boundaryTriangles.length; offset += 3) {
      const [first, second, third] = mesh.boundaryTriangles.subarray(offset, offset + 3);
      const edge = Array.from(
        {length: 3},
        (_, axis) => position[3 * second + axis] - position[3 * first + axis]
      );
      const other = Array.from(
        {length: 3},
        (_, axis) => position[3 * third + axis] - position[3 * first + axis]
      );
      const areaNormal = edge.map((_, axis) => {
        const next = (axis + 1) % 3;
        const last = (axis + 2) % 3;
        return (edge[next] * other[last] - edge[last] * other[next]) / 2;
      });
      // The integral of a T10 triangle corner shape is zero. The three edge
      // shapes, or the three T4 corner shapes, each integrate to one third of its area.
      const loadNodes = quadratic
        ? [
            midpointByEdge.get(getEdgeKey(first, second)) ?? -1,
            midpointByEdge.get(getEdgeKey(second, third)) ?? -1,
            midpointByEdge.get(getEdgeKey(third, first)) ?? -1
          ]
        : [first, second, third];
      for (const node of loadNodes) {
        for (let axis = 0; axis < 3; axis++) {
          tractionForces[3 * node + axis] += stress[axis].reduce(
            (sum, value, component) => sum + (value * areaNormal[component]) / 3,
            0
          );
        }
      }
    }
    // Exact constant-strain weak equilibrium, including zero loads at interior nodes.
    const actualForces = new Float64Array(degreeCount);
    multiplySparseMatrixVector(stiffness, displacement, actualForces);
    expect(computeRelativeDifference(actualForces, tractionForces)).toBeLessThan(1e-11);
  });
});
