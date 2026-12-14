// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {describe, expect, it} from 'vitest';
import {selectBoundaryTriangles} from '../../../src/modal-analysis/instrument-geometry/boundary-selection';
import {createStructuredGridTetrahedralMesh} from '../../../src/modal-analysis/instrument-geometry/structured-grid-mesh';
import {
  type CompressedSparseRowMatrix,
  multiplySparseMatrixVector
} from '../../../src/modal-analysis/linear-algebra/sparse-matrix';
import {createBoxTetrahedralMesh} from '../../../src/modal-analysis/mesh/tetrahedral-box';
import {
  convertToQuadraticTetrahedralMesh,
  getTetrahedralBoundaryFaceNodes
} from '../../../src/modal-analysis/mesh/tetrahedral-mesh';
import {
  assembleAcousticBoundaryMass,
  assembleAcousticMatrices
} from '../../../src/modal-analysis/structural-acoustic/acoustic-elements';
import {createAcousticModalModel} from '../../../src/modal-analysis/structural-acoustic/acoustic-modal-model';
import {
  AIR_AT_20_CELSIUS,
  type AcousticModalModel
} from '../../../src/modal-analysis/structural-acoustic/structural-acoustic-types';

const {soundSpeed, density} = AIR_AT_20_CELSIUS;
const TUBE_LENGTH = 0.5;
const TUBE_SIDE = 0.04;

function createTube(divisions = 12) {
  return createBoxTetrahedralMesh({
    size: [TUBE_LENGTH, TUBE_SIDE, TUBE_SIDE],
    divisions: [divisions, 1, 1]
  });
}

function computeQuadraticForm(matrix: CompressedSparseRowMatrix, vector: Float64Array): number {
  const product = new Float64Array(vector.length);
  multiplySparseMatrixVector(matrix, vector, product);
  return product.reduce((sum, value, index) => sum + value * vector[index], 0);
}

function checkFrequencies(
  model: AcousticModalModel,
  references: number[],
  tolerance = 0.005
): void {
  const {statistics} = model;
  expect(model.modeCount).toBe(references.length);
  const relativeErrors = references.map((target, mode) =>
    target === 0 ? 0 : Math.abs(model.frequencies[mode] / target - 1)
  );
  console.log(model.label, {
    frequenciesHz: Array.from(model.frequencies),
    relativeErrorsPercent: relativeErrors.map(error => 100 * error),
    degrees: statistics.degreeCount,
    assemblySeconds: statistics.assemblySeconds,
    solveSeconds: statistics.eigenSolveSeconds,
    residual: statistics.maximumResidualNorm
  });
  for (const [mode, target] of references.entries()) {
    if (target === 0) {
      expect(model.frequencies[mode]).toBeLessThan(1e-3);
    } else {
      expect(relativeErrors[mode]).toBeLessThan(tolerance);
    }
  }
}

function solveRobinWavenumber(mode: number, correction: number, length = TUBE_LENGTH): number {
  const target = (mode + 0.5) * Math.PI;
  let lower = (mode * Math.PI) / length;
  let upper = target / length;
  for (let iteration = 0; iteration < 52; iteration++) {
    const middle = (lower + upper) / 2;
    if (middle * length + Math.atan(middle * correction) < target) {
      lower = middle;
    } else {
      upper = middle;
    }
  }
  return (lower + upper) / 2;
}

describe('acoustic finite elements', () => {
  it('integrates volume and face area for both orders and annihilates constant fields', () => {
    const linearMesh = createBoxTetrahedralMesh({size: [2, 3, 4], divisions: [1, 1, 1]});
    for (const mesh of [linearMesh, convertToQuadraticTetrahedralMesh(linearMesh)]) {
      const face = selectBoundaryTriangles(mesh, (_, normal) => normal[2] < -0.99);
      const boundaryMass = assembleAcousticBoundaryMass(mesh, face);
      expect(boundaryMass.values.reduce((sum, value) => sum + value, 0)).toBeCloseTo(6, 12);
      const {stiffness, volumeMass, degreeCount} = assembleAcousticMatrices(mesh);
      expect(degreeCount).toBe(mesh.nodeCount);
      const stiffnessOnConstant = new Float64Array(degreeCount);
      multiplySparseMatrixVector(
        stiffness,
        new Float64Array(degreeCount).fill(1),
        stiffnessOnConstant
      );
      expect(Math.max(...stiffnessOnConstant.map(Math.abs))).toBeLessThan(1e-12);
      expect(volumeMass.values.reduce((sum, value) => sum + value, 0)).toBeCloseTo(24, 12);
      const lumpedMass = assembleAcousticMatrices(mesh, {mass: 'lumped'}).volumeMass;
      expect(lumpedMass.values.length).toBe(degreeCount);
      expect(lumpedMass.values.every(value => value > 0)).toBe(true);
      expect(lumpedMass.values.reduce((sum, value) => sum + value, 0)).toBeCloseTo(24, 12);
    }
  });

  it('integrates stiffness, volume mass and face mass on the quadratic field x²', () => {
    const mesh = convertToQuadraticTetrahedralMesh(
      createBoxTetrahedralMesh({size: [2, 3, 4], divisions: [1, 1, 1]})
    );
    const field = Float64Array.from(
      {length: mesh.nodeCount},
      (_, node) => mesh.nodePositions[3 * node] ** 2
    );
    const {stiffness, volumeMass} = assembleAcousticMatrices(mesh);
    const face = selectBoundaryTriangles(mesh, (_, normal) => normal[2] < -0.99);
    const boundaryMass = assembleAcousticBoundaryMass(mesh, face);
    expect(computeQuadraticForm(stiffness, field)).toBeCloseTo(4 * (2 ** 3 / 3) * 3 * 4, 11);
    expect(computeQuadraticForm(volumeMass, field)).toBeCloseTo((2 ** 5 / 5) * 3 * 4, 11);
    expect(computeQuadraticForm(boundaryMass, field)).toBeCloseTo((2 ** 5 / 5) * 3, 11);
  });
});

describe('acoustic cavity modes', () => {
  it('includes the normalized uniform compliance and three rigid-tube modes', () => {
    const model = createAcousticModalModel({
      mesh: createTube(),
      modeCount: 4,
      label: 'Rigid tube, T10'
    });
    checkFrequencies(
      model,
      [0, 1, 2, 3].map(mode => (mode * soundSpeed) / (2 * TUBE_LENGTH))
    );
    const {mesh, potentialShapes} = model;
    const expectedMagnitude = soundSpeed / Math.sqrt(density * TUBE_LENGTH * TUBE_SIDE ** 2);
    const sign = Math.sign(potentialShapes[0]);
    const {volumeMass} = assembleAcousticMatrices(mesh);
    for (let node = 0; node < mesh.nodeCount; node++) {
      expect((sign * potentialShapes[node]) / expectedMagnitude).toBeCloseTo(1, 7);
    }
    for (let mode = 0; mode < model.modeCount; mode++) {
      const shape = potentialShapes.subarray(mode * mesh.nodeCount, (mode + 1) * mesh.nodeCount);
      expect((density / soundSpeed ** 2) * computeQuadraticForm(volumeMass, shape)).toBeCloseTo(
        1,
        9
      );
    }
  });

  it('matches three quarter-wave modes with T10 face midpoints fixed', () => {
    const mesh = createTube();
    const boundaryTriangles = selectBoundaryTriangles(mesh, (_, normal) => normal[0] < -0.99);
    const model = createAcousticModalModel({
      mesh,
      modeCount: 3,
      label: 'Pressure-release tube',
      boundaryConditions: [{kind: 'pressure-release', boundaryTriangles}]
    });
    checkFrequencies(
      model,
      [1, 3, 5].map(harmonic => (harmonic * soundSpeed) / (4 * TUBE_LENGTH))
    );
    const faceNodes = getTetrahedralBoundaryFaceNodes(model.mesh);
    for (const triangle of boundaryTriangles) {
      for (const node of faceNodes.subarray(6 * triangle, 6 * triangle + 6)) {
        for (let mode = 0; mode < model.modeCount; mode++) {
          expect(model.potentialShapes[mode * model.mesh.nodeCount + node]).toBe(0);
        }
      }
    }
  });

  it('matches the duct Robin roots, opening integrals and plane-wave radiation damping', () => {
    const mesh = createTube();
    const boundaryTriangles = selectBoundaryTriangles(mesh, (_, normal) => normal[0] < -0.99);
    const area = TUBE_SIDE ** 2;
    const radius = Math.sqrt(area / Math.PI);
    const endCorrection = 0.6133 * radius;
    const wavenumbers = [0, 1, 2].map(mode => solveRobinWavenumber(mode, endCorrection));
    const model = createAcousticModalModel({
      mesh,
      modeCount: 3,
      label: 'Unflanged Robin tube',
      boundaryConditions: [{kind: 'open-end', boundaryTriangles, radius, label: 'Duct exit'}]
    });
    checkFrequencies(
      model,
      wavenumbers.map(wavenumber => (soundSpeed * wavenumber) / (2 * Math.PI))
    );
    const [opening] = model.openings;
    expect(opening.label).toBe('Duct exit');
    expect(opening.area).toBeCloseTo(area, 12);
    expect(opening.endCorrection).toBeCloseTo(endCorrection, 12);
    expect(Array.from(opening.normal)).toEqual([-1, 0, 0]);
    expect(opening.centroid[0]).toBe(0);
    expect(opening.centroid[1]).toBeCloseTo(TUBE_SIDE / 2, 12);
    expect(opening.centroid[2]).toBeCloseTo(TUBE_SIDE / 2, 12);
    const wavenumber = wavenumbers[0];
    // With x measured from the rigid end, ψ = C cos(kx) and ∫cos²(kx) dx = integral.
    // Energy normalization gives C² = c²/(ρ A integral). At the exit, Robin gives
    // cos(kL)/Δ = k sin(kL); this eliminates Δ and A from P/ω³.
    const integral = TUBE_LENGTH / 2 + Math.sin(2 * wavenumber * TUBE_LENGTH) / (4 * wavenumber);
    const expectedDamping =
      ((wavenumber * radius) ** 2 * 0.25 * Math.sin(wavenumber * TUBE_LENGTH) ** 2) /
      (2 * wavenumber * integral);
    const expectedPotentialIntegral =
      ((area * soundSpeed) / Math.sqrt(density * area * integral)) *
      Math.cos(wavenumber * TUBE_LENGTH);
    expect(Math.abs(opening.openingPotentialIntegrals[0]) / expectedPotentialIntegral).toBeCloseTo(
      1,
      3
    );
    const damping = model.dampingRatios[0];
    const dampingError = Math.abs(damping / expectedDamping - 1);
    const correctedFrequency = soundSpeed / (4 * (TUBE_LENGTH + endCorrection));
    console.log('Unflanged radiation', {
      damping,
      expectedDamping,
      dampingErrorPercent: 100 * dampingError,
      qualityFactor: 1 / (2 * damping),
      endCorrectedErrorPercent: 100 * (model.frequencies[0] / correctedFrequency - 1)
    });
    expect(dampingError).toBeLessThan(0.1);
  });

  it('adds radiation from two flanged exits with a specified end correction and wall loss', () => {
    const mesh = createTube();
    const halfLength = TUBE_LENGTH / 2;
    const area = TUBE_SIDE ** 2;
    const radius = Math.sqrt(area / Math.PI);
    const endCorrection = 0.02;
    const additionalDampingRatio = 0.002;
    const fluid = {soundSpeed: 320, density: 1.5};
    const model = createAcousticModalModel({
      mesh,
      fluid,
      modeCount: 1,
      label: 'Two flanged Robin exits',
      additionalDampingRatio,
      boundaryConditions: [-1, 1].map(direction => ({
        kind: 'open-end',
        flange: 'flanged',
        boundaryTriangles: selectBoundaryTriangles(
          mesh,
          (_, normal) => direction * normal[0] > 0.99
        ),
        radius,
        endCorrection
      }))
    });
    // The symmetric fundamental has zero normal derivative at the center. It reduces to two
    // identical Robin tubes of half the length, each with half the total modal energy.
    const wavenumber = solveRobinWavenumber(0, endCorrection, halfLength);
    checkFrequencies(model, [(fluid.soundSpeed * wavenumber) / (2 * Math.PI)]);
    const halfIntegral = halfLength / 2 + Math.sin(2 * wavenumber * halfLength) / (4 * wavenumber);
    const radiation =
      ((wavenumber * radius) ** 2 * 0.5 * Math.sin(wavenumber * halfLength) ** 2) /
      (2 * wavenumber * halfIntegral);
    expect(model.dampingRatios[0]).toBeCloseTo(additionalDampingRatio + radiation, 6);
    expect(model.openings.map(opening => opening.endCorrection)).toEqual([
      endCorrection,
      endCorrection
    ]);
    const expectedIntegral =
      (area * fluid.soundSpeed * Math.cos(wavenumber * halfLength)) /
      Math.sqrt(fluid.density * area * 2 * halfIntegral);
    for (const opening of model.openings) {
      expect(Math.abs(opening.openingPotentialIntegrals[0]) / expectedIntegral).toBeCloseTo(1, 3);
    }
    const transferred = structuredClone(model);
    expect(transferred).toEqual(model);
  });

  it('matches the first eight rigid-box modes including multiplicity', () => {
    const size = [0.3, 0.2, 0.15] as const;
    const mesh = createBoxTetrahedralMesh({size, divisions: [6, 5, 4]});
    const references: number[] = [];
    for (let orderX = 0; orderX <= 3; orderX++) {
      for (let orderY = 0; orderY <= 3; orderY++) {
        for (let orderZ = 0; orderZ <= 3; orderZ++) {
          references.push(
            (soundSpeed / 2) * Math.hypot(orderX / size[0], orderY / size[1], orderZ / size[2])
          );
        }
      }
    }
    references.sort((first, second) => first - second);
    const model = createAcousticModalModel({mesh, modeCount: 8, label: 'Rigid rectangular box'});
    checkFrequencies(model, references.slice(0, 8));
  });

  it('resolves the Helmholtz resonance and nearly uniform bulk-cavity pressure', () => {
    const side = 0.02;
    const neckLength = 0.03;
    const cavitySide = 0.1;
    const horizontal = Float64Array.of(0, 0.02, 0.034, 0.04, 0.05, 0.06, 0.066, 0.08, cavitySide);
    const vertical = Float64Array.of(
      0,
      0.024,
      0.048,
      0.07,
      0.084,
      0.094,
      cavitySide,
      0.11,
      0.12,
      cavitySide + neckLength
    );
    const {mesh} = createStructuredGridTetrahedralMesh({
      divisions: [8, 8, 9],
      axisCoordinates: [horizontal, horizontal, vertical],
      includeCell: (indexX, indexY, indexZ) =>
        indexZ < 6 || (indexX >= 3 && indexX < 5 && indexY >= 3 && indexY < 5)
    });
    const exit = selectBoundaryTriangles(
      mesh,
      (centroid, normal) =>
        normal[2] > 0.99 && Math.abs(centroid[2] - cavitySide - neckLength) < 1e-12
    );
    const radius = side / Math.sqrt(Math.PI);
    const model = createAcousticModalModel({
      mesh,
      modeCount: 1,
      label: 'Helmholtz resonator',
      boundaryConditions: [{kind: 'open-end', flange: 'flanged', boundaryTriangles: exit, radius}]
    });
    // The lumped reference assumes uniform cavity pressure and an equivalent circular neck,
    // with a flanged low-frequency correction at each end. FEM models the inner junction directly.
    const effectiveLength = neckLength + 2 * 0.8216 * radius;
    const predicted =
      (soundSpeed / (2 * Math.PI)) * Math.sqrt(side ** 2 / (cavitySide ** 3 * effectiveLength));
    checkFrequencies(model, [predicted], 0.06);
    expect(model.openings[0].endCorrection).toBeCloseTo(0.8216 * radius, 12);
    const bulkPressure = model.potentialShapes.filter(
      (_, node) => model.mesh.nodePositions[3 * node + 2] < 0.08
    );
    const mean = bulkPressure.reduce((sum, value) => sum + value, 0) / bulkPressure.length;
    const deviation = bulkPressure.reduce(
      (maximum, value) => Math.max(maximum, Math.abs(value / mean - 1)),
      0
    );
    console.log('Helmholtz bulk pressure max deviation from mean (%)', 100 * deviation);
    expect(deviation).toBeLessThan(0.1);
  });

  it('improves the third positive rigid-tube mode with T10 on the same cells', () => {
    const mesh = createTube(8);
    const modelLinear = createAcousticModalModel({
      mesh,
      elementOrder: 'linear',
      modeCount: 4,
      label: 'Coarse tube, T4'
    });
    const modelQuadratic = createAcousticModalModel({
      mesh,
      modeCount: 4,
      label: 'Coarse tube, T10'
    });
    const references = [0, 1, 2, 3].map(mode => (mode * soundSpeed) / (2 * TUBE_LENGTH));
    checkFrequencies(modelLinear, references, 0.1);
    checkFrequencies(modelQuadratic, references);
    expect(Math.abs(modelQuadratic.frequencies[3] - references[3])).toBeLessThan(
      Math.abs(modelLinear.frequencies[3] - references[3])
    );
  });
});
