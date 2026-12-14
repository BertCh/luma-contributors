// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {selectBoundaryTriangles} from '../../../src/modal-analysis/instrument-geometry/boundary-selection';
import {createDiskTriangleMesh} from '../../../src/modal-analysis/instrument-geometry/disk-triangle-mesh';
import {solveGeneralizedSymmetricEigenproblem} from '../../../src/modal-analysis/linear-algebra/dense-matrix';
import {
  computeSparseEigenResidualNorm,
  convertSparseToDense
} from '../../../src/modal-analysis/linear-algebra/sparse-matrix';
import {MATERIALS} from '../../../src/modal-analysis/materials';
import {computeBaffledMembraneAddedMass} from '../../../src/modal-analysis/membrane-modes';
import {createBoxTetrahedralMesh} from '../../../src/modal-analysis/mesh/tetrahedral-box';
import {createCylinderTetrahedralMesh} from '../../../src/modal-analysis/mesh/tetrahedral-cylinder';
import {computeTetrahedralMeshVolume} from '../../../src/modal-analysis/mesh/tetrahedral-mesh';
import type {Vector3Tuple} from '../../../src/modal-analysis/modal-model';
import {assembleAcousticMatrices} from '../../../src/modal-analysis/structural-acoustic/acoustic-elements';
import {createAcousticModalModel} from '../../../src/modal-analysis/structural-acoustic/acoustic-modal-model';
import {
  computeCoupledListenerCoefficients,
  createCoupledModalSystem,
  type CoupledModalSystem
} from '../../../src/modal-analysis/structural-acoustic/coupled-modal-system';
import {createMembraneStructuralPart} from '../../../src/modal-analysis/structural-acoustic/membrane-finite-element';
import {computeSkewSymmetricSchurDecomposition} from '../../../src/modal-analysis/structural-acoustic/skew-symmetric-decomposition';
import {
  AIR_AT_20_CELSIUS,
  type AcousticModalModel,
  type StructuralModalPart
} from '../../../src/modal-analysis/structural-acoustic/structural-acoustic-types';
import {
  createSolidStructuralPart,
  selectSurfaceSamples
} from '../../../src/modal-analysis/structural-acoustic/structural-parts';

const RADIUS = 0.2;
const TENSION = 2000;
const SURFACE_DENSITY = 0.25;
const ANGULAR_SCALE = 2 * Math.PI;
// DLMF §10.75, first root of J_0.
const FIRST_BESSEL_ROOT = 2.404825557695773;

function multiplyMatrixVector(matrix: Float64Array, vector: Float64Array): Float64Array {
  return vector.map((_, row) =>
    vector.reduce((sum, value, column) => sum + matrix[row * vector.length + column] * value, 0)
  );
}

function computeDot(first: Float64Array, second: Float64Array): number {
  return first.reduce((sum, value, index) => sum + value * second[index], 0);
}

function verifySchur(matrix: Float64Array, size: number, expected?: number[]) {
  const {frequencies, pairVectors, nullVectors, maximumResidual} =
    computeSkewSymmetricSchurDecomposition(matrix, size);
  const vectors = new Float64Array(size ** 2);
  vectors.set(pairVectors);
  vectors.set(nullVectors, pairVectors.length);
  expect(pairVectors.length + nullVectors.length).toBe(vectors.length);
  if (expected) {
    expect(frequencies.length).toBe(expected.length);
    frequencies.forEach((frequency, index) => expect(frequency).toBeCloseTo(expected[index], 10));
  }
  for (let row = 0; row < size; row++) {
    const first = vectors.subarray(row * size, (row + 1) * size);
    for (let column = 0; column <= row; column++) {
      const second = vectors.subarray(column * size, (column + 1) * size);
      expect(computeDot(first, second)).toBeCloseTo(Number(row === column), 12);
    }
    const product = multiplyMatrixVector(matrix, first);
    const paired = row < 2 * frequencies.length;
    const partner = row % 2 ? row - 1 : row + 1;
    const sign = row % 2 ? -1 : 1;
    for (let entry = 0; entry < size; entry++) {
      expect(product[entry]).toBeCloseTo(
        paired ? sign * frequencies[Math.floor(row / 2)] * vectors[partner * size + entry] : 0,
        10
      );
    }
  }
  expect(maximumResidual).toBeLessThan(1e-10);
  console.log('Skew Schur', {size, frequencies: [...frequencies], maximumResidual});
  return frequencies;
}

test('resolves known, repeated, clustered and random skew spectra', () => {
  verifySchur(Float64Array.of(0, 3, -3, 0), 2, [3]);
  verifySchur(Float64Array.of(0, 0, 5, 0, 0, 0, 0, 2, -5, 0, 0, 0, 0, -2, 0, 0), 4, [2, 5]);
  // Two coupled pairs in rotated coordinates, both with ω = sqrt(3² + 4²), plus a null row.
  verifySchur(
    Float64Array.of(0, 3, 4, 0, 0, -3, 0, 0, 4, 0, -4, 0, 0, -3, 0, 0, -4, 3, 0, 0, 0, 0, 0, 0, 0),
    5,
    [5, 5]
  );
  verifySchur(Float64Array.of(0, 2, 0, 0, -2, 0, 0, 0, 0, 0, 0, 2 + 1e-9, 0, 0, -2 - 1e-9, 0), 4, [
    2,
    2 + 1e-9
  ]);
  verifySchur(new Float64Array(9), 3, []);
  verifySchur(new Float64Array(0), 0, []);
  const slow = computeSkewSymmetricSchurDecomposition(Float64Array.of(0, 0.25, -0.25, 0), 2, {
    zeroFrequencyTolerance: 0.5
  });
  expect(slow.frequencies.length).toBe(0);
  expect(slow.nullVectors.length).toBe(4);
  expect(slow.maximumResidual).toBeCloseTo(0.25, 13);
  // For arbitrary real skew A, tr(AᵀA) = 2 Σ ω². Odd sizes also have a null direction.
  let seed = 733;
  for (const size of [8, 13]) {
    const matrix = new Float64Array(size ** 2);
    for (let row = 0; row < size; row++) {
      for (let column = row + 1; column < size; column++) {
        seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
        const value = 2 * (seed / 2 ** 32) - 1;
        matrix[row * size + column] = value;
        matrix[column * size + row] = -value;
      }
    }
    const frequencies = verifySchur(matrix, size);
    expect(frequencies.length).toBe(Math.floor(size / 2));
    expect(2 * computeDot(frequencies, frequencies)).toBeCloseTo(computeDot(matrix, matrix), 10);
  }
});

function createMembrane(elevation: number, modeCount: number) {
  return createMembraneStructuralPart({
    mesh: createDiskTriangleMesh({radius: RADIUS, ringCount: 5}),
    tension: TENSION,
    surfaceDensity: SURFACE_DENSITY,
    elevation,
    modeCount,
    lossFactor: 0,
    label: 'Fixed disk'
  });
}

function createRigidCylinder(depth: number, modeCount: number) {
  return createAcousticModalModel({
    mesh: createRigidCylinderMesh(depth),
    elementOrder: 'linear',
    modeCount
  });
}

function createRigidCylinderMesh(depth: number) {
  return createCylinderTetrahedralMesh({
    radius: RADIUS,
    height: depth,
    radialDivisions: 3,
    angularDivisions: 30,
    heightDivisions: 4
  });
}

function solveDenseRigidCylinder(depth: number, modeCount: number): AcousticModalModel {
  const start = performance.now();
  const mesh = createRigidCylinderMesh(depth);
  const {stiffness, volumeMass, degreeCount} = assembleAcousticMatrices(mesh);
  const fluid = AIR_AT_20_CELSIUS;
  const potentialMass = {
    ...volumeMass,
    values: volumeMass.values.map(value => (value * fluid.density) / fluid.soundSpeed ** 2)
  };
  const mass = convertSparseToDense(potentialMass);
  const weightedStiffness = convertSparseToDense(stiffness).map(value => value * fluid.density);
  const assemblySeconds = (performance.now() - start) / 1000;
  // A dense solve gives nested subspaces of the same T4 cavity without restarting shift-invert
  // Lanczos near the top of the discrete spectrum. The Neumann constant mode is exactly zero.
  const {eigenvalues, eigenvectors} = solveGeneralizedSymmetricEigenproblem(
    weightedStiffness,
    mass,
    degreeCount
  );
  expect(Math.abs(eigenvalues[0] / eigenvalues[1])).toBeLessThan(1e-11);
  const eigenSolveSeconds = (performance.now() - start) / 1000 - assemblySeconds;
  const potentialShapes = Float64Array.from(
    {length: degreeCount * modeCount},
    (_, entry) =>
      eigenvectors[(entry % degreeCount) * degreeCount + Math.floor(entry / degreeCount)]
  );
  let maximumResidualNorm = 0;
  for (let mode = 1; mode < modeCount; mode++) {
    maximumResidualNorm = Math.max(
      maximumResidualNorm,
      computeSparseEigenResidualNorm(
        stiffness,
        potentialMass,
        potentialShapes.subarray(mode * degreeCount, (mode + 1) * degreeCount),
        eigenvalues[mode] / fluid.density
      )
    );
  }
  expect(maximumResidualNorm).toBeLessThan(1e-10);
  return {
    mesh,
    fluid,
    modeCount,
    frequencies: eigenvalues
      .slice(0, modeCount)
      .map((value, mode) => (mode === 0 ? 0 : Math.sqrt(value) / ANGULAR_SCALE)),
    dampingRatios: new Float64Array(modeCount),
    openings: [],
    potentialShapes,
    statistics: {
      degreeCount,
      nodeCount: mesh.nodeCount,
      elementCount: mesh.elementCount,
      assemblySeconds,
      eigenSolveSeconds,
      maximumResidualNorm
    }
  };
}

function selectFace(part: StructuralModalPart, normal: number) {
  return selectSurfaceSamples(part.surface, (_, direction) => direction[2] === normal);
}

function computeCoupledPart(part: StructuralModalPart, fluid: AcousticModalModel, normal: number) {
  return createCoupledModalSystem({
    parts: [part],
    fluids: [fluid],
    interfaces: [{partIndex: 0, fluidIndex: 0, surfaceSampleIndices: selectFace(part, normal)}]
  });
}

function computeComplianceFrequency(
  part: StructuralModalPart,
  fluid: AcousticModalModel,
  normal: number
) {
  const {density, soundSpeed} = fluid.fluid;
  const volume = computeTetrahedralMeshVolume(fluid.mesh);
  const displacementIntegral = selectFace(part, normal).reduce(
    (sum, sample) =>
      sum +
      part.surface.areas[sample] *
        part.surface.normalDisplacements[sample * part.surface.modeCount],
    0
  );
  return (
    Math.hypot(
      ANGULAR_SCALE * part.modal.frequencies[0],
      Math.sqrt(density / volume) * soundSpeed * displacementIntegral
    ) / ANGULAR_SCALE
  );
}

function findDominantMode(system: CoupledModalSystem, structuralMode: number): number {
  let strongest = -1;
  for (let mode = 0; mode < system.modeCount; mode++) {
    if (
      system.dominantUncoupledModes[mode] === structuralMode &&
      (strongest < 0 ||
        system.structuralEnergyFractions[mode] > system.structuralEnergyFractions[strongest])
    ) {
      strongest = mode;
    }
  }
  expect(strongest).toBeGreaterThanOrEqual(0);
  return strongest;
}

function limitAcousticBasis(fluid: AcousticModalModel, modeCount: number): AcousticModalModel {
  return {
    ...fluid,
    modeCount,
    frequencies: fluid.frequencies.slice(0, modeCount),
    dampingRatios: fluid.dampingRatios.slice(0, modeCount),
    potentialShapes: fluid.potentialShapes.slice(0, fluid.mesh.nodeCount * modeCount)
  };
}

test('conserves energy and recovers uncoupled modes and first-order decay', () => {
  const part = createMembrane(0.3, 1);
  const fluid = createRigidCylinder(0.3, 1);
  const uncoupled = createCoupledModalSystem({parts: [part], fluids: [fluid], interfaces: []});
  expect(uncoupled.frequencies[0]).toBeCloseTo(part.modal.frequencies[0], 10);
  const system = computeCoupledPart(part, fluid, -1);
  expect(system.stateSize).toBe(3);
  expect(system.modeCount).toBe(1);
  expect(system.dampingRatios[0]).toBe(0);
  expect(structuredClone(system)).toEqual(system);

  const structuralAngularFrequency = ANGULAR_SCALE * part.modal.frequencies[0];
  const coupling = system.couplingMatrix[0];
  const matrix = Float64Array.of(
    0,
    coupling,
    -structuralAngularFrequency,
    -coupling,
    0,
    0,
    structuralAngularFrequency,
    0,
    0
  );
  for (let row = 0; row < 3; row++) {
    for (let column = 0; column < 3; column++) {
      expect(Math.abs(matrix[3 * row + column] + matrix[3 * column + row])).toBeLessThan(1e-12);
    }
  }
  const angularFrequency = Math.hypot(structuralAngularFrequency, coupling);
  expect(system.frequencies[0]).toBeCloseTo(angularFrequency / ANGULAR_SCALE, 10);
  const first = system.modeStateVectors.subarray(0, 3);
  const second = system.modeStateVectors.subarray(3, 6);
  for (const [vector, partner, sign] of [
    [first, second, 1],
    [second, first, -1]
  ] as const) {
    multiplyMatrixVector(matrix, vector).forEach((value, index) => {
      expect(value).toBeCloseTo(sign * angularFrequency * partner[index], 10);
    });
  }
  let state = Float64Array.of(0.4, -0.2, 0.7);
  const initialEnergy = computeDot(state, state) / 2;
  const step = 0.01 / angularFrequency;
  for (let tick = 0; tick < 1000; tick++) {
    const firstSlope = multiplyMatrixVector(matrix, state);
    const secondSlope = multiplyMatrixVector(
      matrix,
      state.map((value, row) => value + (step * firstSlope[row]) / 2)
    );
    const thirdSlope = multiplyMatrixVector(
      matrix,
      state.map((value, row) => value + (step * secondSlope[row]) / 2)
    );
    const fourthSlope = multiplyMatrixVector(
      matrix,
      state.map((value, row) => value + step * thirdSlope[row])
    );
    state = state.map(
      (value, row) =>
        value +
        (step * (firstSlope[row] + 2 * secondSlope[row] + 2 * thirdSlope[row] + fourthSlope[row])) /
          6
    );
  }
  const energyError = Math.abs(computeDot(state, state) / (2 * initialEnergy) - 1);
  expect(energyError).toBeLessThan(2e-11);
  // q̇ obeys q̇'' + 2ζω_s q̇' + (ω_s²+Γ²) q̇ = 0 when the fluid is compliance only.
  part.modal.dampingRatios[0] = 0.012;
  const damped = computeCoupledPart(part, fluid, -1);
  expect(damped.dampingRatios[0]).toBeCloseTo(
    (0.012 * structuralAngularFrequency) / angularFrequency,
    13
  );
  console.log('Energy relative drift and predicted damping', energyError, damped.dampingRatios[0]);
});

test('matches closed-cylinder compression and preserves the zero-volume membrane pair in the compliance limit', () => {
  for (const depth of [0.15, 0.3, 0.6]) {
    const start = performance.now();
    const part = createMembrane(depth, 6);
    const fluid = createRigidCylinder(depth, 1);
    const system = computeCoupledPart(part, fluid, -1);
    const frequency = system.frequencies[findDominantMode(system, 0)];
    const prediction = computeComplianceFrequency(part, fluid, -1);
    // Integrating J_0 over the disk and normalizing by areal mass gives
    // ∫w = 2√π a / (j_01 √σ). The continuum cylinder volume is πa²h.
    const analyticFrequency =
      Math.hypot(
        (FIRST_BESSEL_ROOT * Math.sqrt(TENSION / SURFACE_DENSITY)) / RADIUS,
        ((2 * AIR_AT_20_CELSIUS.soundSpeed) / FIRST_BESSEL_ROOT) *
          Math.sqrt(AIR_AT_20_CELSIUS.density / (SURFACE_DENSITY * depth))
      ) / ANGULAR_SCALE;
    const pairShifts = [1, 2].map(
      mode => system.frequencies[findDominantMode(system, mode)] / part.modal.frequencies[mode] - 1
    );
    console.log('Closed cylinder', {
      depth,
      frequency,
      prediction,
      analyticFrequency,
      pairShifts,
      ratioBefore: part.modal.frequencies[5] / part.modal.frequencies[0],
      ratioAfter: system.frequencies[findDominantMode(system, 5)] / frequency,
      degrees: [part.statistics.degreeCount, fluid.statistics.degreeCount],
      eigenSeconds: [part.statistics.eigenSolveSeconds, fluid.statistics.eigenSolveSeconds],
      totalSeconds: (performance.now() - start) / 1000
    });
    if (depth === 0.3) {
      expect(Math.abs(frequency / prediction - 1)).toBeLessThan(0.02);
      expect(Math.abs(frequency / analyticFrequency - 1)).toBeLessThan(0.02);
      expect(Math.max(...pairShifts.map(Math.abs))).toBeLessThan(0.02);
    }
  }
});

test('resolves increasing fluid bases and radiates through the exposed membrane face', () => {
  const depth = 0.3;
  const part = createMembrane(depth, 6);
  const counts = [1, 16, 60, 120, 180, 240];
  const fluid = solveDenseRigidCylinder(depth, counts[counts.length - 1]);
  const systems = counts.map(count =>
    computeCoupledPart(part, limitAcousticBasis(fluid, count), -1)
  );
  const fundamentals = systems.map(system => system.frequencies[findDominantMode(system, 0)]);
  for (let index = 1; index < counts.length; index++) {
    expect(fundamentals[index]).toBeLessThanOrEqual(fundamentals[index - 1] + 1e-9);
  }
  const last = counts.length - 1;
  console.log('Nested acoustic bases (Hz)', counts, fundamentals);
  expect(1 - fundamentals[last] / fundamentals[last - 1]).toBeLessThan(0.005);
  const system = systems[last];
  const fundamental = findDominantMode(system, 0);
  const diametral = findDominantMode(system, 1);
  const {radiation} = system;
  const monopole = Math.hypot(
    ...radiation.volumeVelocities.subarray(2 * fundamental, 2 * fundamental + 2)
  );
  const diametralMonopole = Math.hypot(
    ...radiation.volumeVelocities.subarray(2 * diametral, 2 * diametral + 2)
  );
  const dipole = Math.hypot(...radiation.dipoleMoments.subarray(6 * diametral, 6 * diametral + 6));
  expect(monopole).toBeGreaterThan(0.05);
  expect(diametralMonopole / monopole).toBeLessThan(0.01);
  expect(dipole).toBeGreaterThan(0.005);
  const [centerX, centerY, centerZ] = radiation.centroid;
  const closer = computeCoupledListenerCoefficients(system, {
    position: [centerX + 2, centerY, centerZ]
  });
  const farther = computeCoupledListenerCoefficients(system, {
    position: [centerX + 4, centerY, centerZ]
  });
  expect(Math.hypot(closer[2 * fundamental], closer[2 * fundamental + 1])).toBeGreaterThan(1);
  closer.forEach((value, phase) => expect(value).toBeCloseTo(2 * farther[phase], 12));
  console.log('Fluid basis and radiation', {
    counts,
    fundamentals,
    monopole,
    diametralMonopole,
    dipole,
    fullBasisComplianceError: fundamentals[last] / computeComplianceFrequency(part, fluid, -1) - 1,
    fullBasisPairShifts: [1, 2].map(
      mode => system.frequencies[findDominantMode(system, mode)] / part.modal.frequencies[mode] - 1
    ),
    acousticEigenSeconds: fluid.statistics.eigenSolveSeconds
  });
}, 20_000);

test('loads a membrane with positive added mass in a pressure-release exterior domain', () => {
  const start = performance.now();
  const part = createMembrane(0, 6);
  const height = 0.4;
  const mesh = createCylinderTetrahedralMesh({
    radius: 0.4,
    height,
    radialDivisions: 6,
    angularDivisions: 30,
    heightDivisions: 6
  });
  const pressureRelease = selectBoundaryTriangles(
    mesh,
    (centroid, normal) => centroid[2] > 0 && normal[2] > -0.5
  );
  const fluid = createAcousticModalModel({
    mesh,
    elementOrder: 'linear',
    modeCount: 54,
    boundaryConditions: [{kind: 'pressure-release', boundaryTriangles: pressureRelease}]
  });
  const system = computeCoupledPart(part, fluid, 1);
  const vacuum = part.modal.frequencies[0];
  const loaded = system.frequencies[findDominantMode(system, 0)];
  const addedMass = computeBaffledMembraneAddedMass(
    RADIUS,
    fluid.fluid.density,
    0,
    FIRST_BESSEL_ROOT
  );
  const baffled = vacuum / Math.sqrt(1 + addedMass / SURFACE_DENSITY);
  // The low-frequency infinite rigid baffle formula lacks the truncation, pressure-release
  // sides/top and discrete fluid basis of the finite compressible exterior.
  const shiftRatio = (vacuum - loaded) / (vacuum - baffled);
  console.log('Mass loading', {
    vacuum,
    loaded,
    baffled,
    shiftRatio,
    addedMass,
    degrees: fluid.statistics.degreeCount,
    eigenSeconds: fluid.statistics.eigenSolveSeconds,
    totalSeconds: (performance.now() - start) / 1000
  });
  expect(loaded).toBeLessThan(vacuum);
  expect(shiftRatio).toBeGreaterThan(0.5);
  expect(shiftRatio).toBeLessThan(2);
});

test('matches uniform compression for a clamped T10 aluminium plate over a rigid cavity', () => {
  const start = performance.now();
  const edge = 0.2;
  const mesh = createBoxTetrahedralMesh({size: [edge, edge, 0.002], divisions: [8, 8, 1]});
  const fixedNodes = Uint32Array.from(
    Array.from({length: mesh.nodeCount}, (_, node) => node).filter(node => {
      const [x, y] = mesh.nodePositions.subarray(3 * node, 3 * node + 2);
      return x === 0 || x === edge || y === 0 || y === edge;
    })
  );
  const part = createSolidStructuralPart({
    mesh,
    fixedNodes,
    material: MATERIALS.aluminium,
    modeCount: 5,
    eigenOptions: {lanczosVectorCount: 100},
    includeRadiationDamping: false,
    label: 'Clamped plate'
  });
  const depth = 0.05;
  const fluid = createAcousticModalModel({
    mesh: createBoxTetrahedralMesh({
      size: [edge, edge, depth],
      divisions: [5, 5, 2],
      origin: [0, 0, -depth]
    }),
    modeCount: 10
  });
  const system = computeCoupledPart(part, fluid, -1);
  const coupled = system.frequencies[findDominantMode(system, 0)];
  const prediction = computeComplianceFrequency(part, fluid, -1);
  const seconds = (performance.now() - start) / 1000;
  console.log('Plate-backed cavity', {
    vacuum: part.modal.frequencies[0],
    coupled,
    prediction,
    relativeError: coupled / prediction - 1,
    degrees: [part.statistics.degreeCount, fluid.statistics.degreeCount],
    eigenSeconds: [part.statistics.eigenSolveSeconds, fluid.statistics.eigenSolveSeconds],
    seconds
  });
  expect(coupled).toBeGreaterThan(part.modal.frequencies[0]);
  expect(Math.abs(coupled / prediction - 1)).toBeLessThan(0.03);
  expect(seconds).toBeLessThan(20);
}, 20_000);

function createOpenBox(length: number, offset: number) {
  const mesh = createBoxTetrahedralMesh({
    size: [0.4, 0.4, length],
    divisions: [4, 4, 3],
    origin: [offset - 0.2, -0.2, 0]
  });
  const outlet = selectBoundaryTriangles(mesh, (_, normal) => normal[2] > 0.99);
  return createAcousticModalModel({
    mesh,
    modeCount: 1,
    boundaryConditions: [{kind: 'open-end', boundaryTriangles: outlet, radius: 0.2}]
  });
}

test('solves the analytic two-oscillator frequency polynomial and stacks independent interfaces', () => {
  const part = createMembrane(0, 1);
  const otherPart = createMembrane(0, 2);
  const fluid = createOpenBox(0.4, 0);
  const cavity = createRigidCylinder(0.3, 1);
  const wetted = selectFace(part, 1);
  const assembled = createCoupledModalSystem({
    parts: [part],
    fluids: [fluid],
    interfaces: [
      {partIndex: 0, fluidIndex: 0, surfaceSampleIndices: wetted.slice(0, wetted.length / 2)},
      {partIndex: 0, fluidIndex: 0, surfaceSampleIndices: wetted.slice(wetted.length / 2)}
    ]
  });
  const structuralSquared = (ANGULAR_SCALE * part.modal.frequencies[0]) ** 2;
  const acousticSquared = (ANGULAR_SCALE * fluid.frequencies[0]) ** 2;
  const sum = structuralSquared + acousticSquared + assembled.couplingMatrix[0] ** 2;
  const product = structuralSquared * acousticSquared;
  // Elimination of the harmonic potential and displacement gives
  // (ω_s² − ω²)(ω_f² − ω²) − Γ² ω² = 0.
  const upper = (sum + Math.sqrt(sum ** 2 - 4 * product)) / 2;
  expect(assembled.frequencies[0]).toBeCloseTo(Math.sqrt(product / upper) / ANGULAR_SCALE, 10);
  expect(assembled.frequencies[1]).toBeCloseTo(Math.sqrt(upper) / ANGULAR_SCALE, 10);
  expect(assembled.frequencies[0]).toBeLessThan(part.modal.frequencies[0]);
  expect(
    assembled.structuralEnergyFractions[0] + assembled.structuralEnergyFractions[1]
  ).toBeCloseTo(1, 13);
  const isolated = computeCoupledPart(otherPart, cavity, -1);
  const stacked = createCoupledModalSystem({
    parts: [part, otherPart],
    fluids: [fluid, cavity],
    interfaces: [
      {partIndex: 0, fluidIndex: 0, surfaceSampleIndices: wetted},
      {partIndex: 1, fluidIndex: 1, surfaceSampleIndices: selectFace(otherPart, -1)}
    ],
    maximumModeCount: 2,
    maximumFrequency: (assembled.frequencies[0] + isolated.frequencies[0]) / 2
  });
  expect([...stacked.partModeOffsets]).toEqual([0, 1, 3]);
  expect([...stacked.fluidModeOffsets]).toEqual([0, 1, 2]);
  expect(stacked.couplingMatrix[0]).toBeCloseTo(assembled.couplingMatrix[0], 10);
  expect(stacked.couplingMatrix[3]).toBeCloseTo(isolated.couplingMatrix[0], 10);
  expect(stacked.couplingMatrix[5]).toBeCloseTo(isolated.couplingMatrix[1], 10);
  expect([stacked.couplingMatrix[1], stacked.couplingMatrix[2], stacked.couplingMatrix[4]]).toEqual(
    [0, 0, 0]
  );
  expect(stacked.modeCount).toBe(1);
  expect(stacked.frequencies[0]).toBeCloseTo(assembled.frequencies[0], 10);
  expect(stacked.modeStateVectors.length).toBe(2 * stacked.stateSize);
  console.log('Two positive oscillators (Hz)', [...assembled.frequencies]);
});

test('radiates signed opening flow and its offset moment in the documented rotation convention', () => {
  const fluids = [createOpenBox(0.4, 0), createOpenBox(0.6, 1)];
  const system = createCoupledModalSystem({parts: [], fluids, interfaces: []});
  const mode = 0;
  const fluid = fluids[1];
  const {openingPotentialIntegrals, centroid, endCorrection} = fluid.openings[0];
  const angularFrequency = ANGULAR_SCALE * fluid.frequencies[0];
  expect(system.frequencies[mode]).toBeCloseTo(fluid.frequencies[0], 10);
  expect(system.dominantUncoupledModes[mode]).toBe(1);
  expect(system.structuralEnergyFractions[mode]).toBe(0);
  const distance = 3;
  const [centerX, centerY, centerZ] = system.radiation.centroid;
  const listener = {position: [centerX + distance, centerY, centerZ] as const};
  const coefficients = computeCoupledListenerCoefficients(system, listener);
  const flowPerPosition = -openingPotentialIntegrals[0] / (endCorrection * angularFrequency);
  expect(Math.abs(flowPerPosition)).toBeGreaterThan(0.01);
  const area = fluid.openings[0].area;
  const otherOpening = fluids[0].openings[0];
  expect(centerX).toBeCloseTo(
    (area * centroid[0] + otherOpening.area * otherOpening.centroid[0]) /
      (area + otherOpening.area),
    12
  );
  for (let phase = 0; phase < 2; phase++) {
    // State is [ṙ_0, ṙ_1, ω_0 r_0, ω_1 r_1]. Since U is proportional
    // to r_1, U̇ is proportional to ṙ_1, Ü to −ω_1² r_1 and U⃛ to −ω_1² U̇.
    const state = system.modeStateVectors.subarray(phase * system.stateSize);
    const flow = flowPerPosition * state[3];
    const lever = centroid[0] - centerX;
    const moment = lever * flow;
    const flowDerivative = angularFrequency * flowPerPosition * state[1];
    const projectedPhase = (angularFrequency * lever) / AIR_AT_20_CELSIUS.soundSpeed;
    expect(system.radiation.volumeVelocities[phase]).toBeCloseTo(flow, 12);
    expect(system.radiation.dipoleMoments[3 * phase]).toBeCloseTo(moment, 12);
    expect(coefficients[phase]).toBeCloseTo(
      (AIR_AT_20_CELSIUS.density / (4 * Math.PI * distance)) *
        (flowDerivative * (1 - projectedPhase ** 2 / 2) -
          (angularFrequency ** 2 * moment) / AIR_AT_20_CELSIUS.soundSpeed),
      10
    );
  }
  console.log('Opening radiation (Pa per unit state amplitude)', [...coefficients]);
});

function createPointSourceSystem(
  positions: Vector3Tuple[],
  flows: number[],
  angularFrequency: number
): CoupledModalSystem {
  return createCoupledModalSystem({
    parts: [
      {
        label: 'Synthetic point sources',
        modal: {
          modeCount: 1,
          frequencies: Float64Array.of(angularFrequency / ANGULAR_SCALE),
          dampingRatios: Float64Array.of(0),
          vertexCount: 0,
          vertexPositions: new Float32Array(0),
          modeShapes: new Float32Array(0),
          radiationWeights: Float64Array.of(0)
        },
        surface: {
          sampleCount: positions.length,
          modeCount: 1,
          positions: Float64Array.from(positions.flat()),
          normals: Float64Array.from(positions.flatMap(() => [0, 0, 1])),
          areas: new Float64Array(positions.length).fill(1),
          normalDisplacements: Float64Array.from(flows)
        },
        statistics: {degreeCount: 1, eigenSolveSeconds: 0, assemblySeconds: 0}
      }
    ],
    fluids: [],
    interfaces: []
  });
}

function computeExactPointSourcePressure(
  positions: Vector3Tuple[],
  flowPhases: readonly (readonly [number, number])[],
  listenerPosition: Vector3Tuple,
  angularFrequency: number
): Float64Array {
  const {density, soundSpeed} = AIR_AT_20_CELSIUS;
  // All fixtures are centred at the origin. Remove the common delay from the
  // exact spherical Green's function. U(t) = Re[(U_e − i U_f) exp(iωt)].
  const distance = Math.hypot(...listenerPosition);
  const pressure = new Float64Array(2);
  positions.forEach(([x, y, z], source) => {
    const sourceDistance = Math.hypot(
      listenerPosition[0] - x,
      listenerPosition[1] - y,
      listenerPosition[2] - z
    );
    const angle = (angularFrequency / soundSpeed) * (distance - sourceDistance);
    const scale = (density * angularFrequency) / (4 * Math.PI * sourceDistance);
    const [firstFlow, secondFlow] = flowPhases[source];
    pressure[0] += scale * (secondFlow * Math.cos(angle) - firstFlow * Math.sin(angle));
    pressure[1] -= scale * (firstFlow * Math.cos(angle) + secondFlow * Math.sin(angle));
  });
  return pressure;
}

function computeRelativePressureError(actual: Float64Array, expected: Float64Array): number {
  return Math.hypot(actual[0] - expected[0], actual[1] - expected[1]) / Math.hypot(...expected);
}

test('reduces the complex far-field truncation error to third order', () => {
  const radius = 0.005;
  const positions: Vector3Tuple[] = [
    [-radius, 0, 0],
    [radius, 0, 0]
  ];
  const listener = {position: [50, 0, 0] as const};
  const flowPhases = [
    [1, -0.4],
    [0.6, 0.7]
  ] as const;
  const errors = [0.15, 0.3].map(maximumPhase => {
    const angularFrequency = (maximumPhase * AIR_AT_20_CELSIUS.soundSpeed) / radius;
    const system = createPointSourceSystem(positions, [1, 1], angularFrequency);
    const [firstSource, secondSource] = flowPhases;
    // Assign independent complex source strengths in the synthetic e,f basis.
    const volumeVelocities = Float64Array.from(
      firstSource,
      (flow, phase) => flow + secondSource[phase]
    );
    const dipoleMoments = new Float64Array(6);
    const quadrupoleMoments = new Float64Array(12);
    for (let phase = 0; phase < 2; phase++) {
      dipoleMoments[3 * phase] = radius * (secondSource[phase] - firstSource[phase]);
      quadrupoleMoments[6 * phase] = radius ** 2 * volumeVelocities[phase];
    }
    const legacyRadiation = {centroid: system.radiation.centroid, volumeVelocities, dipoleMoments};
    const radiation = {...legacyRadiation, quadrupoleMoments};
    const exact = computeExactPointSourcePressure(
      positions,
      flowPhases,
      listener.position,
      angularFrequency
    );
    const dipoleError = computeRelativePressureError(
      computeCoupledListenerCoefficients({...system, radiation: legacyRadiation}, listener),
      exact
    );
    const quadrupoleError = computeRelativePressureError(
      computeCoupledListenerCoefficients({...system, radiation}, listener),
      exact
    );
    console.log('Complex point-source pressure error', {
      maximumPhase,
      dipoleError,
      quadrupoleError
    });
    expect(quadrupoleError).toBeLessThan(dipoleError / 5);
    // Cubic Taylor remainder |phase|³/6, plus the finite-distance 1/r_s correction.
    const sourcePressure = (AIR_AT_20_CELSIUS.density * angularFrequency) / (4 * Math.PI * 50);
    const errorBound =
      (sourcePressure *
        (Math.hypot(...firstSource) + Math.hypot(...secondSource)) *
        (maximumPhase ** 3 / 6 + radius / (50 - radius))) /
      Math.hypot(...exact);
    expect(quadrupoleError).toBeLessThan(errorBound);
    return quadrupoleError;
  });
  expect(errors[1] / errors[0]).toBeGreaterThan(5);
  expect(errors[1] / errors[0]).toBeLessThan(11);
});

test('radiates the lateral quadrupole of three collinear surface sources', () => {
  const radius = 0.05;
  const direction = [2 / 3, -2 / 3, 1 / 3] as const;
  const positions: Vector3Tuple[] = [-radius, 0, radius].map(offset => [
    offset * direction[0],
    offset * direction[1],
    offset * direction[2]
  ]);
  const [directionX, directionY, directionZ] = direction;
  const listener = {position: [50 * directionX, 50 * directionY, 50 * directionZ] as const};
  const angularFrequency = (0.1 * AIR_AT_20_CELSIUS.soundSpeed) / radius;
  const flows = [1, -2, 1];
  const system = createPointSourceSystem(positions, flows, angularFrequency);
  const flowPhases = flows.map(
    flow =>
      [flow * system.modeStateVectors[0], flow * system.modeStateVectors[system.stateSize]] as const
  );
  const exact = computeExactPointSourcePressure(
    positions,
    flowPhases,
    listener.position,
    angularFrequency
  );
  const actual = computeCoupledListenerCoefficients(system, listener);
  const relativeError = computeRelativePressureError(actual, exact);
  expect(Math.hypot(...system.radiation.volumeVelocities)).toBeLessThan(1e-14);
  expect(Math.hypot(...system.radiation.dipoleMoments)).toBeLessThan(1e-14);
  console.log('Lateral quadrupole at k·size = 0.1', {
    relativeError,
    exact: [...exact],
    actual: [...actual]
  });
  expect(relativeError).toBeLessThan(0.05);
});
