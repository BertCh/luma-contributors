// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {computeSolidModesForMesh} from '../../src/modal-analysis/finite-element/solid-modal-model';
import {assembleSolidMatrices} from '../../src/modal-analysis/finite-element/tetrahedral-elements';
import {solveSparseGeneralizedEigenproblem} from '../../src/modal-analysis/linear-algebra/lanczos';
import {
  applyDirichletConstraints,
  convertSparseToDense,
  reduceSparseMatrix
} from '../../src/modal-analysis/linear-algebra/sparse-matrix';
import {createBoxTetrahedralMesh} from '../../src/modal-analysis/mesh/tetrahedral-box';
import {convertToQuadraticTetrahedralMesh} from '../../src/modal-analysis/mesh/tetrahedral-mesh';

// USDA FPL-GTR-282, Tables 5-1 and 5-2, Sitka spruce at about 12% moisture.
const MATERIAL = {
  name: 'Sitka spruce',
  density: 425,
  youngsModulus: 11e9,
  poissonRatio: 0.372,
  lossFactor: 0.008,
  orthotropic: {
    longitudinalModulus: 11e9,
    radialModulus: 0.078 * 11e9,
    tangentialModulus: 0.043 * 11e9,
    longitudinalRadialShearModulus: 0.064 * 11e9,
    longitudinalTangentialShearModulus: 0.061 * 11e9,
    radialTangentialShearModulus: 0.003 * 11e9,
    longitudinalRadialPoissonRatio: 0.372,
    longitudinalTangentialPoissonRatio: 0.467,
    radialTangentialPoissonRatio: 0.435
  }
};
const ALIGNED = {grainDirection: [1, 0, 0], radialDirection: [0, 1, 0]} as const;
const ROTATED = {grainDirection: [0, 1, 0], radialDirection: [-1, 0, 0]} as const;

function computeFreeBeamReference(
  length: number,
  height: number,
  bendingModulus: number,
  shearModulus: number
): number {
  // First free-free Euler–Bernoulli root (cosh β cos β = 1). First-order
  // Timoshenko perturbation integrates shear and rotary inertia on that mode.
  const root = 4.730040744862704;
  const coefficient = (Math.cosh(root) - Math.cos(root)) / (Math.sinh(root) - Math.sin(root));
  const integral = [0, 0, 0, 0];
  for (let sample = 0; sample < 1024; sample++) {
    const argument = (root * (sample + 0.5)) / 1024;
    const even = Math.cosh(argument) - coefficient * Math.sinh(argument);
    const odd = Math.sinh(argument) - coefficient * Math.cosh(argument);
    const oscillatoryEven = Math.cos(argument) - coefficient * Math.sin(argument);
    const oscillatoryOdd = -Math.sin(argument) - coefficient * Math.cos(argument);
    integral[0] += (even + oscillatoryEven) ** 2;
    integral[1] += (odd + oscillatoryOdd) ** 2;
    integral[2] += (even - oscillatoryEven) ** 2;
    integral[3] += (odd - oscillatoryOdd) ** 2;
  }
  const waveNumber = root / length;
  const gyrationSquared = height ** 2 / 12;
  const correction =
    waveNumber ** 2 *
    gyrationSquared *
    (((bendingModulus / ((5 / 6) * shearModulus)) * integral[3]) / integral[2] +
      integral[1] / integral[0]);
  return (
    (waveNumber ** 2 *
      Math.sqrt((bendingModulus * gyrationSquared) / MATERIAL.density) *
      (1 - correction / 2)) /
    (2 * Math.PI)
  );
}

test.each([
  16, 24
])('T10 free-free beam follows the bending modulus along and across grain with %i cells along its length', lengthDivisions => {
  const length = 0.48;
  const height = 0.012;
  const mesh = createBoxTetrahedralMesh({
    size: [length, 0.03, height],
    divisions: [lengthDivisions, 2, 1]
  });
  const elasticity = MATERIAL.orthotropic;
  const expected = [
    computeFreeBeamReference(
      length,
      height,
      elasticity.longitudinalModulus,
      elasticity.longitudinalTangentialShearModulus
    ),
    computeFreeBeamReference(
      length,
      height,
      elasticity.radialModulus,
      elasticity.radialTangentialShearModulus
    )
  ];
  const solve = (materialFrame: typeof ALIGNED | typeof ROTATED) => {
    const options = {mesh, material: MATERIAL, materialFrame, modeCount: 1};
    const result = computeSolidModesForMesh(options);
    return {
      frequency: result.frequencies[0],
      degrees: result.statistics.degreeCount,
      seconds: result.statistics.eigenSolveSeconds
    };
  };
  const measured = [solve(ALIGNED), solve(ROTATED)];
  console.log({beam: measured, expected});
  // A 0.5% window excludes using the longitudinal E across grain and
  // distinguishes the uncorrected Euler–Bernoulli rate at this slenderness.
  for (let index = 0; index < expected.length; index++) {
    expect(Math.abs(measured[index].frequency / expected[index] - 1)).toBeLessThan(0.005);
  }
}, 25000);

function computeKirchhoffFrequency(
  length: number,
  width: number,
  thickness: number,
  rotated: boolean
): number {
  // Leissa, Vibration of Plates, NASA SP-160, §9 and §10, simply supported orthotropic plate.
  const {
    longitudinalModulus,
    radialModulus,
    longitudinalRadialShearModulus,
    longitudinalRadialPoissonRatio
  } = MATERIAL.orthotropic;
  const scale =
    thickness ** 3 /
    (12 * (1 - (longitudinalRadialPoissonRatio ** 2 * radialModulus) / longitudinalModulus));
  const along = scale * longitudinalModulus;
  const across = scale * radialModulus;
  const mixed =
    scale * longitudinalRadialPoissonRatio * radialModulus +
    (longitudinalRadialShearModulus * thickness ** 3) / 6;
  return (
    (Math.PI ** 2 *
      Math.sqrt(
        ((rotated ? across : along) / length ** 4 +
          (2 * mixed) / (length * width) ** 2 +
          (rotated ? along : across) / width ** 4) /
          (MATERIAL.density * thickness)
      )) /
    (2 * Math.PI)
  );
}

test.each([
  [12, 8],
  [16, 12]
])(
  'simply supported T10 plate approaches the Kirchhoff frequency under a 90° grain rotation on %i × %i cells',
  (lengthDivisions, widthDivisions) => {
    const length = 0.24;
    const width = 0.16;
    const thickness = 0.003;
    const mesh = convertToQuadraticTetrahedralMesh(
      createBoxTetrahedralMesh({
        size: [length, width, thickness],
        divisions: [lengthDivisions, widthDivisions, 1]
      })
    );
    const constraints = new Uint8Array(3 * mesh.nodeCount);
    for (let degree = 0; degree < constraints.length; degree += 3) {
      const x = mesh.nodePositions[degree];
      const y = mesh.nodePositions[degree + 1];
      const z = mesh.nodePositions[degree + 2];
      if (x === 0 || x === length || y === 0 || y === width) constraints[degree + 2] = 1;
      // Remove three in-plane rigid motions with pins on the neutral plane.
      if (z === thickness / 2 && y === 0) {
        if (x === 0) constraints[degree] = 1;
        if (x === 0 || x === length) constraints[degree + 1] = 1;
      }
    }
    const expected = [false, true].map(rotated =>
      computeKirchhoffFrequency(length, width, thickness, rotated)
    );
    const measured = [ALIGNED, ROTATED].map(materialFrame => {
      const start = performance.now();
      const {stiffness, mass} = assembleSolidMatrices(mesh, MATERIAL, {
        elementMaterials: Array.from({length: mesh.elementCount}, () => ({materialFrame}))
      });
      const reduced = applyDirichletConstraints(stiffness, constraints);
      const result = solveSparseGeneralizedEigenproblem(
        reduced.matrix,
        reduceSparseMatrix(mass, reduced.keptDegrees),
        {
          modeCount: 1,
          shift: 0
        },
        1e-6
      );
      expect(result.converged).toBe(true);
      return {
        frequency: Math.sqrt(result.eigenvalues[0]) / (2 * Math.PI),
        degrees: reduced.keptDegrees.length,
        seconds: (performance.now() - start) / 1000
      };
    });
    console.log({plate: measured, expected});
    // A 2% window excludes swapped axes and omitting the twisting rigidity
    // D66 while allowing 3D shear and discretization.
    for (let index = 0; index < expected.length; index++) {
      expect(Math.abs(measured[index].frequency / expected[index] - 1)).toBeLessThan(0.02);
    }
  },
  60000
);

test('isotropic material is independent of the frame and matches the orthotropic isotropic limit', () => {
  // Compatibility regression for the original isotropic assembly, checked with
  // a skew frame so the test also exercises tensor transformation off-axis.
  const mesh = convertToQuadraticTetrahedralMesh(
    createBoxTetrahedralMesh({size: [0.2, 0.11, 0.06], divisions: [1, 1, 1]})
  );
  const {youngsModulus, poissonRatio, orthotropic: _orthotropic, ...properties} = MATERIAL;
  const isotropic = {...properties, youngsModulus, poissonRatio};
  const shearModulus = youngsModulus / (2 * (1 + poissonRatio));
  const materialFrame = {grainDirection: [1, 3, 2], radialDirection: [3, -2, 1]} as const;
  const reference = assembleSolidMatrices(mesh, isotropic);
  expect(assembleSolidMatrices(mesh, isotropic, {materialFrame})).toEqual(reference);
  const limit = assembleSolidMatrices(
    mesh,
    {
      ...isotropic,
      orthotropic: {
        longitudinalModulus: youngsModulus,
        radialModulus: youngsModulus,
        tangentialModulus: youngsModulus,
        longitudinalRadialShearModulus: shearModulus,
        longitudinalTangentialShearModulus: shearModulus,
        radialTangentialShearModulus: shearModulus,
        longitudinalRadialPoissonRatio: poissonRatio,
        longitudinalTangentialPoissonRatio: poissonRatio,
        radialTangentialPoissonRatio: poissonRatio
      }
    },
    {materialFrame}
  );
  expect(limit.mass).toEqual(reference.mass);
  const expected = convertSparseToDense(reference.stiffness);
  const actual = convertSparseToDense(limit.stiffness);
  const scale = Math.max(...expected.map(Math.abs));
  const error = actual.reduce(
    (maximum, value, index) => Math.max(maximum, Math.abs(value - expected[index])),
    0
  );
  expect(error / scale).toBeLessThan(1e-12);
});

test('refuses orthotropic data without positive strain energy or independent material axes', () => {
  const mesh = createBoxTetrahedralMesh({size: [1, 1, 1], divisions: [1, 1, 1]});
  expect(() =>
    assembleSolidMatrices(mesh, {
      ...MATERIAL,
      orthotropic: {...MATERIAL.orthotropic, radialTangentialPoissonRatio: 2}
    })
  ).toThrow(/positive definite/);
  expect(() =>
    assembleSolidMatrices(mesh, MATERIAL, {
      materialFrame: {grainDirection: [1, 0, 0], radialDirection: [-2, 0, 0]}
    })
  ).toThrow(/independent/);
});
