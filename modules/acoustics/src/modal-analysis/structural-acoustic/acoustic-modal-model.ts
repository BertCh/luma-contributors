// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  type GeneralizedEigenOptions,
  solveSparseGeneralizedEigenproblem
} from '../linear-algebra/lanczos';
import {
  addScaledSparseMatrices,
  applyDirichletConstraints,
  type CompressedSparseRowMatrix,
  multiplySparseMatrixVector,
  reduceSparseMatrix
} from '../linear-algebra/sparse-matrix';
import {
  computeBoundaryTriangleCrossProduct,
  convertToQuadraticTetrahedralMesh,
  getTetrahedralBoundaryFaceNodes,
  type TetrahedralMesh
} from '../mesh/tetrahedral-mesh';
import {validateModeCount, validatePositiveParameter} from '../modal-sampling';
import {assembleAcousticBoundaryMass, assembleAcousticMatrices} from './acoustic-elements';
import {
  type AcousticBoundaryCondition,
  type AcousticFluid,
  type AcousticModalModel,
  type AcousticOpening,
  AIR_AT_20_CELSIUS
} from './structural-acoustic-types';

/** Acoustic cavity geometry in metres, fluid properties in SI, and dimensionless solve controls. */
export interface AcousticModalOptions {
  mesh: TetrahedralMesh;
  /** Defaults to air at 20 °C. */
  fluid?: AcousticFluid;
  /** Requested number of modes, capped by the available degrees of freedom. */
  modeCount: number;
  /** Disjoint boundary groups. Unlisted triangles are rigid. */
  boundaryConditions?: AcousticBoundaryCondition[];
  /** Elevates T4 meshes to T10 by default. Existing T10 meshes retain their order. */
  elementOrder?: 'linear' | 'quadratic';
  /** Additional dimensionless damping ratio applied to every mode, default zero. */
  additionalDampingRatio?: number;
  label?: string;
  /** Sparse eigensolver controls, including an optional shift in s⁻². */
  eigenOptions?: Partial<GeneralizedEigenOptions>;
}

interface OpeningOperator {
  opening: AcousticOpening;
  mass: CompressedSparseRowMatrix;
  radius: number;
  resistanceFactor: number;
}

/** Solves 3D acoustic cavity modes in Hz and returns velocity-potential shapes with unit modal
 * mass under (ρ/c²)Q. Pressure-release nodes are fixed and rigid cavities retain the zero mode. */
export function createAcousticModalModel(options: AcousticModalOptions): AcousticModalModel {
  const assemblyStart = Date.now();
  const {
    fluid = AIR_AT_20_CELSIUS,
    boundaryConditions = [],
    additionalDampingRatio = 0,
    label,
    eigenOptions
  } = options;
  const requested = validateModeCount(options.modeCount);
  const {density, soundSpeed} = fluid;
  validatePositiveParameter(density, 'Acoustic fluid density');
  validatePositiveParameter(soundSpeed, 'Acoustic fluid soundSpeed');
  if (!(additionalDampingRatio >= 0) || !Number.isFinite(additionalDampingRatio)) {
    throw new RangeError('Acoustic additionalDampingRatio must be finite and nonnegative.');
  }

  const mesh =
    options.mesh.elementNodeCount === 4 && options.elementOrder !== 'linear'
      ? convertToQuadraticTetrahedralMesh(options.mesh)
      : options.mesh;
  const {stiffness: interiorStiffness, volumeMass, degreeCount} = assembleAcousticMatrices(mesh);
  const {constraints, operators} = prepareBoundaryOperators(mesh, boundaryConditions);
  let stiffness = interiorStiffness;
  for (const {opening, mass} of operators) {
    stiffness = addScaledSparseMatrices(stiffness, 1, mass, 1 / opening.endCorrection);
  }
  let mass: CompressedSparseRowMatrix = {
    ...volumeMass,
    values: volumeMass.values.map(value => value / soundSpeed ** 2)
  };
  let keptDegrees: Int32Array | undefined;
  if (constraints?.some(Boolean)) {
    ({matrix: stiffness, keptDegrees} = applyDirichletConstraints(stiffness, constraints));
    mass = reduceSparseMatrix(mass, keptDegrees);
  }
  const modeCount = Math.min(requested, stiffness.rowCount);
  const assemblySeconds = (Date.now() - assemblyStart) / 1000;
  const eigenStart = Date.now();
  const shift =
    eigenOptions?.shift ?? (modeCount > 0 ? computeAcousticShift(mesh, soundSpeed) : undefined);
  if (
    modeCount > 0 &&
    !keptDegrees &&
    operators.length === 0 &&
    !(shift !== undefined && shift < 0)
  ) {
    throw new RangeError('A rigid acoustic cavity needs a negative eigensolver shift.');
  }
  const modes = solveSparseGeneralizedEigenproblem(stiffness, mass, {
    ...eigenOptions,
    modeCount,
    shift
  });
  const eigenSolveSeconds = (Date.now() - eigenStart) / 1000;
  if (!modes.converged) {
    throw new Error(`Acoustic eigensolver did not converge (residuals ${modes.residualNorms}).`);
  }

  const frequencies = new Float64Array(modeCount);
  const dampingRatios = new Float64Array(modeCount);
  const potentialShapes = new Float64Array(modeCount * degreeCount);
  const massProduct = new Float64Array(degreeCount);
  const potentialScale = 1 / Math.sqrt(density);
  for (const {opening} of operators) {
    opening.openingPotentialIntegrals = new Float64Array(modeCount);
  }
  for (let mode = 0; mode < modeCount; mode++) {
    const angularFrequency = Math.sqrt(Math.max(0, modes.eigenvalues[mode]));
    frequencies[mode] = angularFrequency / (2 * Math.PI);
    const shape = potentialShapes.subarray(mode * degreeCount, (mode + 1) * degreeCount);
    const reducedOffset = mode * stiffness.rowCount;
    // Lanczos normalizes with Q/c². This last scale gives ψᵀ(ρ/c²)Qψ = 1.
    for (let degree = 0; degree < stiffness.rowCount; degree++) {
      shape[keptDegrees ? keptDegrees[degree] : degree] =
        potentialScale * modes.eigenvectors[reducedOffset + degree];
    }
    dampingRatios[mode] = Math.min(
      0.999 - Number.EPSILON,
      additionalDampingRatio +
        computeOpeningDamping(operators, shape, massProduct, fluid, angularFrequency, mode)
    );
  }

  return {
    label,
    fluid: {density, soundSpeed},
    mesh,
    modeCount,
    frequencies,
    dampingRatios,
    potentialShapes,
    openings: operators.map(({opening}) => opening),
    statistics: {
      degreeCount,
      nodeCount: mesh.nodeCount,
      elementCount: mesh.elementCount,
      assemblySeconds,
      eigenSolveSeconds,
      maximumResidualNorm: modes.residualNorms.reduce(
        (maximum, residual) => Math.max(maximum, residual),
        0
      )
    }
  };
}

function prepareBoundaryOperators(
  mesh: TetrahedralMesh,
  conditions: AcousticBoundaryCondition[]
): {constraints?: Uint8Array; operators: OpeningOperator[]} {
  const triangleCount = mesh.boundaryTriangles.length / 3;
  const assigned = new Uint8Array(triangleCount);
  const operators: OpeningOperator[] = [];
  let constraints: Uint8Array | undefined;
  let faceNodes: Uint32Array | undefined;
  const faceNodeCount = mesh.elementNodeCount === 10 ? 6 : 3;
  for (const condition of conditions) {
    for (const triangle of condition.boundaryTriangles) {
      if (triangle >= triangleCount || assigned[triangle]) {
        throw new RangeError(
          `Acoustic boundary triangle ${triangle} is out of range or assigned twice.`
        );
      }
      assigned[triangle] = 1;
    }
    if (condition.kind === 'pressure-release') {
      constraints ??= new Uint8Array(mesh.nodeCount);
      faceNodes ??= getTetrahedralBoundaryFaceNodes(mesh);
      for (const triangle of condition.boundaryTriangles) {
        const offset = triangle * faceNodeCount;
        for (let node = 0; node < faceNodeCount; node++) {
          constraints[faceNodes[offset + node]] = 1;
        }
      }
    } else {
      operators.push(createOpeningOperator(mesh, condition, operators.length));
    }
  }
  return {constraints, operators};
}

function createOpeningOperator(
  mesh: TetrahedralMesh,
  condition: Extract<AcousticBoundaryCondition, {kind: 'open-end'}>,
  openingIndex: number
): OpeningOperator {
  const {radius, flange, boundaryTriangles, label = `Opening ${openingIndex + 1}`} = condition;
  validatePositiveParameter(radius, 'Acoustic opening radius');
  const flanged = flange === 'flanged';
  // Low-frequency circular-pipe radiation corrections. Use an equivalent circular radius for
  // noncircular openings. Unflanged: Levine & Schwinger (1948), doi:10.1103/PhysRev.73.383.
  // Infinite flange: Norris & Sheng (1989), doi:10.1016/0022-460X(89)90756-6.
  const endCorrection = condition.endCorrection ?? (flanged ? 0.8216 : 0.6133) * radius;
  validatePositiveParameter(endCorrection, 'Acoustic opening endCorrection');

  const mass = assembleAcousticBoundaryMass(mesh, boundaryTriangles);
  const centroid = new Float64Array(3);
  const normal = new Float64Array(3);
  const cross = new Float64Array(3);
  let area = 0;
  for (const triangle of boundaryTriangles) {
    const offset = 3 * triangle;
    const first = mesh.boundaryTriangles[offset];
    const second = mesh.boundaryTriangles[offset + 1];
    const third = mesh.boundaryTriangles[offset + 2];
    computeBoundaryTriangleCrossProduct(mesh.nodePositions, first, second, third, cross);
    const faceArea = Math.hypot(cross[0], cross[1], cross[2]) / 2;
    area += faceArea;
    for (let axis = 0; axis < 3; axis++) {
      centroid[axis] +=
        (faceArea *
          (mesh.nodePositions[3 * first + axis] +
            mesh.nodePositions[3 * second + axis] +
            mesh.nodePositions[3 * third + axis])) /
        3;
      normal[axis] += cross[axis] / 2;
    }
  }
  const normalLength = Math.hypot(normal[0], normal[1], normal[2]);
  if (!(normalLength > Number.EPSILON * area) || !Number.isFinite(area)) {
    throw new RangeError(
      `Acoustic opening "${label}" needs positive area and a well-defined outward normal.`
    );
  }
  for (let axis = 0; axis < 3; axis++) {
    centroid[axis] /= area;
    normal[axis] /= normalLength;
  }
  return {
    opening: {
      label,
      boundaryTriangles: boundaryTriangles.slice(),
      area,
      centroid,
      normal,
      endCorrection,
      openingPotentialIntegrals: new Float64Array(0)
    },
    mass,
    radius,
    resistanceFactor: flanged ? 1 / 2 : 1 / 4
  };
}

function computeAcousticShift(mesh: TetrahedralMesh, soundSpeed: number): number {
  const minimum = new Float64Array(3).fill(Infinity);
  const maximum = new Float64Array(3).fill(-Infinity);
  for (let coordinate = 0; coordinate < mesh.nodePositions.length; coordinate++) {
    const axis = coordinate % 3;
    const value = mesh.nodePositions[coordinate];
    minimum[axis] = Math.min(minimum[axis], value);
    maximum[axis] = Math.max(maximum[axis], value);
  }
  const length = Math.max(
    maximum[0] - minimum[0],
    maximum[1] - minimum[1],
    maximum[2] - minimum[2]
  );
  // As in the solid solver, put the negative numerical shift near zero on the scale of the
  // lowest physical eigenvalues. For a cavity the characteristic squared rate is c²/L².
  return -0.1 * (soundSpeed / length) ** 2;
}

function computeOpeningDamping(
  operators: OpeningOperator[],
  shape: Float64Array,
  massProduct: Float64Array,
  fluid: AcousticFluid,
  angularFrequency: number,
  mode: number
): number {
  let damping = 0;
  for (const {opening, mass, radius, resistanceFactor} of operators) {
    multiplySparseMatrixVector(mass, shape, massProduct);
    let integral = 0;
    let squaredIntegral = 0;
    for (let node = 0; node < shape.length; node++) {
      integral += massProduct[node];
      squaredIntegral += shape[node] * massProduct[node];
    }
    opening.openingPotentialIntegrals[mode] = integral;
    if (angularFrequency > 0) {
      // Perturbative compact-aperture radiation resistance ρc F(ka)², valid for ka ≪ 1.
      // Robin gives u_n = −ψ/Δ. For unit modal amplitude E = ω²/2, so ζ = P/(2ωE).
      const sizeParameter = (angularFrequency * radius) / fluid.soundSpeed;
      const power =
        (0.5 *
          fluid.density *
          fluid.soundSpeed *
          resistanceFactor *
          sizeParameter ** 2 *
          squaredIntegral) /
        opening.endCorrection ** 2;
      damping += power / angularFrequency ** 3;
    }
  }
  return damping;
}
