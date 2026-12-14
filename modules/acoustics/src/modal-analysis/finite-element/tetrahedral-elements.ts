// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {computeCholeskyFactorization, solveCholeskySystem} from '../linear-algebra/dense-matrix';
import {type CompressedSparseRowMatrix, SparseMatrixBuilder} from '../linear-algebra/sparse-matrix';
import type {MaterialFrame, MaterialProperties, OrthotropicElasticity} from '../materials';
import type {Vector3Tuple} from '../modal-model';
import {
  computeTetrahedralJacobian,
  TETRAHEDRAL_EDGES,
  type TetrahedralMesh,
  validateTetrahedralMesh
} from '../mesh/tetrahedral-mesh';
import {validatePositiveParameter} from '../modal-sampling';

const STIFFNESS_POINT = (5 + 3 * Math.sqrt(5)) / 20;
const STIFFNESS_OTHER = (1 - STIFFNESS_POINT) / 3;
const MASS_EDGE_POINT = (1 + Math.sqrt(5 / 14)) / 4;
const MASS_EDGE_OTHER = 0.5 - MASS_EDGE_POINT;
const QUADRATIC_MASS = computeQuadraticReferenceMass();

/** Writes dimensionless T4 or T10 shape function weights from four barycentric coordinates. @internal */
export function evaluateTetrahedralShapeFunctions(
  barycentric: Float64Array,
  weights: Float64Array,
  nodeCount: 4 | 10
): void {
  for (let corner = 0; corner < 4; corner++) {
    const coordinate = barycentric[corner];
    weights[corner] = nodeCount === 4 ? coordinate : coordinate * (2 * coordinate - 1);
  }
  if (nodeCount === 10) {
    for (let edgeIndex = 0; edgeIndex < TETRAHEDRAL_EDGES.length; edgeIndex++) {
      const [first, second] = TETRAHEDRAL_EDGES[edgeIndex];
      weights[4 + edgeIndex] = 4 * barycentric[first] * barycentric[second];
    }
  }
}

function computeQuadraticReferenceMass(): Float64Array {
  // Keast's 11-point degree-four rule. Weights integrate the element mean (sum to one).
  // doi:10.1016/0045-7825(86)90059-9
  const barycentric = new Float64Array(4);
  const shapes = new Float64Array(10);
  const reference = new Float64Array(100);

  function accumulate(weight: number): void {
    evaluateTetrahedralShapeFunctions(barycentric, shapes, 10);
    for (let row = 0; row < 10; row++) {
      for (let column = 0; column < 10; column++) {
        reference[10 * row + column] += weight * (shapes[row] * shapes[column]);
      }
    }
  }

  barycentric.fill(0.25);
  accumulate(-0.07893333333333333);
  for (let corner = 0; corner < 4; corner++) {
    barycentric.fill(1 / 14);
    barycentric[corner] = 11 / 14;
    accumulate(0.04573333333333333);
  }
  for (const [first, second] of TETRAHEDRAL_EDGES) {
    barycentric.fill(MASS_EDGE_OTHER);
    barycentric[first] = MASS_EDGE_POINT;
    barycentric[second] = MASS_EDGE_POINT;
    accumulate(0.14933333333333335);
  }
  return reference;
}

function computeQuadraticGradients(
  barycentric: Float64Array,
  linearGradients: Float64Array,
  gradients: Float64Array
): void {
  for (let corner = 0; corner < 4; corner++) {
    const scale = 4 * barycentric[corner] - 1;
    for (let component = 0; component < 3; component++) {
      gradients[3 * corner + component] = scale * linearGradients[3 * corner + component];
    }
  }
  for (let edgeIndex = 0; edgeIndex < TETRAHEDRAL_EDGES.length; edgeIndex++) {
    const [first, second] = TETRAHEDRAL_EDGES[edgeIndex];
    for (let component = 0; component < 3; component++) {
      gradients[3 * (4 + edgeIndex) + component] =
        4 *
        (barycentric[first] * linearGradients[3 * second + component] +
          barycentric[second] * linearGradients[3 * first + component]);
    }
  }
}

function addElementStiffness(
  stiffness: Float64Array,
  gradients: Float64Array,
  lambdaWeight: number,
  shearWeight: number
): void {
  const size = gradients.length;
  for (let row = 0; row < size; row += 3) {
    for (let column = row; column < size; column += 3) {
      const dot =
        gradients[row] * gradients[column] +
        gradients[row + 1] * gradients[column + 1] +
        gradients[row + 2] * gradients[column + 2];
      // Isotropic Bᵀ D B in index form using symmetric displacement gradients.
      for (let rowComponent = 0; rowComponent < 3; rowComponent++) {
        for (
          let columnComponent = row === column ? rowComponent : 0;
          columnComponent < 3;
          columnComponent++
        ) {
          const rowDegree = row + rowComponent;
          const columnDegree = column + columnComponent;
          const value =
            stiffness[rowDegree * size + columnDegree] +
            lambdaWeight * gradients[rowDegree] * gradients[columnDegree] +
            shearWeight *
              (gradients[row + columnComponent] * gradients[column + rowComponent] +
                (rowComponent === columnComponent ? dot : 0));
          stiffness[rowDegree * size + columnDegree] = value;
          stiffness[columnDegree * size + rowDegree] = value;
        }
      }
    }
  }
}

/** A stiffness-only axial link between two mesh nodes, with stiffness in N/m. */
export interface SolidAxialSpring {
  nodes: readonly [number, number];
  stiffness: number;
}

/** Optional overrides in input element order. Missing entries use the part's material and frame. */
export interface SolidElementMaterial {
  material?: MaterialProperties;
  materialFrame?: MaterialFrame;
}

export interface SolidAssemblyOptions {
  /** Defaults to consistent mass. */
  mass?: 'consistent' | 'lumped';
  /** Default axes L, R, T are the mesh's x, y, z. */
  materialFrame?: MaterialFrame;
  /** One entry per element; elevation from T4 to T10 preserves element order. */
  elementMaterials?: readonly (SolidElementMaterial | undefined)[];
  axialSprings?: readonly SolidAxialSpring[];
}

const DEFAULT_MATERIAL_FRAME: MaterialFrame = {
  grainDirection: [1, 0, 0],
  radialDirection: [0, 1, 0]
};

function normalizeMaterialDirection(direction: Vector3Tuple): Vector3Tuple {
  const length = Math.hypot(...direction);
  validatePositiveParameter(length, 'Orthotropic material direction length');
  return [direction[0] / length, direction[1] / length, direction[2] / length];
}

function computeMaterialAxes({grainDirection, radialDirection}: MaterialFrame): Float64Array {
  const grain = normalizeMaterialDirection(grainDirection);
  const radialInput = normalizeMaterialDirection(radialDirection);
  const tangential: Vector3Tuple = [
    grain[1] * radialInput[2] - grain[2] * radialInput[1],
    grain[2] * radialInput[0] - grain[0] * radialInput[2],
    grain[0] * radialInput[1] - grain[1] * radialInput[0]
  ];
  if (Math.hypot(...tangential) < 1e-12) {
    throw new RangeError('Orthotropic grain and radial directions must be independent.');
  }
  const unitTangential = normalizeMaterialDirection(tangential);
  return Float64Array.of(
    ...grain,
    unitTangential[1] * grain[2] - unitTangential[2] * grain[1],
    unitTangential[2] * grain[0] - unitTangential[0] * grain[2],
    unitTangential[0] * grain[1] - unitTangential[1] * grain[0],
    ...unitTangential
  );
}

function computeOrthotropicStiffness(elasticity: OrthotropicElasticity): Float64Array {
  const moduli = [
    elasticity.longitudinalModulus,
    elasticity.radialModulus,
    elasticity.tangentialModulus,
    elasticity.longitudinalRadialShearModulus,
    elasticity.longitudinalTangentialShearModulus,
    elasticity.radialTangentialShearModulus
  ];
  for (const modulus of moduli) {
    validatePositiveParameter(modulus, 'Orthotropic elastic modulus');
  }
  // Compliance in (LL, RR, TT, LR, LT, RT) engineering-strain order.
  // S_ji = -ν_ij / E_i. Mirroring enforces elastic reciprocity.
  const compliance = new Float64Array(36);
  for (let index = 0; index < 6; index++) {
    compliance[7 * index] = 1 / moduli[index];
  }
  compliance[1] = compliance[6] = -elasticity.longitudinalRadialPoissonRatio / moduli[0];
  compliance[2] = compliance[12] = -elasticity.longitudinalTangentialPoissonRatio / moduli[0];
  compliance[8] = compliance[13] = -elasticity.radialTangentialPoissonRatio / moduli[1];
  if (!compliance.every(Number.isFinite)) {
    throw new RangeError('Orthotropic compliance must be finite.');
  }

  let factor: Float64Array;
  try {
    factor = computeCholeskyFactorization(compliance, 6);
  } catch {
    throw new RangeError('Orthotropic compliance must be positive definite.');
  }
  const stiffness = new Float64Array(36);
  const unit = new Float64Array(6);
  const solution = new Float64Array(6);
  for (let column = 0; column < 6; column++) {
    unit.fill(0);
    unit[column] = 1;
    solveCholeskySystem(factor, 6, unit, solution);
    for (let row = column; row < 6; row++) {
      stiffness[6 * row + column] = stiffness[6 * column + row] = solution[row];
    }
  }
  if (!stiffness.every(Number.isFinite)) {
    throw new RangeError('Orthotropic stiffness must be finite.');
  }
  return stiffness;
}

function addOrthotropicElementStiffness(
  stiffness: Float64Array,
  gradients: Float64Array,
  axes: Float64Array,
  elasticity: Float64Array,
  weight: number,
  strains: Float64Array,
  stresses: Float64Array
): void {
  const size = gradients.length;
  for (let node = 0; node < size; node += 3) {
    const x = gradients[node];
    const y = gradients[node + 1];
    const z = gradients[node + 2];
    const grainGradient = axes[0] * x + axes[1] * y + axes[2] * z;
    const radialGradient = axes[3] * x + axes[4] * y + axes[5] * z;
    const tangentialGradient = axes[6] * x + axes[7] * y + axes[8] * z;
    for (let component = 0; component < 3; component++) {
      const grain = axes[component];
      const radial = axes[3 + component];
      const tangential = axes[6 + component];
      const offset = 6 * (node + component);
      const longitudinalStrain = grain * grainGradient;
      const radialStrain = radial * radialGradient;
      const tangentialStrain = tangential * tangentialGradient;
      strains[offset] = longitudinalStrain;
      strains[offset + 1] = radialStrain;
      strains[offset + 2] = tangentialStrain;
      strains[offset + 3] = grain * radialGradient + radial * grainGradient;
      strains[offset + 4] = grain * tangentialGradient + tangential * grainGradient;
      strains[offset + 5] = radial * tangentialGradient + tangential * radialGradient;
      for (let axis = 0; axis < 3; axis++) {
        const row = 6 * axis;
        stresses[offset + axis] =
          elasticity[row] * longitudinalStrain +
          elasticity[row + 1] * radialStrain +
          elasticity[row + 2] * tangentialStrain;
      }
      for (let shear = 3; shear < 6; shear++) {
        stresses[offset + shear] = elasticity[7 * shear] * strains[offset + shear];
      }
    }
  }
  for (let row = 0; row < size; row++) {
    for (let column = row; column < size; column++) {
      let value = 0;
      for (let component = 0; component < 6; component++) {
        value += strains[6 * row + component] * stresses[6 * column + component];
      }
      const entry = stiffness[row * size + column] + weight * value;
      stiffness[row * size + column] = stiffness[column * size + row] = entry;
    }
  }
}

function addAxialSprings(
  mesh: TetrahedralMesh,
  builder: SparseMatrixBuilder,
  springs: readonly SolidAxialSpring[]
): void {
  const {nodeCount, nodePositions} = mesh;
  for (const {nodes, stiffness} of springs) {
    validatePositiveParameter(stiffness, 'Solid axial spring stiffness');
    if (nodes.some(node => !Number.isInteger(node) || node < 0 || node >= nodeCount)) {
      throw new RangeError('Solid axial spring nodes must be valid input node indices.');
    }
    const [first, second] = nodes;
    const direction = Float64Array.from(
      {length: 3},
      (_, axis) => nodePositions[3 * second + axis] - nodePositions[3 * first + axis]
    );
    const length = Math.hypot(...direction);
    validatePositiveParameter(length, 'Solid axial spring length');
    // The strain is axial relative displacement, so the link cannot restrain a
    // rigid translation or infinitesimal rigid rotation of the entire assembly.
    const degrees = Int32Array.from(
      {length: 6},
      (_, index) => 3 * nodes[Math.floor(index / 3)] + (index % 3)
    );
    const gradient = Float64Array.from(
      {length: 6},
      (_, index) => ((index < 3 ? -1 : 1) * direction[index % 3]) / length
    );
    builder.addBlock(
      degrees,
      Float64Array.from(
        {length: 36},
        (_, index) => stiffness * (gradient[Math.floor(index / 6)] * gradient[index % 6])
      )
    );
  }
}

/** Assembles elastic stiffness (N/m) and translational mass (kg) in xyz order
 * with degree 3 * node + component. T4 uses constant strain, T10 uses four-point stiffness
 * and degree-four consistent mass integration. Lumped mass uses T4 row sums or T10 HRZ. */
export function assembleSolidMatrices(
  mesh: TetrahedralMesh,
  material: MaterialProperties,
  options: SolidAssemblyOptions = {}
): {stiffness: CompressedSparseRowMatrix; mass: CompressedSparseRowMatrix; degreeCount: number} {
  validateTetrahedralMesh(mesh);
  const {nodePositions, elements, elementNodeCount, elementCount} = mesh;
  const {elementMaterials, materialFrame = DEFAULT_MATERIAL_FRAME} = options;
  if (elementMaterials && elementMaterials.length !== elementCount) {
    throw new RangeError('Solid elementMaterials must have one entry per element.');
  }

  const frameCache = new Map<MaterialFrame, Float64Array>();
  const materialCache = new Map<MaterialProperties, ReturnType<typeof prepareMaterial>>();
  function prepareMaterial(properties: MaterialProperties): {
    density: number;
    lambda: number;
    shear: number;
    stiffness?: Float64Array;
    axes?: Float64Array;
  } {
    const {youngsModulus, density, poissonRatio, orthotropic} = properties;
    validatePositiveParameter(density, 'density');
    if (orthotropic) {
      return {density, stiffness: computeOrthotropicStiffness(orthotropic), lambda: 0, shear: 0};
    }
    validatePositiveParameter(youngsModulus, 'Young modulus');
    if (!(poissonRatio > -1 && poissonRatio < 0.5)) {
      throw new RangeError('Isotropic Poisson ratio must lie in (-1, 0.5).');
    }
    const shear = youngsModulus / (2 * (1 + poissonRatio));
    return {density, lambda: (2 * shear * poissonRatio) / (1 - 2 * poissonRatio), shear};
  }
  function prepareElement(override?: SolidElementMaterial) {
    const properties = override?.material ?? material;
    let prepared = materialCache.get(properties);
    if (!prepared) {
      prepared = prepareMaterial(properties);
      materialCache.set(properties, prepared);
    }
    if (!prepared.stiffness) return prepared;
    const frame = override?.materialFrame ?? materialFrame;
    let axes = frameCache.get(frame);
    if (!axes) {
      axes = computeMaterialAxes(frame);
      frameCache.set(frame, axes);
    }
    return {...prepared, axes};
  }
  const defaultElement = prepareElement();
  const preparedOverrides = elementMaterials?.map(override => override && prepareElement(override));

  const lumped = options.mass === 'lumped';
  const quadratic = elementNodeCount === 10;
  const degreeCount = 3 * mesh.nodeCount;
  const elementDegreeCount = 3 * elementNodeCount;
  const stiffnessBuilder = new SparseMatrixBuilder(degreeCount, degreeCount);
  const massBuilder = new SparseMatrixBuilder(degreeCount, degreeCount);
  const degrees = new Int32Array(elementDegreeCount);
  const elementStiffness = new Float64Array(elementDegreeCount ** 2);
  const elementMass = new Float64Array(elementNodeCount ** 2);
  const componentDegrees = new Int32Array(elementNodeCount);
  const linearGradients = new Float64Array(12);
  const quadraticGradients = new Float64Array(30);
  const barycentric = new Float64Array(4);
  const hasOrthotropic =
    defaultElement.stiffness || preparedOverrides?.some(item => item?.stiffness);
  const strains = new Float64Array(hasOrthotropic ? 6 * elementDegreeCount : 0);
  const stresses = new Float64Array(strains.length);
  let referenceTrace = 0;
  for (let node = 0; node < 10; node++) {
    referenceTrace += QUADRATIC_MASS[11 * node];
  }

  for (let offset = 0; offset < elements.length; offset += elementNodeCount) {
    const determinant = computeTetrahedralJacobian(
      nodePositions,
      elements[offset],
      elements[offset + 1],
      elements[offset + 2],
      elements[offset + 3],
      linearGradients
    );
    if (!(determinant > 0) || !Number.isFinite(determinant)) {
      throw new RangeError(
        `Tetrahedron ${offset / elementNodeCount} needs a finite positive Jacobian.`
      );
    }
    const volume = determinant / 6;
    const {density, lambda, shear, stiffness, axes} =
      preparedOverrides?.[offset / elementNodeCount] ?? defaultElement;
    const totalMass = density * volume;
    for (let node = 0; node < elementNodeCount; node++) {
      const degree = 3 * elements[offset + node];
      degrees[3 * node] = degree;
      degrees[3 * node + 1] = degree + 1;
      degrees[3 * node + 2] = degree + 2;
    }

    elementStiffness.fill(0);
    const sampleCount = quadratic ? 4 : 1;
    for (let sample = 0; sample < sampleCount; sample++) {
      let gradients = linearGradients;
      if (quadratic) {
        barycentric.fill(STIFFNESS_OTHER);
        barycentric[sample] = STIFFNESS_POINT;
        computeQuadraticGradients(barycentric, linearGradients, quadraticGradients);
        gradients = quadraticGradients;
      }
      if (stiffness && axes) {
        addOrthotropicElementStiffness(
          elementStiffness,
          gradients,
          axes,
          stiffness,
          volume / sampleCount,
          strains,
          stresses
        );
      } else {
        // Keep multiplication before division for the existing isotropic path.
        addElementStiffness(
          elementStiffness,
          gradients,
          (lambda * volume) / sampleCount,
          (shear * volume) / sampleCount
        );
      }
    }
    stiffnessBuilder.addBlock(degrees, elementStiffness);

    if (lumped) {
      for (let node = 0; node < elementNodeCount; node++) {
        const fraction = quadratic ? QUADRATIC_MASS[11 * node] / referenceTrace : 1 / 4;
        for (let component = 0; component < 3; component++) {
          const degree = degrees[3 * node + component];
          massBuilder.add(degree, degree, totalMass * fraction);
        }
      }
    } else {
      for (let row = 0; row < elementNodeCount; row++) {
        for (let column = 0; column < elementNodeCount; column++) {
          const entry = row * elementNodeCount + column;
          const fraction = quadratic ? QUADRATIC_MASS[entry] : row === column ? 1 / 10 : 1 / 20;
          elementMass[entry] = totalMass * fraction;
        }
      }
      for (let component = 0; component < 3; component++) {
        for (let node = 0; node < elementNodeCount; node++) {
          componentDegrees[node] = degrees[3 * node + component];
        }
        massBuilder.addBlock(componentDegrees, elementMass);
      }
    }
  }
  addAxialSprings(mesh, stiffnessBuilder, options.axialSprings ?? []);
  return {stiffness: stiffnessBuilder.build(), mass: massBuilder.build(), degreeCount};
}
