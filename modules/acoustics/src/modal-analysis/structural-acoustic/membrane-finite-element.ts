// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {computeDampingRatios} from '../damping';
import {
  convertToQuadraticTriangleMesh,
  type TriangleMesh2D,
  validateTriangleMesh
} from '../instrument-geometry/disk-triangle-mesh';
import {
  type GeneralizedEigenOptions,
  solveSparseGeneralizedEigenproblem
} from '../linear-algebra/lanczos';
import {
  applyDirichletConstraints,
  reduceSparseMatrix,
  SparseMatrixBuilder
} from '../linear-algebra/sparse-matrix';
import type {ModalModel} from '../modal-model';
import {validateModeCount, validatePositiveParameter} from '../modal-sampling';
import {computeRadiationWeightsFromSurface} from '../radiation';
import type {StructuralModalPart, StructuralSurfaceQuadrature} from './structural-acoustic-types';

// Effective constant-loss approximation for polyester (Mylar) film. Tensile DMA of
// oriented PET film gives mechanical tan δ on the order of 0.02 near ambient temperature.
// Treat it as a modal loss factor across the modeled band when no head-specific data is supplied.
// https://www.tainstruments.com.cn/wp-content/uploads/CA-2016-DMA.pdf#page=191
const POLYESTER_LOSS_FACTOR = 0.02;

/** Uniformly prestressed membrane with transverse displacement along +z, in SI units. */
export interface MembranePartOptions {
  mesh: TriangleMesh2D;
  /** In-plane tension in N/m. */
  tension: number;
  /** Mass per unit area in kg/m². */
  surfaceDensity: number;
  /** Maximum number of modes to return, including members of repeated pairs. */
  modeCount: number;
  /** Membrane plane z coordinate in metres. Defaults to zero. */
  elevation?: number;
  /** Fixed input node indices. Defaults to the working mesh boundary. When elevating
   * a P1 input, a rim edge midpoint is also fixed if both its endpoints are fixed. */
  fixedNodes?: Uint32Array;
  /** Defaults to elevating P1 to P2. An existing P2 mesh retains its order. */
  elementOrder?: 'linear' | 'quadratic';
  /** Dimensionless structural loss factor. Defaults to 0.02 for polyester film. */
  lossFactor?: number;
  label: string;
  /** Shift-invert options; the shift is in s⁻². */
  eigenOptions?: Partial<GeneralizedEigenOptions>;
}

/** Computes modal frequencies in Hz, unit-modal-mass shapes in kg⁻¹ᐟ², and coupling areas in m².
 * Samples are ordered [all upper-face samples][all lower-face samples], with opposite normals
 * and normal displacements at matching points. Each face carries the full membrane area. */
export function createMembraneStructuralPart(
  options: MembranePartOptions
): StructuralModalPart & {upperSampleCount: number} {
  const assemblyStart = Date.now();
  const {
    mesh: inputMesh,
    tension,
    surfaceDensity,
    elevation = 0,
    label,
    lossFactor = POLYESTER_LOSS_FACTOR,
    eigenOptions
  } = options;
  const requestedCount = validateModeCount(options.modeCount);
  validatePositiveParameter(tension, 'Membrane tension');
  validatePositiveParameter(surfaceDensity, 'Membrane surfaceDensity');
  if (!Number.isFinite(elevation)) {
    throw new RangeError('Membrane elevation must be finite.');
  }
  if (!Number.isFinite(lossFactor) || lossFactor < 0) {
    throw new RangeError('Membrane lossFactor must be finite and nonnegative.');
  }
  const elevated = inputMesh.elementNodeCount === 3 && options.elementOrder !== 'linear';
  const mesh = elevated ? convertToQuadraticTriangleMesh(inputMesh) : inputMesh;
  if (!elevated) {
    validateTriangleMesh(mesh);
  }
  const quadrature = mesh.elementNodeCount === 3 ? LINEAR_QUADRATURE : QUADRATIC_QUADRATURE;
  const {stiffness, mass, samplePositions, sampleAreas} = assembleMembrane(
    mesh,
    quadrature,
    tension,
    surfaceDensity,
    elevation
  );
  const constrained = createMembraneConstraints(mesh, inputMesh.nodeCount, options.fixedNodes);
  const {matrix: reducedStiffness, keptDegrees} = applyDirichletConstraints(stiffness, constrained);
  const reducedMass = reduceSparseMatrix(mass, keptDegrees);
  const assemblySeconds = (Date.now() - assemblyStart) / 1000;
  const eigenStart = Date.now();
  const degreeCount = mesh.nodeCount;
  const modeCount = Math.min(requestedCount, keptDegrees.length);
  const modes = solveSparseGeneralizedEigenproblem(reducedStiffness, reducedMass, {
    // A zero shift suits a clamped membrane. With no clamps, let Lanczos choose
    // a negative shift to accommodate the constant-displacement null mode.
    shift: keptDegrees.length < degreeCount ? 0 : undefined,
    blockSize: Math.max(2, Math.min(modeCount, 6)),
    ...eigenOptions,
    modeCount
  });
  const eigenSolveSeconds = (Date.now() - eigenStart) / 1000;
  if (!modes.converged) {
    throw new Error(`Membrane eigensolver did not converge (residuals ${modes.residualNorms}).`);
  }

  const frequencies = Float64Array.from(
    modes.eigenvalues,
    value => Math.sqrt(Math.max(0, value)) / (2 * Math.PI)
  );
  const nodalModes = new Float64Array(degreeCount * modeCount);
  for (let mode = 0; mode < modeCount; mode++) {
    for (let degree = 0; degree < keptDegrees.length; degree++) {
      nodalModes[keptDegrees[degree] * modeCount + mode] =
        modes.eigenvectors[mode * keptDegrees.length + degree];
    }
  }
  const surface = createMembraneSurface(
    mesh,
    quadrature,
    samplePositions,
    sampleAreas,
    nodalModes,
    modeCount
  );
  const upperSampleCount = sampleAreas.length;
  const vertexPositions = new Float32Array(3 * mesh.nodeCount);
  const displacementDirections = new Float32Array(vertexPositions.length);
  for (let node = 0; node < mesh.nodeCount; node++) {
    vertexPositions[3 * node] = mesh.nodePositions[2 * node];
    vertexPositions[3 * node + 1] = mesh.nodePositions[2 * node + 1];
    vertexPositions[3 * node + 2] = elevation;
    displacementDirections[3 * node + 2] = 1;
  }
  const modal: ModalModel = {
    frequencies,
    modeCount,
    vertexCount: mesh.nodeCount,
    vertexPositions,
    modeShapes: Float32Array.from(nodalModes),
    displacementDirections,
    label,
    dampingRatios: computeDampingRatios(frequencies, {kind: 'loss-factor', lossFactor}),
    // Use the existing compact-source estimate for a single radiating face,
    // as in the analytic circular membrane. The two sides are available for coupling.
    radiationWeights: computeRadiationWeightsFromSurface({
      frequencies,
      modeCount,
      samplePositions,
      sampleAreas,
      modeShapes: surface.normalDisplacements.subarray(0, upperSampleCount * modeCount)
    })
  };
  return {
    label,
    modal,
    surface,
    upperSampleCount,
    statistics: {degreeCount, eigenSolveSeconds, assemblySeconds}
  };
}

function createMembraneConstraints(
  mesh: TriangleMesh2D,
  inputNodeCount: number,
  fixedNodes: Uint32Array | undefined
): Uint8Array {
  const constrained = new Uint8Array(mesh.nodeCount);
  for (const node of fixedNodes ?? mesh.boundaryNodes) {
    if (fixedNodes && node >= inputNodeCount) {
      throw new RangeError(`Fixed membrane node ${node} is outside the input mesh.`);
    }
    constrained[node] = 1;
  }
  if (fixedNodes && mesh.nodeCount > inputNodeCount) {
    const rim = new Uint8Array(mesh.nodeCount);
    for (const node of mesh.boundaryNodes) {
      rim[node] = 1;
    }
    for (let offset = 0; offset < mesh.elements.length; offset += 6) {
      for (let corner = 0; corner < 3; corner++) {
        const midpoint = mesh.elements[offset + 3 + corner];
        if (
          rim[midpoint] &&
          constrained[mesh.elements[offset + corner]] &&
          constrained[mesh.elements[offset + ((corner + 1) % 3)]]
        ) {
          constrained[midpoint] = 1;
        }
      }
    }
  }
  return constrained;
}

interface TriangleQuadraturePoint {
  weight: number;
  shapes: Float64Array;
  derivativeFirst: Float64Array;
  derivativeSecond: Float64Array;
}

function createQuadraturePoint(
  barycentric: readonly number[],
  weight: number,
  nodeCount: 3 | 6
): TriangleQuadraturePoint {
  const shapes = new Float64Array(nodeCount);
  const derivativeFirst = new Float64Array(nodeCount);
  const derivativeSecond = new Float64Array(nodeCount);
  // Reference coordinates are λ_1 and λ_2, with λ_0 = 1 − λ_1 − λ_2.
  const linearFirst = [-1, 1, 0];
  const linearSecond = [-1, 0, 1];
  for (let corner = 0; corner < 3; corner++) {
    const coordinate = barycentric[corner];
    shapes[corner] = nodeCount === 3 ? coordinate : coordinate * (2 * coordinate - 1);
    const scale = nodeCount === 3 ? 1 : 4 * coordinate - 1;
    derivativeFirst[corner] = scale * linearFirst[corner];
    derivativeSecond[corner] = scale * linearSecond[corner];
  }
  if (nodeCount === 6) {
    for (let first = 0; first < 3; first++) {
      const second = (first + 1) % 3;
      shapes[3 + first] = 4 * barycentric[first] * barycentric[second];
      derivativeFirst[3 + first] =
        4 * (barycentric[first] * linearFirst[second] + barycentric[second] * linearFirst[first]);
      derivativeSecond[3 + first] =
        4 * (barycentric[first] * linearSecond[second] + barycentric[second] * linearSecond[first]);
    }
  }
  return {weight: weight / 2, shapes, derivativeFirst, derivativeSecond};
}

function createCyclicPoints(first: number, second: number, third: number) {
  return [
    [first, second, third],
    [third, first, second],
    [second, third, first]
  ];
}

const LINEAR_QUADRATURE = createCyclicPoints(2 / 3, 1 / 6, 1 / 6).map(point =>
  createQuadraturePoint(point, 1 / 3, 3)
);

// Dunavant's symmetric degree-six rule integrates the P2 consistent mass (degree four
// times a degree-two geometry determinant). Curved P2 stiffness has a rational integrand
// and is approximated by the same rule. https://doi.org/10.1002/nme.1620210612
const QUADRATIC_QUADRATURE = [
  ...createCyclicPoints(0.501426509658179, 0.24928674517091, 0.24928674517091).map(point =>
    createQuadraturePoint(point, 0.116786275726379, 6)
  ),
  ...createCyclicPoints(0.873821971016996, 0.063089014491502, 0.063089014491502).map(point =>
    createQuadraturePoint(point, 0.050844906370207, 6)
  ),
  ...createCyclicPoints(0.053145049844817, 0.310352451033784, 0.636502499121399).map(point =>
    createQuadraturePoint(point, 0.082851075618374, 6)
  ),
  ...createCyclicPoints(0.053145049844817, 0.636502499121399, 0.310352451033784).map(point =>
    createQuadraturePoint(point, 0.082851075618374, 6)
  )
];

function assembleMembrane(
  mesh: TriangleMesh2D,
  quadrature: TriangleQuadraturePoint[],
  tension: number,
  surfaceDensity: number,
  elevation: number
) {
  const {nodeCount, nodePositions, elements, elementNodeCount, elementCount} = mesh;
  const stiffness = new SparseMatrixBuilder(nodeCount, nodeCount);
  const mass = new SparseMatrixBuilder(nodeCount, nodeCount);
  const stiffnessBlock = new Float64Array(elementNodeCount ** 2);
  const massBlock = new Float64Array(stiffnessBlock.length);
  const gradientX = new Float64Array(elementNodeCount);
  const gradientY = new Float64Array(elementNodeCount);
  const sampleAreas = new Float64Array(elementCount * quadrature.length);
  const samplePositions = new Float64Array(3 * sampleAreas.length);
  let sample = 0;
  for (let element = 0; element < elementCount; element++) {
    const offset = element * elementNodeCount;
    const nodes = elements.subarray(offset, offset + elementNodeCount);
    const originX = nodePositions[2 * nodes[0]];
    const originY = nodePositions[2 * nodes[0] + 1];
    stiffnessBlock.fill(0);
    massBlock.fill(0);
    // Small transverse motion about a flat, uniformly prestressed equilibrium:
    // tension supplies the restoring force T∇²w, with bending rigidity neglected.
    // Isoparametric geometry uses the same basis for position and displacement.
    for (const {weight, shapes, derivativeFirst, derivativeSecond} of quadrature) {
      let x = originX;
      let y = originY;
      let firstX = 0;
      let firstY = 0;
      let secondX = 0;
      let secondY = 0;
      for (let node = 1; node < elementNodeCount; node++) {
        const deltaX = nodePositions[2 * nodes[node]] - originX;
        const deltaY = nodePositions[2 * nodes[node] + 1] - originY;
        x += shapes[node] * deltaX;
        y += shapes[node] * deltaY;
        firstX += derivativeFirst[node] * deltaX;
        firstY += derivativeFirst[node] * deltaY;
        secondX += derivativeSecond[node] * deltaX;
        secondY += derivativeSecond[node] * deltaY;
      }
      const determinant = firstX * secondY - firstY * secondX;
      if (!(determinant > 0) || !Number.isFinite(determinant)) {
        throw new RangeError(`Membrane triangle ${element} needs a finite positive Jacobian.`);
      }
      for (let node = 0; node < elementNodeCount; node++) {
        // ∇N = J⁻ᵀ∇ref N. Keep the determinant in the stiffness weight:
        // the two gradients divide by det² and the area multiplies by det.
        gradientX[node] = secondY * derivativeFirst[node] - firstY * derivativeSecond[node];
        gradientY[node] = firstX * derivativeSecond[node] - secondX * derivativeFirst[node];
      }
      const area = weight * determinant;
      samplePositions[3 * sample] = x;
      samplePositions[3 * sample + 1] = y;
      samplePositions[3 * sample + 2] = elevation;
      sampleAreas[sample++] = area;
      const stiffnessWeight = (tension * weight) / determinant;
      const massWeight = surfaceDensity * area;
      for (let row = 0; row < elementNodeCount; row++) {
        for (let column = row; column < elementNodeCount; column++) {
          const entry = row * elementNodeCount + column;
          const symmetric = column * elementNodeCount + row;
          stiffnessBlock[entry] +=
            stiffnessWeight *
            (gradientX[row] * gradientX[column] + gradientY[row] * gradientY[column]);
          massBlock[entry] += massWeight * (shapes[row] * shapes[column]);
          stiffnessBlock[symmetric] = stiffnessBlock[entry];
          massBlock[symmetric] = massBlock[entry];
        }
      }
    }
    stiffness.addBlock(nodes, stiffnessBlock);
    mass.addBlock(nodes, massBlock);
  }
  return {stiffness: stiffness.build(), mass: mass.build(), samplePositions, sampleAreas};
}

function createMembraneSurface(
  mesh: TriangleMesh2D,
  quadrature: TriangleQuadraturePoint[],
  samplePositions: Float64Array,
  sampleAreas: Float64Array,
  nodalModes: Float64Array,
  modeCount: number
): StructuralSurfaceQuadrature {
  const upperSampleCount = sampleAreas.length;
  const sampleCount = 2 * upperSampleCount;
  const positions = new Float64Array(3 * sampleCount);
  positions.set(samplePositions);
  positions.set(samplePositions, samplePositions.length);
  const areas = new Float64Array(sampleCount);
  areas.set(sampleAreas);
  areas.set(sampleAreas, upperSampleCount);
  const normals = new Float64Array(3 * sampleCount);
  const normalDisplacements = new Float64Array(sampleCount * modeCount);
  const {elements, elementNodeCount} = mesh;
  for (let sample = 0; sample < upperSampleCount; sample++) {
    const lower = sample + upperSampleCount;
    normals[3 * sample + 2] = 1;
    normals[3 * lower + 2] = -1;
    const {shapes} = quadrature[sample % quadrature.length];
    const offset = Math.floor(sample / quadrature.length) * elementNodeCount;
    for (let mode = 0; mode < modeCount; mode++) {
      let displacement = 0;
      for (let node = 0; node < elementNodeCount; node++) {
        displacement += shapes[node] * nodalModes[elements[offset + node] * modeCount + mode];
      }
      normalDisplacements[sample * modeCount + mode] = displacement;
      normalDisplacements[lower * modeCount + mode] = -displacement;
    }
  }
  return {sampleCount, modeCount, positions, normals, areas, normalDisplacements};
}
