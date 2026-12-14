// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {computeDampingRatios, type DampingModel} from '../damping';
import {
  type GeneralizedEigenOptions,
  solveSparseGeneralizedEigenproblem
} from '../linear-algebra/lanczos';
import {applyDirichletConstraints, reduceSparseMatrix} from '../linear-algebra/sparse-matrix';
import type {MaterialProperties} from '../materials';
import type {ModalModel} from '../modal-model';
import {
  computeBoundaryNodeNormals,
  computeBoundaryTriangleCrossProduct,
  computeTetrahedralMeshVolume,
  convertToQuadraticTetrahedralMesh,
  getTetrahedralBoundaryFaceNodes,
  TETRAHEDRAL_EDGES,
  type TetrahedralMesh
} from '../mesh/tetrahedral-mesh';
import {computeTetrahedralMeshSamples} from '../mesh/tetrahedral-mesh-sampling';
import {validateModeCount, validatePositiveParameter} from '../modal-sampling';
import {
  computeModalMultipoleMoments,
  computeRadiationDampingRatios,
  computeRadiationWeightsFromSurface
} from '../radiation';
import {assembleSolidMatrices, type SolidAssemblyOptions} from './tetrahedral-elements';

/** Configures an elastic solid, with geometry in metres and material in SI units. */
export interface SolidModalOptions extends SolidAssemblyOptions {
  mesh: TetrahedralMesh;
  material: MaterialProperties;
  /** Maximum mode count, after optional rigid-body removal. */
  modeCount: number;
  /** Nodes clamped in all three components. When elevating T4, edges with two clamped ends
   * also have their new midpoints clamped. */
  fixedNodes?: Uint32Array;
  /** Defaults to elevating a T4 input to T10. An input already using T10 retains its order. */
  elementOrder?: 'linear' | 'quadratic';
  /** Defaults to true for a free body and false when any nodes are fixed. */
  excludeRigidBodyModes?: boolean;
  /** Rigid-mode verification ceiling in Hz, default 0.001 times the first elastic frequency. */
  rigidBodyFrequencyThreshold?: number;
  /** Defaults to a constant damping ratio η/2, using the material loss factor η. */
  damping?: DampingModel;
  /** Adds compact-source radiation damping by default. */
  includeRadiationDamping?: boolean;
  /** Packed xyz sample positions in metres. Defaults to all boundary nodes in mesh order. */
  vertexPositions?: Float32Array;
  /** Packed xyz directions, normalized for projection. Defaults to interpolated boundary node normals. */
  vertexNormals?: Float32Array;
  label?: string;
  /** Sparse shift-invert controls. A free or partially restrained body requires a negative shift. */
  eigenOptions?: Partial<GeneralizedEigenOptions>;
}

/** Solid solve diagnostics. Degree count includes clamped degrees; times are in seconds.
 * Factorization is part of eigenSolveSeconds when the eigensolver supplies no separate timing. */
export interface SolidModalStatistics {
  degreeCount: number;
  nodeCount: number;
  elementCount: number;
  stiffnessNonzeroCount: number;
  massNonzeroCount: number;
  assemblySeconds: number;
  factorizationSeconds?: number;
  eigenSolveSeconds: number;
  /** Maximum relative residual on unconstrained degrees, using backward error for rigid modes. */
  maximumResidualNorm: number;
}

/** Computes ascending solid eigenvalues (s⁻²) and frequencies (Hz), with mode-major,
 * mass-normalized xyz displacement vectors (kg⁻¹ᐟ²) on the working mesh, including fixed nodes. */
export function computeSolidModesForMesh(options: SolidModalOptions): {
  mesh: TetrahedralMesh;
  frequencies: Float64Array;
  eigenvalues: Float64Array;
  eigenvectors: Float64Array;
  residualNorms: Float64Array;
  /** Effective shift-invert shift in s⁻², when an eigensolve was needed. */
  shift?: number;
  statistics: SolidModalStatistics;
} {
  const assemblyStart = Date.now();
  const {
    material,
    fixedNodes,
    excludeRigidBodyModes = !fixedNodes?.length,
    eigenOptions,
    rigidBodyFrequencyThreshold
  } = options;
  const modeCount = validateModeCount(options.modeCount);
  if (rigidBodyFrequencyThreshold !== undefined) {
    validatePositiveParameter(rigidBodyFrequencyThreshold, 'rigidBodyFrequencyThreshold');
  }
  if (options.axialSprings?.some(({nodes}) => nodes.some(node => node >= options.mesh.nodeCount))) {
    throw new RangeError('Solid axial spring nodes must be valid input node indices.');
  }
  const elevated = options.mesh.elementNodeCount === 4 && options.elementOrder !== 'linear';
  const mesh = elevated ? convertToQuadraticTetrahedralMesh(options.mesh) : options.mesh;
  const matrices = assembleSolidMatrices(mesh, material, options);
  let {stiffness, mass} = matrices;
  const {degreeCount} = matrices;
  const constraints = createSolidConstraints(mesh, options.mesh.nodeCount, fixedNodes, elevated);
  let keptDegrees: Int32Array | undefined;
  if (fixedNodes?.length) {
    ({matrix: stiffness, keptDegrees} = applyDirichletConstraints(stiffness, constraints));
    mass = reduceSparseMatrix(mass, keptDegrees);
  }
  const rigidCount = countRigidSolidModes(options.mesh.nodePositions, fixedNodes);
  const skipCount = excludeRigidBodyModes ? rigidCount : 0;
  const reducedDegreeCount = stiffness.rowCount;
  const requested =
    modeCount === 0 || reducedDegreeCount <= skipCount
      ? 0
      : Math.min(reducedDegreeCount, modeCount + skipCount);
  const assemblySeconds = (Date.now() - assemblyStart) / 1000;
  const eigenStart = Date.now();
  const shift =
    eigenOptions?.shift ??
    (requested > 0 ? -estimateSolidEigenvalueScale(mesh, material) : undefined);
  if (requested > 0 && rigidCount > 0 && shift !== undefined && !(shift < 0)) {
    throw new RangeError('Solid bodies with rigid modes need a negative eigensolver shift.');
  }
  const modes = solveSparseGeneralizedEigenproblem(
    stiffness,
    mass,
    {
      // The starting block must cover the rigid eigenspace and elastic multiplicities.
      // Leave room for inverse iterations beyond that block, especially for larger requests.
      lanczosVectorCount: Math.min(
        reducedDegreeCount,
        Math.max(2 * requested + 20, requested + 40, Math.min(256, 6 * requested + 4))
      ),
      ...eigenOptions,
      modeCount: requested,
      shift
    },
    1e-7
  );
  const eigenSolveSeconds = (Date.now() - eigenStart) / 1000;
  if (!modes.converged) {
    throw new Error(`Solid eigensolver did not converge (residuals ${modes.residualNorms}).`);
  }

  const firstMode = requested === 0 ? 0 : skipCount;
  if (firstMode > 0) {
    const firstElasticFrequency = computeFrequency(modes.eigenvalues[firstMode]);
    const ceiling = rigidBodyFrequencyThreshold ?? 0.001 * firstElasticFrequency;
    if (
      !(firstElasticFrequency > ceiling) ||
      modes.eigenvalues
        .subarray(0, firstMode)
        .some(value => computeFrequency(Math.abs(value)) > ceiling)
    ) {
      throw new Error(
        `Solid eigensolver could not verify ${firstMode} rigid-body modes below ${ceiling} Hz.`
      );
    }
  }

  const eigenvalues = modes.eigenvalues.subarray(firstMode);
  const residualNorms = modes.residualNorms.subarray(firstMode);
  const frequencies = Float64Array.from(eigenvalues, computeFrequency);
  let eigenvectors = modes.eigenvectors.subarray(firstMode * reducedDegreeCount);
  if (keptDegrees) {
    eigenvectors = new Float64Array(eigenvalues.length * degreeCount);
    for (let mode = 0; mode < eigenvalues.length; mode++) {
      for (let degree = 0; degree < reducedDegreeCount; degree++) {
        eigenvectors[mode * degreeCount + keptDegrees[degree]] =
          modes.eigenvectors[(mode + firstMode) * reducedDegreeCount + degree];
      }
    }
  }
  let maximumResidualNorm = 0;
  for (const residual of residualNorms) {
    maximumResidualNorm = Math.max(maximumResidualNorm, residual);
  }
  return {
    mesh,
    eigenvalues,
    frequencies,
    eigenvectors,
    residualNorms,
    shift: requested > 0 ? shift : undefined,
    statistics: {
      degreeCount,
      nodeCount: mesh.nodeCount,
      elementCount: mesh.elementCount,
      stiffnessNonzeroCount: countNonzeroValues(stiffness.values),
      massNonzeroCount: countNonzeroValues(mass.values),
      assemblySeconds,
      eigenSolveSeconds,
      maximumResidualNorm
    }
  };
}

function computeFrequency(eigenvalue: number): number {
  return Math.sqrt(Math.max(0, eigenvalue)) / (2 * Math.PI);
}

function countNonzeroValues(values: Float64Array): number {
  let count = 0;
  for (const value of values) {
    count += Number(value !== 0);
  }
  return count;
}

function createSolidConstraints(
  mesh: TetrahedralMesh,
  inputNodeCount: number,
  fixedNodes: Uint32Array | undefined,
  elevated: boolean
): Uint8Array {
  const constrained = new Uint8Array(3 * mesh.nodeCount);
  for (const node of fixedNodes ?? []) {
    if (node >= inputNodeCount) {
      throw new RangeError(`Fixed node ${node} is outside the input mesh.`);
    }
    constrained.fill(1, 3 * node, 3 * node + 3);
  }
  if (elevated && fixedNodes?.length) {
    const {elements} = mesh;
    for (let offset = 0; offset < elements.length; offset += 10) {
      for (let edgeIndex = 0; edgeIndex < TETRAHEDRAL_EDGES.length; edgeIndex++) {
        const [first, second] = TETRAHEDRAL_EDGES[edgeIndex];
        if (
          constrained[3 * elements[offset + first]] &&
          constrained[3 * elements[offset + second]]
        ) {
          const degree = 3 * elements[offset + 4 + edgeIndex];
          constrained.fill(1, degree, degree + 3);
        }
      }
    }
  }
  return constrained;
}

function countRigidSolidModes(positions: Float64Array, fixedNodes?: Uint32Array): number {
  if (!fixedNodes?.length) {
    return 6;
  }
  // One fixed point leaves three rotations; a fixed line leaves its axial rotation.
  const origin = 3 * fixedNodes[0];
  let directionX = 0;
  let directionY = 0;
  let directionZ = 0;
  let directionLength = 0;
  for (const node of fixedNodes) {
    const offset = 3 * node;
    const x = positions[offset] - positions[origin];
    const y = positions[offset + 1] - positions[origin + 1];
    const z = positions[offset + 2] - positions[origin + 2];
    const length = Math.hypot(x, y, z);
    if (directionLength === 0) {
      directionX = x;
      directionY = y;
      directionZ = z;
      directionLength = length;
    } else if (
      Math.hypot(
        directionY * z - directionZ * y,
        directionZ * x - directionX * z,
        directionX * y - directionY * x
      ) >
      64 * Number.EPSILON * directionLength * length
    ) {
      return 0;
    }
  }
  return directionLength > 0 ? 1 : 3;
}

function estimateSolidEigenvalueScale(mesh: TetrahedralMesh, material: MaterialProperties): number {
  const minimum = new Float64Array(3).fill(Infinity);
  const maximum = new Float64Array(3).fill(-Infinity);
  for (let degree = 0; degree < mesh.nodePositions.length; degree++) {
    const axis = degree % 3;
    const position = mesh.nodePositions[degree];
    minimum[axis] = Math.min(minimum[axis], position);
    maximum[axis] = Math.max(maximum[axis], position);
  }
  const width = maximum[0] - minimum[0];
  const depth = maximum[1] - minimum[1];
  const height = maximum[2] - minimum[2];
  const length = Math.max(width, depth, height);
  const {boundaryTriangles, nodePositions} = mesh;
  const cross = new Float64Array(3);
  let area = 0;
  for (let face = 0; face < boundaryTriangles.length; face += 3) {
    computeBoundaryTriangleCrossProduct(
      nodePositions,
      boundaryTriangles[face],
      boundaryTriangles[face + 1],
      boundaryTriangles[face + 2],
      cross
    );
    area += Math.hypot(cross[0], cross[1], cross[2]) / 2;
  }
  // Four times volume over area tracks the cross-section of slender bars and
  // thin shells even when all three bounding-box spans are large.
  const sectionSize = area > 0 ? (4 * computeTetrahedralMeshVolume(mesh)) / area : Infinity;
  const slenderness = Math.min(width, depth, height, sectionSize) / length;
  // Keep the shift close to zero on the scale of the lowest elastic modes.
  return 0.1 * (material.youngsModulus / material.density) * (slenderness / length) ** 2;
}

/** Samples unit-modal-mass solid displacements (kg⁻¹ᐟ²) and returns resonances in Hz.
 * Scalar mode shapes are projections on the returned xyz directions. */
export function createSolidModalModel(
  options: SolidModalOptions
): ModalModel & {statistics: SolidModalStatistics} {
  const {mesh, eigenvectors, frequencies, statistics} = computeSolidModesForMesh(options);
  const {material, label} = options;
  const modeCount = frequencies.length;
  const faceNodes = getTetrahedralBoundaryFaceNodes(mesh);
  const samples = computeSolidDisplaySamples(mesh, faceNodes, eigenvectors, modeCount, options);
  const surface = computeSolidSurfaceSamples(mesh, faceNodes, eigenvectors, frequencies);
  // Surface samples already contain u · n for the full normal; the radiation helper
  // interprets values as already projected when sampleNormals is omitted.
  const moments = computeModalMultipoleMoments(surface);
  const radiationWeights = computeRadiationWeightsFromSurface(surface, {}, moments);
  const dampingRatios = computeDampingRatios(
    frequencies,
    options.damping ?? {kind: 'loss-factor', lossFactor: material.lossFactor}
  );
  if (options.includeRadiationDamping ?? true) {
    const ratios = computeRadiationDampingRatios({...moments, frequencies});
    for (let mode = 0; mode < modeCount; mode++) {
      dampingRatios[mode] = Math.min(0.999, dampingRatios[mode] + ratios[mode]);
    }
  }
  return {
    ...samples,
    modeCount,
    frequencies,
    dampingRatios,
    radiationWeights,
    material,
    label,
    statistics
  };
}

/** Uses existing eigenvectors to sample structural displacements in kg⁻¹ᐟ² at xyz positions in metres. @internal */
export function computeSolidDisplaySamples(
  mesh: TetrahedralMesh,
  faceNodes: Uint32Array,
  eigenvectors: Float64Array,
  modeCount: number,
  {vertexPositions: requestedPositions, vertexNormals}: SolidModalOptions
) {
  const nodesPerSample = requestedPositions ? mesh.elementNodeCount : 1;
  const {nodeIndices, weights} = requestedPositions
    ? computeTetrahedralMeshSamples(mesh, requestedPositions)
    : {nodeIndices: Uint32Array.from(new Set(faceNodes)).sort(), weights: undefined};
  const vertexCount = nodeIndices.length / nodesPerSample;
  const vertexPositions = requestedPositions ?? new Float32Array(3 * vertexCount);
  if (vertexNormals && vertexNormals.length !== vertexPositions.length) {
    throw new RangeError('vertexNormals must match the solid model vertex positions.');
  }
  const boundaryNormals = vertexNormals ? undefined : computeBoundaryNodeNormals(mesh);
  const modeShapes = new Float32Array(vertexCount * modeCount);
  const modeShapeVectors = new Float32Array(3 * modeShapes.length);
  const displacementDirections = new Float32Array(3 * vertexCount);
  const normal = new Float64Array(3);
  const displacement = new Float64Array(3);
  for (let vertex = 0; vertex < vertexCount; vertex++) {
    const position = 3 * vertex;
    const nodeOffset = vertex * nodesPerSample;
    if (!requestedPositions) {
      const source = 3 * nodeIndices[vertex];
      for (let component = 0; component < 3; component++) {
        vertexPositions[position + component] = mesh.nodePositions[source + component];
      }
    }
    if (vertexNormals) {
      normal[0] = vertexNormals[position];
      normal[1] = vertexNormals[position + 1];
      normal[2] = vertexNormals[position + 2];
    } else if (boundaryNormals) {
      interpolateSolidVector(
        boundaryNormals,
        0,
        nodeIndices,
        nodeOffset,
        weights,
        nodesPerSample,
        normal
      );
    }
    const length = Math.hypot(normal[0], normal[1], normal[2]);
    if (!Number.isFinite(length)) {
      throw new RangeError('vertexNormals must be finite.');
    }
    if (length > 0) {
      normal[0] /= length;
      normal[1] /= length;
      normal[2] /= length;
      displacementDirections.set(normal, position);
    }
    for (let mode = 0; mode < modeCount; mode++) {
      const sample = vertex * modeCount + mode;
      interpolateSolidVector(
        eigenvectors,
        mode * 3 * mesh.nodeCount,
        nodeIndices,
        nodeOffset,
        weights,
        nodesPerSample,
        displacement
      );
      modeShapeVectors.set(displacement, 3 * sample);
      modeShapes[sample] =
        normal[0] * displacement[0] + normal[1] * displacement[1] + normal[2] * displacement[2];
    }
  }
  return {vertexPositions, vertexCount, displacementDirections, modeShapeVectors, modeShapes};
}

function interpolateSolidVector(
  values: Float32Array | Float64Array,
  offset: number,
  nodeIndices: Uint32Array,
  nodeOffset: number,
  weights: Float64Array | undefined,
  count: number,
  result: Float64Array
): void {
  result.fill(0);
  for (let index = nodeOffset; index < nodeOffset + count; index++) {
    const degree = offset + 3 * nodeIndices[index];
    const weight = weights ? weights[index] : 1;
    result[0] += weight * values[degree];
    result[1] += weight * values[degree + 1];
    result[2] += weight * values[degree + 2];
  }
}

/** Samples normal displacements in kg⁻¹ᐟ² at boundary centroids with areas in m². @internal */
export function computeSolidSurfaceSamples(
  mesh: TetrahedralMesh,
  faceNodes: Uint32Array,
  eigenvectors: Float64Array,
  frequencies: Float64Array
) {
  const modeCount = frequencies.length;
  const faceNodeCount = mesh.elementNodeCount === 4 ? 3 : 6;
  const sampleCount = modeCount === 0 ? 0 : faceNodes.length / faceNodeCount;
  const samplePositions = new Float64Array(3 * sampleCount);
  const sampleAreas = new Float64Array(sampleCount);
  const modeShapes = new Float64Array(sampleCount * modeCount);
  const cross = new Float64Array(3);
  const {nodePositions, nodeCount} = mesh;
  for (let face = 0; face < sampleCount; face++) {
    const offset = face * faceNodeCount;
    const first = faceNodes[offset];
    const second = faceNodes[offset + 1];
    const third = faceNodes[offset + 2];
    computeBoundaryTriangleCrossProduct(nodePositions, first, second, third, cross);
    const doubleArea = Math.hypot(cross[0], cross[1], cross[2]);
    if (!(doubleArea > 0) || !Number.isFinite(doubleArea)) {
      throw new RangeError(`Boundary triangle ${face} needs a finite positive area.`);
    }
    sampleAreas[face] = doubleArea / 2;
    for (let axis = 0; axis < 3; axis++) {
      samplePositions[3 * face + axis] =
        (nodePositions[3 * first + axis] +
          nodePositions[3 * second + axis] +
          nodePositions[3 * third + axis]) /
        3;
    }
    for (let mode = 0; mode < modeCount; mode++) {
      let projected = 0;
      for (let index = 0; index < faceNodeCount; index++) {
        const degree = 3 * (mode * nodeCount + faceNodes[offset + index]);
        // Barycentric coordinates are 1/3 on the face and zero at the opposite corner.
        const weight = faceNodeCount === 3 ? 1 / 3 : index < 3 ? -1 / 9 : 4 / 9;
        projected +=
          weight *
          (cross[0] * eigenvectors[degree] +
            cross[1] * eigenvectors[degree + 1] +
            cross[2] * eigenvectors[degree + 2]);
      }
      modeShapes[face * modeCount + mode] = projected / doubleArea;
    }
  }
  return {frequencies, modeCount, modeShapes, samplePositions, sampleAreas};
}
