// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {evaluateTetrahedralShapeFunctions} from '../finite-element/tetrahedral-elements';
import {type CompressedSparseRowMatrix, SparseMatrixBuilder} from '../linear-algebra/sparse-matrix';
import {
  computeBoundaryTriangleCrossProduct,
  computeTetrahedralJacobian,
  getTetrahedralBoundaryFaceNodes,
  TETRAHEDRAL_EDGES,
  type TetrahedralMesh,
  validateTetrahedralMesh
} from '../mesh/tetrahedral-mesh';

// Same degree-two tetrahedron rule used by the solid assembler, with equal element-mean weights.
const STIFFNESS_POINT = (5 + 3 * Math.sqrt(5)) / 20;
const STIFFNESS_OTHER = (1 - STIFFNESS_POINT) / 3;
const QUADRATIC_VOLUME_MASS = computeQuadraticVolumeMass();
const QUADRATIC_SURFACE_MASS = computeQuadraticSurfaceMass();
const LINEAR_VOLUME_MASS = computeLinearSimplexMass(4);
const LINEAR_SURFACE_MASS = computeLinearSimplexMass(3);

/** Assembles scalar stiffness H in metres and volume mass Q in m³, with one degree per node.
 * The mesh uses straight-sided T4 or T10 elements. Consistent mass is exact for these elements.
 * Lumped T4 mass uses row sums. Lumped T10 mass uses HRZ diagonal scaling to preserve both
 * positivity and volume, since row summation at T10 corner nodes gives negative weights. */
export function assembleAcousticMatrices(
  mesh: TetrahedralMesh,
  options: {mass?: 'consistent' | 'lumped'} = {}
): {
  stiffness: CompressedSparseRowMatrix;
  volumeMass: CompressedSparseRowMatrix;
  degreeCount: number;
} {
  validateTetrahedralMesh(mesh);
  const {elements, elementNodeCount, nodePositions, nodeCount: degreeCount} = mesh;
  const stiffnessBuilder = new SparseMatrixBuilder(degreeCount, degreeCount);
  const massBuilder = new SparseMatrixBuilder(degreeCount, degreeCount);
  const quadratic = elementNodeCount === 10;
  const referenceMass = quadratic ? QUADRATIC_VOLUME_MASS : LINEAR_VOLUME_MASS;
  const diagonalStride = elementNodeCount + 1;
  let referenceTrace = 0;
  for (let node = 0; node < elementNodeCount; node++) {
    referenceTrace += referenceMass[node * diagonalStride];
  }
  const elementStiffness = new Float64Array(elementNodeCount ** 2);
  const elementMass = new Float64Array(referenceMass.length);
  const linearGradients = new Float64Array(12);
  const quadraticGradients = new Float64Array(30);
  const barycentric = new Float64Array(4);

  for (let offset = 0; offset < elements.length; offset += elementNodeCount) {
    const nodes = elements.subarray(offset, offset + elementNodeCount);
    const determinant = computeTetrahedralJacobian(
      nodePositions,
      nodes[0],
      nodes[1],
      nodes[2],
      nodes[3],
      linearGradients
    );
    if (!(determinant > 0) || !Number.isFinite(determinant)) {
      throw new RangeError(
        `Acoustic tetrahedron ${offset / elementNodeCount} needs a finite positive Jacobian.`
      );
    }
    const volume = determinant / 6;
    elementStiffness.fill(0);
    if (quadratic) {
      for (let sample = 0; sample < 4; sample++) {
        barycentric.fill(STIFFNESS_OTHER);
        barycentric[sample] = STIFFNESS_POINT;
        computeQuadraticGradients(barycentric, linearGradients, quadraticGradients);
        addGradientProducts(elementStiffness, quadraticGradients, volume / 4);
      }
    } else {
      addGradientProducts(elementStiffness, linearGradients, volume);
    }
    stiffnessBuilder.addBlock(nodes, elementStiffness);
    if (options.mass === 'lumped') {
      for (let node = 0; node < elementNodeCount; node++) {
        const fraction = referenceMass[node * diagonalStride] / referenceTrace;
        massBuilder.add(nodes[node], nodes[node], volume * fraction);
      }
    } else {
      scaleReferenceMass(elementMass, referenceMass, volume);
      massBuilder.addBlock(nodes, elementMass);
    }
  }
  return {stiffness: stiffnessBuilder.build(), volumeMass: massBuilder.build(), degreeCount};
}

/** Assembles the acoustic boundary mass ∫ N Nᵀ dS in m² on the listed boundary triangle
 * indices, using T3 or T6 traces of the volume basis. The matrix addresses all volume nodes. */
export function assembleAcousticBoundaryMass(
  mesh: TetrahedralMesh,
  boundaryTriangles: Uint32Array
): CompressedSparseRowMatrix {
  validateTetrahedralMesh(mesh);
  const quadratic = mesh.elementNodeCount === 10;
  const faceNodeCount = quadratic ? 6 : 3;
  const faceNodes = getTetrahedralBoundaryFaceNodes(mesh);
  const referenceMass = quadratic ? QUADRATIC_SURFACE_MASS : LINEAR_SURFACE_MASS;
  const elementMass = new Float64Array(referenceMass.length);
  const builder = new SparseMatrixBuilder(mesh.nodeCount, mesh.nodeCount);
  const cross = new Float64Array(3);
  for (const triangle of boundaryTriangles) {
    const offset = triangle * faceNodeCount;
    if (offset >= faceNodes.length) {
      throw new RangeError(`Acoustic boundary triangle ${triangle} is out of range.`);
    }
    const nodes = faceNodes.subarray(offset, offset + faceNodeCount);
    computeBoundaryTriangleCrossProduct(mesh.nodePositions, nodes[0], nodes[1], nodes[2], cross);
    const area = Math.hypot(cross[0], cross[1], cross[2]) / 2;
    if (!(area > 0) || !Number.isFinite(area)) {
      throw new RangeError(
        `Acoustic boundary triangle ${triangle} must have finite positive area.`
      );
    }
    scaleReferenceMass(elementMass, referenceMass, area);
    builder.addBlock(nodes, elementMass);
  }
  return builder.build();
}

function computeLinearSimplexMass(nodeCount: number): Float64Array {
  // The simplex means of λᵢλⱼ are (1 + δᵢⱼ) / ((d+1)(d+2)).
  return Float64Array.from(
    {length: nodeCount ** 2},
    (_, entry) => (entry % (nodeCount + 1) === 0 ? 2 : 1) / (nodeCount * (nodeCount + 1))
  );
}

function computeQuadraticVolumeMass(): Float64Array {
  // The solid assembler uses the same Keast 11-point degree-four rule, normalized to element mean.
  // doi:10.1016/0045-7825(86)90059-9
  const referenceMass = new Float64Array(100);
  const barycentric = new Float64Array(4);
  const weights = new Float64Array(10);
  function addSample(weight: number): void {
    evaluateTetrahedralShapeFunctions(barycentric, weights, 10);
    addShapeProducts(referenceMass, weights, weight);
  }
  barycentric.fill(0.25);
  addSample(-0.07893333333333333);
  for (let corner = 0; corner < 4; corner++) {
    barycentric.fill(1 / 14);
    barycentric[corner] = 11 / 14;
    addSample(0.04573333333333333);
  }
  const edgePoint = (1 + Math.sqrt(5 / 14)) / 4;
  for (const [first, second] of TETRAHEDRAL_EDGES) {
    barycentric.fill(0.5 - edgePoint);
    barycentric[first] = edgePoint;
    barycentric[second] = edgePoint;
    addSample(0.14933333333333335);
  }
  return referenceMass;
}

function computeQuadraticSurfaceMass(): Float64Array {
  // Dunavant's six-point degree-four triangle rule, normalized to face mean.
  // doi:10.1002/nme.1620210612
  const referenceMass = new Float64Array(36);
  const barycentric = new Float64Array(4);
  const tetrahedralWeights = new Float64Array(10);
  const faceWeights = new Float64Array(6);
  for (const [point, weight] of [
    [0.10810301816807, 0.223381589678011],
    [0.816847572980459, 0.109951743655322]
  ]) {
    for (let corner = 0; corner < 3; corner++) {
      barycentric.fill((1 - point) / 2, 0, 3);
      barycentric[corner] = point;
      evaluateTetrahedralShapeFunctions(barycentric, tetrahedralWeights, 10);
      // λ₃ = 0. Trace order is corners 0, 1, 2 then edges 01, 12, 02, as in the boundary helper.
      faceWeights.set(tetrahedralWeights.subarray(0, 3));
      faceWeights.set(tetrahedralWeights.subarray(4, 7), 3);
      addShapeProducts(referenceMass, faceWeights, weight);
    }
  }
  return referenceMass;
}

function addShapeProducts(matrix: Float64Array, shapes: Float64Array, weight: number): void {
  const count = shapes.length;
  for (let row = 0; row < count; row++) {
    for (let column = 0; column < count; column++) {
      matrix[row * count + column] += weight * (shapes[row] * shapes[column]);
    }
  }
}

function scaleReferenceMass(target: Float64Array, reference: Float64Array, measure: number): void {
  for (let entry = 0; entry < reference.length; entry++) {
    target[entry] = measure * reference[entry];
  }
}

function computeQuadraticGradients(
  barycentric: Float64Array,
  linearGradients: Float64Array,
  gradients: Float64Array
): void {
  // Differentiate the shared quadratic basis λ(2λ−1) at corners and 4λᵢλⱼ on edges.
  for (let corner = 0; corner < 4; corner++) {
    const scale = 4 * barycentric[corner] - 1;
    for (let axis = 0; axis < 3; axis++) {
      gradients[3 * corner + axis] = scale * linearGradients[3 * corner + axis];
    }
  }
  for (let edge = 0; edge < TETRAHEDRAL_EDGES.length; edge++) {
    const [first, second] = TETRAHEDRAL_EDGES[edge];
    for (let axis = 0; axis < 3; axis++) {
      gradients[3 * (4 + edge) + axis] =
        4 *
        (barycentric[first] * linearGradients[3 * second + axis] +
          barycentric[second] * linearGradients[3 * first + axis]);
    }
  }
}

function addGradientProducts(matrix: Float64Array, gradients: Float64Array, volume: number): void {
  const count = gradients.length / 3;
  for (let row = 0; row < count; row++) {
    const first = 3 * row;
    for (let column = row; column < count; column++) {
      const second = 3 * column;
      const dot =
        gradients[first] * gradients[second] +
        gradients[first + 1] * gradients[second + 1] +
        gradients[first + 2] * gradients[second + 2];
      const value = matrix[row * count + column] + volume * dot;
      matrix[row * count + column] = value;
      matrix[column * count + row] = value;
    }
  }
}
