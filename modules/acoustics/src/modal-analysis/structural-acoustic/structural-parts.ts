// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {computeDampingRatios} from '../damping';
import {
  computeSolidDisplaySamples,
  computeSolidModesForMesh,
  computeSolidSurfaceSamples,
  type SolidModalOptions
} from '../finite-element/solid-modal-model';
import {evaluateTetrahedralShapeFunctions} from '../finite-element/tetrahedral-elements';
import {
  computeBoundaryTriangleCrossProduct,
  getTetrahedralBoundaryFaceNodes,
  type TetrahedralMesh
} from '../mesh/tetrahedral-mesh';
import type {Vector3Tuple} from '../modal-model';
import {
  computeModalMultipoleMoments,
  computeRadiationDampingRatios,
  computeRadiationWeightsFromSurface
} from '../radiation';
import type {StructuralModalPart, StructuralSurfaceQuadrature} from './structural-acoustic-types';

/** Solves a structural solid once and returns modal frequencies (Hz), mass-normalized
 * displacements (kg⁻¹ᐟ²), and outward quadrature over its entire exterior (m²). */
export function createSolidStructuralPart(
  options: SolidModalOptions & {label: string}
): StructuralModalPart {
  const {mesh, eigenvectors, frequencies, statistics} = computeSolidModesForMesh(options);
  const {material, label} = options;
  const modeCount = frequencies.length;
  const faceNodes = getTetrahedralBoundaryFaceNodes(mesh);
  const display = computeSolidDisplaySamples(mesh, faceNodes, eigenvectors, modeCount, options);
  // Use the same centroid radiation approximation as createSolidModalModel for
  // compatible gains and damping. Coupling below integrates the quadratic faces.
  const radiationSurface = computeSolidSurfaceSamples(mesh, faceNodes, eigenvectors, frequencies);
  const moments = computeModalMultipoleMoments(radiationSurface);
  const radiationWeights = computeRadiationWeightsFromSurface(radiationSurface, {}, moments);
  const dampingRatios = computeDampingRatios(
    frequencies,
    options.damping ?? {kind: 'loss-factor', lossFactor: material.lossFactor}
  );
  if (options.includeRadiationDamping ?? true) {
    const radiationRatios = computeRadiationDampingRatios({...moments, frequencies});
    for (let mode = 0; mode < modeCount; mode++) {
      dampingRatios[mode] = Math.min(0.999, dampingRatios[mode] + radiationRatios[mode]);
    }
  }
  const modal = {
    ...display,
    modeCount,
    frequencies,
    dampingRatios,
    radiationWeights,
    material,
    label,
    statistics
  };
  const surface = computeSolidBoundaryQuadrature(mesh, faceNodes, eigenvectors, modeCount);
  return {label, material, modal, surface, statistics};
}

/** Returns the matching quadrature indices in surface order. Predicate positions are xyz in
 * metres and normals are outward unit xyz vectors. */
export function selectSurfaceSamples(
  surface: StructuralSurfaceQuadrature,
  predicate: (position: Vector3Tuple, normal: Vector3Tuple) => boolean
): Uint32Array {
  const {positions, normals, sampleCount} = surface;
  const indices: number[] = [];
  for (let sample = 0; sample < sampleCount; sample++) {
    const offset = 3 * sample;
    if (
      predicate(
        [positions[offset], positions[offset + 1], positions[offset + 2]],
        [normals[offset], normals[offset + 1], normals[offset + 2]]
      )
    ) {
      indices.push(sample);
    }
  }
  return Uint32Array.from(indices);
}

function computeSolidBoundaryQuadrature(
  mesh: TetrahedralMesh,
  faceNodes: Uint32Array,
  eigenvectors: Float64Array,
  modeCount: number
): StructuralSurfaceQuadrature {
  const {nodePositions, nodeCount, elementNodeCount} = mesh;
  const faceNodeCount = elementNodeCount === 10 ? 6 : 3;
  // Degree-two symmetric triangle rule for T10 faces, exact for φ·n on a
  // straight face. The centroid integrates a T4 face's linear field exactly.
  const points =
    faceNodeCount === 6
      ? [
          [2 / 3, 1 / 6, 1 / 6],
          [1 / 6, 2 / 3, 1 / 6],
          [1 / 6, 1 / 6, 2 / 3]
        ]
      : [[1 / 3, 1 / 3, 1 / 3]];
  // With barycentric coordinate λ_3=0, these are face corners and edges 01, 12, 20.
  const faceWeightIndices = [0, 1, 2, 4, 5, 6];
  const quadrature = points.map(point => {
    const weights = new Float64Array(elementNodeCount);
    evaluateTetrahedralShapeFunctions(Float64Array.of(...point, 0), weights, elementNodeCount);
    return {point, weights: faceWeightIndices.slice(0, faceNodeCount).map(index => weights[index])};
  });
  const sampleCount = (faceNodes.length / faceNodeCount) * quadrature.length;
  const positions = new Float64Array(3 * sampleCount);
  const normals = new Float64Array(3 * sampleCount);
  const areas = new Float64Array(sampleCount);
  const normalDisplacements = new Float64Array(sampleCount * modeCount);
  const normal = new Float64Array(3);
  const projected = new Float64Array(faceNodeCount);
  let sample = 0;
  for (let offset = 0; offset < faceNodes.length; offset += faceNodeCount) {
    const first = faceNodes[offset];
    const second = faceNodes[offset + 1];
    const third = faceNodes[offset + 2];
    computeBoundaryTriangleCrossProduct(nodePositions, first, second, third, normal);
    const doubleArea = Math.hypot(...normal);
    if (!(doubleArea > 0) || !Number.isFinite(doubleArea)) {
      throw new RangeError(
        `Boundary triangle ${offset / faceNodeCount} needs a finite positive area.`
      );
    }
    for (let axis = 0; axis < 3; axis++) {
      normal[axis] /= doubleArea;
    }
    for (const {point} of quadrature) {
      const position = 3 * sample;
      for (let axis = 0; axis < 3; axis++) {
        const origin = nodePositions[3 * first + axis];
        positions[position + axis] =
          origin +
          point[1] * (nodePositions[3 * second + axis] - origin) +
          point[2] * (nodePositions[3 * third + axis] - origin);
      }
      normals.set(normal, position);
      areas[sample++] = doubleArea / (2 * quadrature.length);
    }
    for (let mode = 0; mode < modeCount; mode++) {
      for (let node = 0; node < faceNodeCount; node++) {
        const degree = 3 * (mode * nodeCount + faceNodes[offset + node]);
        projected[node] =
          normal[0] * eigenvectors[degree] +
          normal[1] * eigenvectors[degree + 1] +
          normal[2] * eigenvectors[degree + 2];
      }
      const firstSample = sample - quadrature.length;
      for (let pointIndex = 0; pointIndex < quadrature.length; pointIndex++) {
        const {weights} = quadrature[pointIndex];
        let displacement = 0;
        for (let node = 0; node < faceNodeCount; node++) {
          displacement += weights[node] * projected[node];
        }
        normalDisplacements[(firstSample + pointIndex) * modeCount + mode] = displacement;
      }
    }
  }
  return {sampleCount, modeCount, positions, normals, areas, normalDisplacements};
}
