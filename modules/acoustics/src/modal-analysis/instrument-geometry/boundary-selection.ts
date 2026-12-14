// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {computeBoundaryTriangleCrossProduct, type TetrahedralMesh} from '../mesh/tetrahedral-mesh';

/** Selects boundary triangle indices using xyz centroids in metres and outward unit normals.
 * The two arrays supplied to the predicate are scratch, reused for each triangle. */
export function selectBoundaryTriangles(
  mesh: TetrahedralMesh,
  predicate: (centroid: Float64Array, unitNormal: Float64Array) => boolean
): Uint32Array {
  const selected: number[] = [];
  const centroid = new Float64Array(3);
  const normal = new Float64Array(3);
  for (let offset = 0; offset < mesh.boundaryTriangles.length; offset += 3) {
    const length = computeTriangleDoubleArea(mesh, offset, normal);
    const first = 3 * mesh.boundaryTriangles[offset];
    const second = 3 * mesh.boundaryTriangles[offset + 1];
    const third = 3 * mesh.boundaryTriangles[offset + 2];
    for (let axis = 0; axis < 3; axis++) {
      centroid[axis] =
        (mesh.nodePositions[first + axis] +
          mesh.nodePositions[second + axis] +
          mesh.nodePositions[third + axis]) /
        3;
      normal[axis] /= length;
    }
    if (predicate(centroid, normal)) {
      selected.push(offset / 3);
    }
  }
  return Uint32Array.from(selected);
}

/** Sums the areas of the listed boundary triangles in m². Indices address triangles, not corners. */
export function computeBoundaryTriangleArea(
  mesh: TetrahedralMesh,
  triangleIndices: Uint32Array
): number {
  const cross = new Float64Array(3);
  let area = 0;
  for (const triangle of triangleIndices) {
    area += computeTriangleDoubleArea(mesh, 3 * triangle, cross) / 2;
  }
  return area;
}

/** Returns the radius in metres of a circle with the supplied area in m². */
export function computeEquivalentRadius(area: number): number {
  if (area < 0 || !Number.isFinite(area)) {
    throw new RangeError('Opening area must be finite and nonnegative.');
  }
  return Math.sqrt(area / Math.PI);
}

function computeTriangleDoubleArea(
  mesh: TetrahedralMesh,
  offset: number,
  cross: Float64Array
): number {
  const {nodePositions, boundaryTriangles} = mesh;
  if (offset + 2 >= boundaryTriangles.length) {
    throw new RangeError(`Boundary triangle ${offset / 3} is out of range.`);
  }
  computeBoundaryTriangleCrossProduct(
    nodePositions,
    boundaryTriangles[offset],
    boundaryTriangles[offset + 1],
    boundaryTriangles[offset + 2],
    cross
  );
  const doubleArea = Math.hypot(cross[0], cross[1], cross[2]);
  if (!(doubleArea > 0) || !Number.isFinite(doubleArea)) {
    throw new RangeError(`Boundary triangle ${offset / 3} must have finite positive area.`);
  }
  return doubleArea;
}
