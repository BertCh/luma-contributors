// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {describe, expect, it} from 'vitest';
import {
  computeBoundaryTriangleArea,
  computeEquivalentRadius,
  selectBoundaryTriangles
} from '../../../src/modal-analysis/instrument-geometry/boundary-selection';
import {
  createStructuredGridTetrahedralMesh,
  type StructuredGridMesh
} from '../../../src/modal-analysis/instrument-geometry/structured-grid-mesh';
import {createBoxTetrahedralMesh} from '../../../src/modal-analysis/mesh/tetrahedral-box';
import {
  computeTetrahedralMeshVolume,
  type TetrahedralMesh
} from '../../../src/modal-analysis/mesh/tetrahedral-mesh';

function getElementPositions(mesh: TetrahedralMesh): number[][] {
  return Array.from(mesh.elements, node =>
    Array.from(mesh.nodePositions.subarray(3 * node, 3 * node + 3))
  );
}

function getInterfaceFaces(result: StructuredGridMesh, triangles: Uint32Array): string[] {
  return Array.from(triangles, triangle => {
    const corners = result.mesh.boundaryTriangles.subarray(3 * triangle, 3 * triangle + 3);
    return Array.from(corners, node =>
      Array.from(result.mesh.nodePositions.subarray(3 * node, 3 * node + 3)).join(',')
    )
      .sort()
      .join('|');
  }).sort();
}

describe('structured-grid tetrahedral mesh', () => {
  it('uses the same oriented six-tet split as the box mesher', () => {
    const options = {size: [2, 3, 4], divisions: [2, 3, 2], origin: [-1, 2, 3]} as const;
    const {mesh, cellOfElement} = createStructuredGridTetrahedralMesh(options);
    expect(getElementPositions(mesh)).toEqual(
      getElementPositions(createBoxTetrahedralMesh(options))
    );
    expect(mesh.nodeCount).toBe(36);
    expect(mesh.elementCount).toBe(72);
    expect(computeTetrahedralMeshVolume(mesh)).toBeCloseTo(24, 12);
    expect(cellOfElement).toEqual(
      Uint32Array.from({length: 72}, (_, element) => Math.floor(element / 6))
    );
  });

  it('compacts complementary masks and exactly matches their deformed interface', () => {
    const mask = Uint8Array.from({length: 12}, (_, cell) => Number(cell % 3 !== 0));
    const options = {
      divisions: [3, 2, 2],
      axisCoordinates: [
        Float64Array.of(0, 1, 1.5, 3),
        Float64Array.of(0, 1, 3),
        Float64Array.of(0, 1, 2)
      ],
      mapPosition: (position: Float64Array, gridIndex: readonly [number, number, number]) => {
        expect(position[2]).toBe(gridIndex[2]);
        position[0] += 0.25 * position[2];
      }
    } as const;
    const left = createStructuredGridTetrahedralMesh({
      ...options,
      includeCell: indexX => indexX === 0
    });
    const right = createStructuredGridTetrahedralMesh({...options, cellMask: mask});
    expect(left.mesh.nodeCount).toBe(18);
    expect(right.mesh.nodeCount).toBe(27);
    expect(left.mesh.elementCount).toBe(24);
    expect(right.mesh.elementCount).toBe(48);
    expect(
      left.nodeGridIndices.filter((_, index) => index % 3 === 0).every(index => index <= 1)
    ).toBe(true);
    expect(
      right.nodeGridIndices.filter((_, index) => index % 3 === 0).every(index => index >= 1)
    ).toBe(true);
    expect([...new Set(left.cellOfElement)]).toEqual([0, 3, 6, 9]);
    expect([...new Set(right.cellOfElement)]).toEqual([1, 2, 4, 5, 7, 8, 10, 11]);
    expect(computeTetrahedralMeshVolume(left.mesh)).toBeCloseTo(6, 12);
    expect(computeTetrahedralMeshVolume(right.mesh)).toBeCloseTo(12, 12);

    const leftFaces = selectBoundaryTriangles(
      left.mesh,
      (centroid, normal) =>
        Math.abs(centroid[0] - 0.25 * centroid[2] - 1) < 1e-12 &&
        normal[0] > 0.9 &&
        normal[2] < -0.2
    );
    const rightFaces = selectBoundaryTriangles(
      right.mesh,
      (centroid, normal) =>
        Math.abs(centroid[0] - 0.25 * centroid[2] - 1) < 1e-12 &&
        normal[0] < -0.9 &&
        normal[2] > 0.2
    );
    const expectedArea = 6 * Math.hypot(1, 0.25);
    const area = computeBoundaryTriangleArea(left.mesh, leftFaces);
    expect(leftFaces.length).toBe(8);
    expect(getInterfaceFaces(left, leftFaces)).toEqual(getInterfaceFaces(right, rightFaces));
    expect(area).toBeCloseTo(expectedArea, 12);
    expect(computeBoundaryTriangleArea(right.mesh, rightFaces)).toBeCloseTo(expectedArea, 12);
    expect(computeEquivalentRadius(area)).toBeCloseTo(Math.sqrt(expectedArea / Math.PI), 12);
    const transferred = structuredClone(left);
    expect(transferred).toEqual(left);
    console.log(
      'Complementary meshes: 24 + 48 tets, 8 identical interface triangles, area m²',
      area
    );
  });

  it('rejects an inverted or collapsed mapping and can represent an empty mask', () => {
    const options = {size: [1, 1, 1], divisions: [1, 1, 1]} as const;
    for (const scale of [-1, 0]) {
      expect(() =>
        createStructuredGridTetrahedralMesh({
          ...options,
          mapPosition: position => {
            position[0] *= scale;
          }
        })
      ).toThrow(/cell 0.*positive Jacobian/i);
    }
    const {mesh} = createStructuredGridTetrahedralMesh({...options, includeCell: () => false});
    expect(mesh.nodeCount).toBe(0);
    expect(mesh.elementCount).toBe(0);
    expect(mesh.boundaryTriangles.length).toBe(0);
  });
});
