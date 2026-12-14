// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  computeBoundaryNodeNormals,
  computeTetrahedralMeshSamples,
  computeTetrahedralMeshVolume,
  convertToQuadraticTetrahedralMesh,
  createBoxTetrahedralMesh,
  createCylinderTetrahedralMesh,
  createRevolvedShellTetrahedralMesh,
  extractBoundarySurface,
  type TetrahedralMesh
} from '@luma-contributors/acoustics/modal-analysis';
import {expect, test, describe} from 'vitest';

function computeDifference(positions: Float64Array, start: number, end: number): number[] {
  return Array.from(
    {length: 3},
    (_, axis) => positions[3 * end + axis] - positions[3 * start + axis]
  );
}

function computeTriangleCross(
  positions: Float64Array,
  first: number,
  second: number,
  third: number
): number[] {
  const [leftX, leftY, leftZ] = computeDifference(positions, first, second);
  const [rightX, rightY, rightZ] = computeDifference(positions, first, third);
  return [
    leftY * rightZ - leftZ * rightY,
    leftZ * rightX - leftX * rightZ,
    leftX * rightY - leftY * rightX
  ];
}

function expectConformingMesh(mesh: TetrahedralMesh): void {
  const {nodePositions, elements, elementNodeCount, boundaryTriangles} = mesh;
  let minimumJacobian = Infinity;
  for (let offset = 0; offset < elements.length; offset += elementNodeCount) {
    const [first, second, third, fourth] = elements.subarray(offset, offset + 4);
    const cross = computeTriangleCross(nodePositions, first, second, third);
    const edge = computeDifference(nodePositions, first, fourth);
    const determinant = cross.reduce((sum, value, axis) => sum + value * edge[axis], 0);
    minimumJacobian = Math.min(minimumJacobian, determinant);
  }
  expect(minimumJacobian).toBeGreaterThan(0);
  expect(extractBoundarySurface(mesh)).toEqual(boundaryTriangles);

  // A closed oriented surface has each edge exactly twice, with opposite winding.
  const edgeUses = new Map<string, {count: number; balance: number}>();
  for (let offset = 0; offset < boundaryTriangles.length; offset += 3) {
    for (let edge = 0; edge < 3; edge++) {
      const start = boundaryTriangles[offset + edge];
      const end = boundaryTriangles[offset + ((edge + 1) % 3)];
      const key = `${Math.min(start, end)}:${Math.max(start, end)}`;
      const entry = edgeUses.get(key) ?? {count: 0, balance: 0};
      entry.count++;
      entry.balance += start < end ? 1 : -1;
      edgeUses.set(key, entry);
    }
  }
  expect(
    Array.from(edgeUses.values()).every(({count, balance}) => count === 2 && balance === 0)
  ).toBe(true);
}

describe('tetrahedral mesh', () => {
  test('splits a translated box with exact volume and outward boundary area', () => {
    const mesh = createBoxTetrahedralMesh({
      size: [2, 3, 4],
      divisions: [2, 3, 4],
      origin: [-1, 5, -3]
    });
    expect(mesh.elementCount).toBe(6 * 2 * 3 * 4);
    expect(mesh.boundaryTriangles.length / 3).toBe(4 * (2 * 3 + 2 * 4 + 3 * 4));
    expectConformingMesh(mesh);
    // Integer coordinates and areas leave only floating-point summation error.
    expect(Math.abs(computeTetrahedralMeshVolume(mesh) - 24)).toBeLessThan(1e-12);
    let area = 0;
    for (let offset = 0; offset < mesh.boundaryTriangles.length; offset += 3) {
      const [first, second, third] = mesh.boundaryTriangles.subarray(offset, offset + 3);
      const cross = computeTriangleCross(mesh.nodePositions, first, second, third);
      expect(
        cross.reduce(
          (sum, axisNormal, axis) =>
            sum + axisNormal * (mesh.nodePositions[3 * first + axis] - [0, 6.5, -1][axis]),
          0
        )
      ).toBeGreaterThan(0);
      area += Math.hypot(...cross) / 2;
    }
    expect(Math.abs(area - 52)).toBeLessThan(1e-12);
  });

  test('converges to cylinder and tube volumes with matching prism faces at the axis and seam', () => {
    const radius = 0.7;
    const height = 2;
    const options = {radius, height, radialDivisions: 3, heightDivisions: 3};
    const coarse = createCylinderTetrahedralMesh({...options, angularDivisions: 8});
    const fine = createCylinderTetrahedralMesh({...options, angularDivisions: 24});
    const innerRadius = 0.3;
    const tube = createCylinderTetrahedralMesh({...options, angularDivisions: 24, innerRadius});
    expectConformingMesh(fine);
    expectConformingMesh(tube);
    expect(fine.nodeCount).toBe(4 * (1 + 24 * 3));
    expect(fine.boundaryTriangles.length / 3).toBe(2 * 24 * (5 + 3));
    expect(tube.boundaryTriangles.length / 3).toBe(4 * 24 * (3 + 3));
    const cylinderVolume = Math.PI * radius ** 2 * height;
    const tubeVolume = Math.PI * (radius ** 2 - innerRadius ** 2) * height;
    const fineError = Math.abs(computeTetrahedralMeshVolume(fine) / cylinderVolume - 1);
    // Inscribed polygon error is 1 - sin(2π/24)/(2π/24), approximately 1.14%.
    expect(fineError).toBeLessThan(0.02);
    expect(fineError).toBeLessThan(
      Math.abs(computeTetrahedralMeshVolume(coarse) / cylinderVolume - 1)
    );
    expect(Math.abs(computeTetrahedralMeshVolume(tube) / tubeVolume - 1)).toBeLessThan(0.02);
  });

  test('thickens a curved crown along its normals and preserves the lip and crown topology', () => {
    const radius = 0.8;
    const thickness = 0.025;
    const profile = Array.from({length: 17}, (_, index) => {
      const angle = (Math.PI * index) / 32;
      return [radius * Math.sin(angle), radius * Math.cos(angle)] as const;
    });
    const options = {profile, thickness, angularDivisions: 36, profileDivisions: 16};
    const shell = createRevolvedShellTetrahedralMesh(options);
    const open = createRevolvedShellTetrahedralMesh({...options, closeCrown: false});
    expectConformingMesh(shell);
    expectConformingMesh(open);
    expect(shell.boundaryTriangles.length / 3).toBe(4 * 36 * 16 + 2 * 36);
    expect(open.boundaryTriangles.length / 3).toBe(4 * 36 * (15 + 2));
    // 2π ∫ r t ds = 2π R²t for a hemisphere. Chord sag plus 36 angular sectors is below 1%.
    const reference = 2 * Math.PI * radius ** 2 * thickness;
    expect(Math.abs(computeTetrahedralMeshVolume(shell) / reference - 1)).toBeLessThan(0.01);
    expect(computeTetrahedralMeshVolume(open)).toBeLessThan(computeTetrahedralMeshVolume(shell));
  });

  test('resamples arc length and evaluates varying thickness for a gong', () => {
    const radius = 1.5;
    const thickness = 0.1;
    const gong = createRevolvedShellTetrahedralMesh({
      profile: [
        [0, 0],
        [0.1, 0],
        [radius, 0]
      ],
      angularDivisions: 32,
      profileDivisions: 3,
      thickness: fraction => thickness * (1 + fraction),
      thicknessDivisions: 1
    });
    expectConformingMesh(gong);
    const polygonArea = 16 * radius ** 2 * Math.sin(Math.PI / 16);
    // Integrating 2π r t(1 + r/R) gives a mean thickness of 5t/3. The
    // piecewise linear thickness is exact within each angular chord sector.
    expect(
      Math.abs(computeTetrahedralMeshVolume(gong) - (polygonArea * 5 * thickness) / 3)
    ).toBeLessThan(1e-12);
    expect(gong.nodePositions[6]).toBe(0.5);
  });

  test('shares one midpoint per edge and assigns normals only to boundary nodes', () => {
    const linear = createBoxTetrahedralMesh({size: [1, 1, 1], divisions: [2, 2, 2]});
    const quadratic = convertToQuadraticTetrahedralMesh(linear);
    const localEdges = [
      [0, 1],
      [1, 2],
      [0, 2],
      [0, 3],
      [1, 3],
      [2, 3]
    ];
    const edges = new Map<string, number>();
    for (let element = 0; element < linear.elementCount; element++) {
      for (const [edge, [first, second]] of localEdges.entries()) {
        const left = linear.elements[4 * element + first];
        const right = linear.elements[4 * element + second];
        const midpoint = quadratic.elements[10 * element + 4 + edge];
        const key = `${Math.min(left, right)}:${Math.max(left, right)}`;
        expect(midpoint).toBe(edges.get(key) ?? midpoint);
        edges.set(key, midpoint);
        for (let axis = 0; axis < 3; axis++) {
          expect(quadratic.nodePositions[3 * midpoint + axis]).toBe(
            (linear.nodePositions[3 * left + axis] + linear.nodePositions[3 * right + axis]) / 2
          );
        }
      }
    }
    expect(new Set(edges.values()).size).toBe(edges.size);
    expect(quadratic.nodeCount).toBe(linear.nodeCount + edges.size);
    expect(computeTetrahedralMeshVolume(quadratic)).toBe(computeTetrahedralMeshVolume(linear));
    expectConformingMesh(quadratic);
    const normals = computeBoundaryNodeNormals(quadratic);
    expect([...normals.subarray(3 * 13, 3 * 14)]).toEqual([0, 0, 0]);
    const edgeMidpoint = edges.get('0:1') ?? -1;
    expect(normals[3 * edgeMidpoint]).toBe(0);
    expect(normals[3 * edgeMidpoint + 1]).toBeCloseTo(-Math.SQRT1_2, 7);
    expect(normals[3 * edgeMidpoint + 2]).toBeCloseTo(-Math.SQRT1_2, 7);
  });

  test('reconstructs quadratic fields and projects exterior samples to the closest face, edge or corner', () => {
    const mesh = convertToQuadraticTetrahedralMesh(
      createBoxTetrahedralMesh({
        size: [1, 1, 1],
        divisions: [4, 4, 4]
      })
    );
    const query = Float64Array.of(
      0.72,
      0.45,
      0.23,
      1.2,
      0.45,
      0.23,
      1.2,
      -0.2,
      0.23,
      2,
      -2,
      -3,
      0.125,
      0,
      0
    );
    const projected = [0.72, 0.45, 0.23, 1, 0.45, 0.23, 1, 0, 0.23, 1, 0, 0, 0.125, 0, 0];
    const {nodeIndices, weights} = computeTetrahedralMeshSamples(mesh, query);
    function evaluate(x: number, y: number, z: number): number {
      return 2 + x ** 2 - 2 * y * z + 3 * x * z + y - z ** 2;
    }
    for (let sample = 0; sample < query.length / 3; sample++) {
      let value = 0;
      let weightSum = 0;
      for (let local = 0; local < 10; local++) {
        const index = 10 * sample + local;
        const node = 3 * nodeIndices[index];
        value +=
          weights[index] *
          evaluate(
            mesh.nodePositions[node],
            mesh.nodePositions[node + 1],
            mesh.nodePositions[node + 2]
          );
        weightSum += weights[index];
      }
      // Polynomial reproduction is exact apart from floating-point interpolation.
      expect(Math.abs(weightSum - 1)).toBeLessThan(1e-13);
      expect(
        Math.abs(
          value -
            evaluate(projected[3 * sample], projected[3 * sample + 1], projected[3 * sample + 2])
        )
      ).toBeLessThan(1e-13);
    }
    expect([...weights.subarray(40)]).toEqual([1, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
  });
});
