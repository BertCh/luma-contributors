// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {TriangleMesh3D} from '../../src/wave-simulation/mesh-voxelizer-3d';

/** Creates an outward-wound box from its minimum and maximum corners in metres. */
export function createBoxMesh(
  minimum: readonly [number, number, number],
  maximum: readonly [number, number, number]
): TriangleMesh3D {
  const [left, front, bottom] = minimum;
  const [right, back, top] = maximum;
  return {
    positions: [
      left,
      front,
      bottom,
      right,
      front,
      bottom,
      right,
      back,
      bottom,
      left,
      back,
      bottom,
      left,
      front,
      top,
      right,
      front,
      top,
      right,
      back,
      top,
      left,
      back,
      top
    ],
    indices: [
      0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 3, 7, 6, 3, 6, 2, 0, 4, 7, 0, 7, 3, 1,
      2, 6, 1, 6, 5
    ]
  };
}

/** Refines a regular icosahedron with shared edge midpoints projected onto a sphere of radius in metres. */
export function createIcosphereMesh(radius: number, subdivisions: number): TriangleMesh3D {
  const goldenRatio = (1 + Math.sqrt(5)) / 2;
  const vertices = [
    -1,
    goldenRatio,
    0,
    1,
    goldenRatio,
    0,
    -1,
    -goldenRatio,
    0,
    1,
    -goldenRatio,
    0,
    0,
    -1,
    goldenRatio,
    0,
    1,
    goldenRatio,
    0,
    -1,
    -goldenRatio,
    0,
    1,
    -goldenRatio,
    goldenRatio,
    0,
    -1,
    goldenRatio,
    0,
    1,
    -goldenRatio,
    0,
    -1,
    -goldenRatio,
    0,
    1
  ];
  let faces = [
    0, 11, 5, 0, 5, 1, 0, 1, 7, 0, 7, 10, 0, 10, 11, 1, 5, 9, 5, 11, 4, 11, 10, 2, 10, 7, 6, 7, 1,
    8, 3, 9, 4, 3, 4, 2, 3, 2, 6, 3, 6, 8, 3, 8, 9, 4, 9, 5, 2, 4, 11, 6, 2, 10, 8, 6, 7, 9, 8, 1
  ];
  const positions: number[] = [];
  function addVertex(x: number, y: number, z: number): number {
    const scale = radius / Math.hypot(x, y, z);
    const vertexIndex = positions.length / 3;
    positions.push(x * scale, y * scale, z * scale);
    return vertexIndex;
  }
  for (let offset = 0; offset < vertices.length; offset += 3) {
    addVertex(vertices[offset], vertices[offset + 1], vertices[offset + 2]);
  }
  const midpoints = new Map<string, number>();
  function getMidpoint(first: number, second: number): number {
    const key = `${Math.min(first, second)}:${Math.max(first, second)}`;
    let midpoint = midpoints.get(key);
    if (midpoint === undefined) {
      midpoint = addVertex(
        positions[3 * first] + positions[3 * second],
        positions[3 * first + 1] + positions[3 * second + 1],
        positions[3 * first + 2] + positions[3 * second + 2]
      );
      midpoints.set(key, midpoint);
    }
    return midpoint;
  }
  for (let level = 0; level < subdivisions; level++) {
    const refined: number[] = [];
    for (let offset = 0; offset < faces.length; offset += 3) {
      const first = faces[offset];
      const second = faces[offset + 1];
      const third = faces[offset + 2];
      const firstSecond = getMidpoint(first, second);
      const secondThird = getMidpoint(second, third);
      const thirdFirst = getMidpoint(third, first);
      refined.push(
        first,
        firstSecond,
        thirdFirst,
        firstSecond,
        second,
        secondThird,
        thirdFirst,
        secondThird,
        third,
        firstSecond,
        secondThird,
        thirdFirst
      );
    }
    faces = refined;
  }
  return {positions: new Float64Array(positions), indices: new Uint32Array(faces)};
}
