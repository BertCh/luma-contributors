// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUIndexedMeshStatusValues} from '../../../src/analysis-core/representation-contract/gpu-indexed-mesh';
import type {GPURepresentationFrame} from '../../../src/analysis-core/representation-contract/representation-descriptor';

export const MESH_FRAME = {
  id: 'tetrahedron-scene',
  axes: ['x', 'y', 'z'],
  units: ['meters', 'meters', 'meters'],
  origin: [0, 0, 0]
} as const satisfies GPURepresentationFrame;

export const TETRAHEDRON_POSITIONS = [0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 2] as const;
// Outward: the three coordinate planes in z, y, x order, then the plane x + y + z = 2.
export const TETRAHEDRON_TRIANGLES = [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3] as const;
export const TETRAHEDRON_STATUS = {
  vertexCount: 4,
  requiredVertexCount: 4,
  count: 4,
  requiredCount: 4,
  overflow: 0,
  complete: 1
} as const satisfies GPUIndexedMeshStatusValues;
export const EMPTY_MESH_STATUS = {
  vertexCount: 0,
  requiredVertexCount: 0,
  count: 0,
  requiredCount: 0,
  overflow: 0,
  complete: 1
} as const satisfies GPUIndexedMeshStatusValues;

export const VOXEL_DIMENSIONS = [3, 3, 3] as const;
export const VOXEL_SIZE = 0.75;

/** Analytic solid membership at voxel centers; there are no centers on a tetrahedron face. */
export function getTetrahedronDensityOnCPU(): number[] {
  const [width, height, depth] = VOXEL_DIMENSIONS;
  return Array.from({length: width * height * depth}, (_, row) => {
    const x = ((row % width) + 0.5) * VOXEL_SIZE;
    const y = ((Math.floor(row / width) % height) + 0.5) * VOXEL_SIZE;
    const z = (Math.floor(row / (width * height)) + 0.5) * VOXEL_SIZE;
    return Number(x + y + z < 2);
  });
}

/** Each coordinate-plane face has area 2. The equilateral slanted face has area 2√3. */
export function getTetrahedronMassOnCPU(): number[] {
  const outerVertexMass = (4 + 2 * Math.sqrt(3)) / 3;
  return [2, outerVertexMass, outerVertexMass, outerVertexMass];
}
