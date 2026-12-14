// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUIndexedMeshPort} from '../../../src/analysis-core/representation-contract/gpu-indexed-mesh';
import type {GPUMeshSamplingOutput} from '../../../src/gpu-spatial-analysis/mesh-sampling/index';

export const MESH_FRAME = {
  id: 'mesh-sampling-fixture',
  axes: ['x', 'y', 'z'],
  units: ['meters', 'meters', 'meters']
} as const satisfies GPUIndexedMeshPort['frame'];

export type SamplingTuple = readonly [number, number, number];

export const COLLINEAR_POSITIONS = [
  [-1, -3, 0],
  [2 ** -24, 3 * 2 ** -24, 0],
  [0, 0, 0]
] as const;
export const CYCLIC_TRIANGLES = [
  [0, 1, 2],
  [1, 2, 0],
  [2, 0, 1]
] as const;
export const SUBNORMAL_AREA_POSITIONS = [
  [0, 0, 0],
  [2 ** -64, 0, 0],
  [0, 2 ** -64, 0]
] as const;

export const WEIGHTED_MESH = {
  positions: [
    [0, 0, 0],
    [2, 0, 0],
    [0, 1, 0],
    [10, 0, 3],
    [10, 0, 7],
    [10, 2, 3],
    [500, 500, 500]
  ],
  triangles: [
    [0, 0, 0],
    [0, 1, 2],
    [0, 2, 2],
    [3, 4, 5],
    [4, 4, 3],
    [0, 4, 5],
    [0, 1, 6]
  ],
  liveTriangleCount: 5,
  liveVertexCount: 6
} as const satisfies {
  positions: readonly SamplingTuple[];
  triangles: readonly SamplingTuple[];
  liveTriangleCount: number;
  liveVertexCount: number;
};

export function createMeshSamplingOutput(
  allocate: <Format extends 'uint32' | 'float32x3'>(
    name: string,
    format: Format,
    length: number
  ) => GraphDataView<Format>,
  length: number,
  prefix = 'samples'
) {
  return {
    ids: allocate(`${prefix}-ids`, 'uint32', length),
    positions: allocate(`${prefix}-positions`, 'float32x3', length),
    sourceTriangleRows: allocate(`${prefix}-triangles`, 'uint32', length),
    barycentricCoordinates: allocate(`${prefix}-barycentric`, 'float32x3', length),
    validity: allocate(`${prefix}-validity`, 'uint32', length),
    status: {
      count: allocate(`${prefix}-count`, 'uint32', 1),
      requiredCount: allocate(`${prefix}-required-count`, 'uint32', 1),
      overflow: allocate(`${prefix}-overflow`, 'uint32', 1),
      complete: allocate(`${prefix}-complete`, 'uint32', 1),
      inputIncomplete: allocate(`${prefix}-input-incomplete`, 'uint32', 1),
      invalidCount: allocate(`${prefix}-invalid-count`, 'uint32', 1),
      approximation: allocate(`${prefix}-approximation`, 'uint32', 1),
      unresolvedCount: allocate(`${prefix}-unresolved-count`, 'uint32', 1)
    }
  } satisfies GPUMeshSamplingOutput;
}
