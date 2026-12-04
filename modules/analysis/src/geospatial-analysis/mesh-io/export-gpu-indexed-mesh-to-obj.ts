// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {encode} from '@loaders.gl/core/api';
import {makeMeshArrowTable, type MeshArrowAttributes} from '@loaders.gl/core/schema-utils';
import {Matrix4} from '@math.gl/core/matrix';
import {
  validateCapacity,
  validateGraphViewsBelongToGraph,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {
  GPUIndexedMesh,
  GPUIndexedMeshStatus,
  GPUIndexedMeshStatusValues
} from '../../analysis-core/representation-contract/gpu-indexed-mesh';
import {
  MAXIMUM_MESH_ARROW_INDEX_COUNT,
  readMeshBuffer,
  resolveMeshBuffer,
  type MeshBufferResolver
} from './mesh-io-buffer';
import {captureMeshWorldTransform} from './mesh-world-transform';

export type ExportGPUIndexedMeshToOBJOptions = Readonly<{
  /** Resolve graph handles to the buffers used by the submitted mesh. */
  resolveBuffer: MeshBufferResolver;
  /** Optional column-major, affine placement of the stored positions. */
  worldMatrix?: ArrayLike<number>;
}>;

/**
 * Exports one complete submitted mesh through loaders.gl's OBJWriter. The caller keeps the
 * mesh and its buffers alive and unchanged until this promise settles. Only the live vertex
 * and triangle prefixes are copied from the device. Vertex and face order are preserved.
 * Concurrent exports using direct read mappings serialize those mappings per physical buffer.
 *
 * Without a matrix the OBJ stores coordinates in their storage axis order. A placement
 * transforms positions in float64, transports nonzero normals by the inverse transpose and
 * normalizes them, and swaps the last two face indices for a reflection. OBJ carries no
 * representation frame, source-row IDs or reusable-scene placement metadata.
 * Baking requires a finite determinant and a scaled determinant magnitude of at least
 * `16 * Number.EPSILON`, using the largest absolute linear coefficient cubed as the scale.
 */
export async function exportGPUIndexedMeshToOBJ<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  mesh: GPUIndexedMesh,
  options: ExportGPUIndexedMeshToOBJOptions
): Promise<ArrayBuffer> {
  const {id, status, positions, triangles, normals, vertexSourceRows, triangleSourceRows} = mesh;
  const {resolveBuffer, worldMatrix} = options;
  const transform =
    worldMatrix === undefined
      ? undefined
      : captureMeshWorldTransform(id, 'worldMatrix', worldMatrix);
  validateGraphViewsBelongToGraph(id, graph, [
    positions,
    triangles,
    normals,
    vertexSourceRows,
    triangleSourceRows,
    ...Object.values(status)
  ]);
  const device = graph.device;
  const positionBuffer = resolveMeshBuffer(
    id,
    'positions',
    positions,
    device,
    resolveBuffer,
    'read'
  );
  const triangleBuffer = resolveMeshBuffer(
    id,
    'triangles',
    triangles,
    device,
    resolveBuffer,
    'read'
  );
  const normalBuffer =
    normals && resolveMeshBuffer(id, 'normals', normals, device, resolveBuffer, 'read');
  const statusBuffers = new Map(
    Object.entries(status).flatMap(([field, view]) =>
      view
        ? [
            [
              field,
              resolveMeshBuffer(id, 'status.' + field, view, device, resolveBuffer, 'read')
            ] as const
          ]
        : []
    )
  );
  async function readWord(field: keyof GPUIndexedMeshStatus): Promise<number> {
    const view = status[field]!;
    return (await readMeshBuffer(statusBuffers.get(field)!, view.byteOffset, 'uint32', 1))[0];
  }
  // Read sequentially. Packed status and geometry views can share a physical buffer.
  const snapshot: GPUIndexedMeshStatusValues = {
    vertexCount: await readWord('vertexCount'),
    requiredVertexCount: await readWord('requiredVertexCount'),
    count: await readWord('count'),
    requiredCount: await readWord('requiredCount'),
    overflow: await readWord('overflow'),
    complete: await readWord('complete'),
    ...(status.iterationCount !== undefined && {
      iterationCount: await readWord('iterationCount'),
      converged: await readWord('converged'),
      iterationLimitReached: await readWord('iterationLimitReached')
    })
  };
  const live = mesh.getLiveViews(graph, snapshot);
  validateRequirement(id, snapshot.overflow === 0, 'status.overflow must be 0 for OBJ export');
  validateRequirement(id, snapshot.complete === 1, 'status.complete must be 1 for OBJ export');
  validateRequirement(
    id,
    snapshot.iterationLimitReached !== 1,
    'status.iterationLimitReached must be 0 when supplied for OBJ export'
  );
  const indexCount = live.triangles.length * 3;
  validateCapacity(id, 'status.count * 3', indexCount, 0, MAXIMUM_MESH_ARROW_INDEX_COUNT);
  const vertexCount = live.positions.length;
  const positionRows = await readMeshBuffer(
    positionBuffer,
    live.positions.byteOffset,
    'float32',
    vertexCount * 3
  );
  const indexRows = await readMeshBuffer(
    triangleBuffer,
    live.triangles.byteOffset,
    'uint32',
    indexCount
  );
  const normalRows =
    normalBuffer && live.normals
      ? await readMeshBuffer(normalBuffer, live.normals.byteOffset, 'float32', vertexCount * 3)
      : undefined;
  validateRequirement(
    id,
    positionRows.every(Number.isFinite),
    'positions live coordinates must be finite'
  );
  validateRequirement(
    id,
    !normalRows || normalRows.every(Number.isFinite),
    'normals live values must be finite'
  );
  validateRequirement(
    id,
    indexRows.every(index => index < vertexCount),
    `triangles live indices must be in [0, ${vertexCount})`
  );
  const attributes: MeshArrowAttributes = {
    POSITION: {
      size: 3,
      value: transform ? transformPositions(id, positionRows, transform) : positionRows
    }
  };
  if (normalRows) {
    attributes['NORMAL'] = {
      size: 3,
      value: transform ? transformNormals(id, normalRows, transform) : normalRows
    };
  }
  if (transform?.reverseWinding) {
    for (let triangle = 0; triangle < indexCount; triangle += 3) {
      const second = indexRows[triangle + 1];
      indexRows[triangle + 1] = indexRows[triangle + 2];
      indexRows[triangle + 2] = second;
    }
  }
  // OBJWriter synthesizes sequential faces for an unindexed triangle list. Point-list
  // mode lets it serialize the vertices of an indexed mesh with zero live faces.
  const table = makeMeshArrowTable(
    attributes,
    indexCount === 0
      ? {topology: 'point-list', mode: 0}
      : {topology: 'triangle-list', mode: 4, indices: {size: 1, value: indexRows}}
  );
  const {OBJWriter} = await import('./mesh-obj-writer.js');
  return encode(table, OBJWriter);
}

type MeshWorldTransform = ReturnType<typeof captureMeshWorldTransform>;

function transformPositions(
  id: string,
  rows: Float32Array,
  transform: MeshWorldTransform
): Float64Array {
  const matrix = new Matrix4(transform.worldMatrix);
  const transformed = new Float64Array(rows.length);
  const position = [0, 0, 0];
  for (let offset = 0; offset < rows.length; offset += 3) {
    position[0] = rows[offset];
    position[1] = rows[offset + 1];
    position[2] = rows[offset + 2];
    matrix.transformAsPoint(position, position);
    validateRequirement(
      id,
      position.every(Number.isFinite),
      'worldMatrix must produce finite positions'
    );
    transformed.set(position, offset);
  }
  return transformed;
}

function transformNormals(
  id: string,
  rows: Float32Array,
  transform: MeshWorldTransform
): Float64Array {
  const normalMatrix = transform.linear.invert().transpose();
  validateRequirement(
    id,
    normalMatrix.every(Number.isFinite),
    'worldMatrix must have a finite inverse transpose'
  );
  const transformed = new Float64Array(rows.length);
  const normal = [0, 0, 0];
  for (let offset = 0; offset < rows.length; offset += 3) {
    normal[0] = rows[offset];
    normal[1] = rows[offset + 1];
    normal[2] = rows[offset + 2];
    if (normal[0] === 0 && normal[1] === 0 && normal[2] === 0) continue;
    normalMatrix.transform(normal, normal);
    const length = Math.hypot(normal[0], normal[1], normal[2]);
    validateRequirement(
      id,
      Number.isFinite(length) && length > 0,
      'worldMatrix must produce finite nonzero transformed normals'
    );
    transformed[offset] = normal[0] / length;
    transformed[offset + 1] = normal[1] / length;
    transformed[offset + 2] = normal[2] / length;
  }
  return transformed;
}
