// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {GPUCommandGraph, type GPUGraphBufferHandle as GraphBufferHandle} from '@luma.gl/graph/api';
import type {GLTFWithBuffers} from '@loaders.gl/scene/gltf';
import type {GPUIndexedMeshPort} from '../../../src/analysis-core/representation-contract/gpu-indexed-mesh';
import {MESH_GEOMETRY_STATUS_FIELDS} from '../../../src/geospatial-analysis/mesh-io/mesh-io-buffer';

export const MESH_FRAME = {
  id: 'synthetic-oblique-quad',
  axes: ['x', 'y', 'z'],
  units: ['metre', 'metre', 'metre']
} as const;

export const LOCAL_POSITIONS = [1, 0, 0, 3, 0, 2, 3, 1, 3, 1, 1, 1];
export const LOCAL_INDICES = [2, 3, 0, 2, 0, 1];
export const LOCAL_FACE_NORMAL = [-1, -1, 1].map(component => component / Math.sqrt(3));
const LOCAL_VERTEX_NORMALS = [[-1, 0, 0], [0, -1, 0], [0, 0, 1], LOCAL_FACE_NORMAL];
export const UNWRITTEN_WORD = 0xffffffff;

// Apply x' = 12 - 3y, y' = 21 + 2x, z' = 35 + 4z by hand for the first child.
// Apply x' = 9 - 2x, y' = 22 + 3y, z' = 33 + 4z for the reflected child.
// Cross the two transformed quad edges and preserve the original front side.
// The first inverse transpose maps (nx, ny, nz) to (-ny/3, nx/2, nz/4).
// The reflected placement maps it to (-nx/2, ny/3, nz/4). Normalize each row.
const ROTATED_FACE_NORMAL = [4, -6, 3].map(component => component / Math.sqrt(61));
const REFLECTED_FACE_NORMAL = [6, -4, 3].map(component => component / Math.sqrt(61));
export const EXPECTED_WORLD = [
  {
    positions: [
      [12, 23, 35],
      [12, 27, 43],
      [9, 27, 47],
      [9, 23, 39]
    ],
    bounds: [
      [9, 23, 35],
      [12, 27, 47]
    ],
    faces: [
      [2, 3, 0],
      [2, 0, 1]
    ],
    faceNormal: ROTATED_FACE_NORMAL,
    vertexNormals: [[0, -1, 0], [1, 0, 0], [0, 0, 1], ROTATED_FACE_NORMAL]
  },
  {
    positions: [
      [7, 22, 33],
      [3, 22, 41],
      [3, 25, 45],
      [7, 25, 37]
    ],
    bounds: [
      [3, 22, 33],
      [7, 25, 45]
    ],
    faces: [
      [2, 0, 3],
      [2, 1, 0]
    ],
    faceNormal: REFLECTED_FACE_NORMAL,
    vertexNormals: [[1, 0, 0], [0, -1, 0], [0, 0, 1], REFLECTED_FACE_NORMAL]
  }
];

/** An indexed oblique quad used twice beneath a translated root. */
export function makeSyntheticGLTF(): GLTFWithBuffers {
  const arrayBuffer = new ArrayBuffer(108);
  const words = new DataView(arrayBuffer);
  LOCAL_POSITIONS.forEach((value, index) => words.setFloat32(index * 4, value, true));
  LOCAL_VERTEX_NORMALS.forEach((normal, vertex) => {
    normal.forEach((value, axis) => words.setFloat32(48 + vertex * 12 + axis * 4, value, true));
  });
  LOCAL_INDICES.forEach((value, index) => words.setUint16(96 + index * 2, value, true));
  return {
    buffers: [{arrayBuffer, byteOffset: 0, byteLength: arrayBuffer.byteLength}],
    json: {
      asset: {version: '2.0'},
      scene: 0,
      scenes: [{nodes: [0]}],
      nodes: [
        {translation: [10, 20, 30], children: [1, 2], name: 'parent'},
        {
          mesh: 0,
          name: 'rotated',
          matrix: [0, 2, 0, 0, -3, 0, 0, 0, 0, 0, 4, 0, 2, 1, 5, 1]
        },
        {mesh: 0, name: 'reflected', translation: [-1, 2, 3], scale: [-2, 3, 4]}
      ],
      buffers: [{byteLength: arrayBuffer.byteLength}],
      bufferViews: [
        {buffer: 0, byteOffset: 0, byteLength: 48},
        {buffer: 0, byteOffset: 48, byteLength: 48},
        {buffer: 0, byteOffset: 96, byteLength: 12}
      ],
      accessors: [
        {
          bufferView: 0,
          componentType: 5126,
          count: 4,
          type: 'VEC3',
          min: [1, 0, 0],
          max: [3, 1, 3]
        },
        {bufferView: 1, componentType: 5126, count: 4, type: 'VEC3'},
        {bufferView: 2, componentType: 5123, count: 6, type: 'SCALAR'}
      ],
      meshes: [{name: 'quad', primitives: [{attributes: {POSITION: 0, NORMAL: 1}, indices: 2}]}]
    }
  };
}

export function makeMeshIOTestStorage(
  device: Device,
  options: {
    vertexCapacity?: number;
    triangleCapacity?: number;
    normals?: boolean;
    makeTerrainStatus?: boolean;
    mapReadStatus?: boolean;
  } = {}
) {
  const {
    vertexCapacity = 6,
    triangleCapacity = 4,
    normals = true,
    makeTerrainStatus,
    mapReadStatus
  } = options;
  const graph = new GPUCommandGraph(device);
  const buffers = new Map<GraphBufferHandle, Buffer>();
  function makeView<Format extends 'uint32' | 'uint32x3' | 'float32' | 'float32x3'>(
    name: string,
    format: Format,
    length: number,
    byteOffset = 12,
    usage = Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
  ) {
    const width = format.endsWith('x3') ? 3 : 1;
    const data = new Uint32Array(byteOffset / 4 + length * width).fill(UNWRITTEN_WORD);
    const buffer = device.createBuffer({data, usage});
    const handle = graph.importBuffer(
      {id: name, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    buffers.set(handle, buffer);
    return graph.createDataView(handle, {format, length, byteOffset});
  }
  const statusBuffer =
    !makeTerrainStatus &&
    makeView(
      'geometry-status',
      'uint32',
      MESH_GEOMETRY_STATUS_FIELDS.length,
      12,
      mapReadStatus ? Buffer.MAP_READ | Buffer.COPY_DST : undefined
    );
  const status = Object.fromEntries(
    MESH_GEOMETRY_STATUS_FIELDS.map((field, index) => [
      field,
      statusBuffer
        ? graph.createDataView(statusBuffer.buffer, {
            format: 'uint32',
            length: 1,
            byteOffset: statusBuffer.byteOffset + index * 4
          })
        : makeView(field, 'uint32', 1)
    ])
  ) as GPUIndexedMeshPort['status'];
  const terrainStatus = makeTerrainStatus
    ? {
        ...status,
        validity: makeView('validity', 'uint32', 1),
        invalidCount: makeView('invalid-count', 'uint32', 1),
        approximation: makeView('approximation', 'uint32', 1),
        iterationCount: makeView('iteration-count', 'uint32', 1)
      }
    : undefined;
  const output = {
    frame: MESH_FRAME,
    positions: makeView('positions', 'float32x3', vertexCapacity),
    triangles: makeView('triangles', 'uint32x3', triangleCapacity),
    normals: normals ? makeView('normals', 'float32x3', vertexCapacity) : undefined,
    vertexSourceRows: makeView('vertex-source-rows', 'uint32', vertexCapacity),
    triangleSourceRows: makeView('triangle-source-rows', 'uint32', triangleCapacity),
    status
  } satisfies GPUIndexedMeshPort;
  return {
    graph,
    output,
    terrainStatus,
    makeView,
    resolveBuffer: (handle: GraphBufferHandle) => buffers.get(handle),
    destroy: () => {
      for (const buffer of buffers.values()) buffer.destroy();
    }
  };
}

/** Select exact writer records for assertions without reinterpreting OBJ indices. */
export function getOBJRecords(bytes: ArrayBuffer, record: 'v' | 'f' | 'vn'): string[] {
  return new TextDecoder()
    .decode(bytes)
    .split('\n')
    .filter(line => line.startsWith(record + ' '));
}
