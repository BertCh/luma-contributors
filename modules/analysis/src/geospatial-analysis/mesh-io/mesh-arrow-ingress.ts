// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core/api';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {MeshArrowTable} from '@loaders.gl/core/schema';
import type {GLTFMeshArrow} from '@loaders.gl/scene/gltf/mesh-arrow';
import {DataType} from 'apache-arrow';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateStatusFields
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPUIndexedMesh,
  type GPUIndexedMeshPort,
  type GPUIndexedMeshStatusValues
} from '../../analysis-core/representation-contract/gpu-indexed-mesh';
import {
  MAXIMUM_MESH_ARROW_INDEX_COUNT,
  MESH_GEOMETRY_STATUS_FIELDS,
  getMeshBufferIdentity,
  resolveMeshBuffer,
  type MeshBufferResolver
} from './mesh-io-buffer';
import {captureMeshWorldMatrix} from './mesh-world-transform';

const DEFAULT_ID = 'mesh-arrow-ingress';
// The shared mesh status stores live and required vertex counts in uint32 words.
const MAXIMUM_VERTEX_COUNT = 0xffffffff;

/** Primitive identity and the live row counts needed to size caller-owned ports. */
export type MeshArrowPrimitive = Readonly<{
  meshIndex: number;
  primitiveIndex: number;
  vertexCount: number;
  count: number;
  hasNormals: boolean;
}>;

/** One occurrence of a primitive. The world matrix transforms primitive-local XYZ. */
export type MeshArrowPlacement = Readonly<{
  geometryIndex: number;
  nodeIndex: number;
  nodePath: readonly number[];
  worldMatrix: readonly number[];
}>;

type PreparedPrimitive = {
  positions: Float32Array;
  triangles: Uint32Array;
  normals?: Float32Array;
};

type MeshUpload = {
  name: string;
  view: GraphDataView;
  buffer: Buffer;
  values: Float32Array | Uint32Array;
};

/**
 * Prepares a loaders.gl glTF Mesh Arrow scene for upload. Positions and optional normals
 * are finite float32 XYZ. Both explicit and implicit triangle lists become packed uint32
 * triples. Geometry is snapshotted once per primitive in local coordinates.
 *
 * Placements borrow the primitive by geometryIndex. They retain separate, immutable affine
 * matrices and source node paths. The caller declares each destination's local frame.
 */
export class MeshArrowIngress {
  readonly id: string;
  readonly geometries: readonly MeshArrowPrimitive[];
  readonly placements: readonly MeshArrowPlacement[];
  private readonly prepared: readonly PreparedPrimitive[];

  constructor(scene: GLTFMeshArrow, id = DEFAULT_ID) {
    validateRequirement(
      id,
      Array.isArray(scene?.geometries) && Array.isArray(scene?.placements),
      'scene must contain geometries and placements arrays'
    );
    this.id = id;
    this.prepared = scene.geometries.map(({table}, index) =>
      preparePrimitive(id, `geometries[${index}].table`, table)
    );
    this.geometries = Object.freeze(
      scene.geometries.map(({meshIndex, primitiveIndex}, index) => {
        const {positions, triangles, normals} = this.prepared[index];
        return Object.freeze({
          meshIndex,
          primitiveIndex,
          vertexCount: positions.length / 3,
          count: triangles.length / 3,
          hasNormals: normals !== undefined
        });
      })
    );
    this.placements = Object.freeze(
      scene.placements.map((placement, index) => {
        const {geometryIndex, nodeIndex, nodePath, worldMatrix} = placement;
        const name = `placements[${index}]`;
        validateCapacity(id, name + '.geometryIndex', geometryIndex, 0, this.geometries.length - 1);
        return Object.freeze({
          geometryIndex,
          nodeIndex,
          nodePath: Object.freeze([...nodePath]),
          worldMatrix: captureMeshWorldMatrix(id, name + '.worldMatrix', worldMatrix)
        });
      })
    );
  }

  /**
   * Uploads to one caller-owned indexed mesh port per geometry, in geometry order. All
   * destinations are checked before the first write. Only live prefixes and the six geometry
   * status words are written. Optional source-row views receive primitive-local row indices.
   * Wait for prior uses of the destinations as needed for the caller's submission schedule.
   */
  upload<Parameters>(
    graph: GPUCommandGraph<Parameters>,
    outputs: readonly GPUIndexedMeshPort[],
    resolveBuffer: MeshBufferResolver
  ): readonly GPUIndexedMesh[] {
    const {id, geometries} = this;
    validateRequirement(
      id,
      outputs?.length === geometries.length,
      `outputs.length must equal the geometry count (${geometries.length})`
    );
    const uploads: MeshUpload[] = [];
    const meshes: GPUIndexedMesh[] = [];
    for (let index = 0; index < geometries.length; index++) {
      const {vertexCount, count, hasNormals} = geometries[index];
      const name = `outputs[${index}]`;
      const output = outputs[index];
      validateRequirement(
        id,
        output != null && typeof output === 'object',
        name + ' must be a mesh port'
      );
      const fields = captureConstructionFields(output, [
        'frame',
        'positions',
        'triangles',
        'normals',
        'vertexSourceRows',
        'triangleSourceRows',
        'status'
      ]);
      validateRequirement(
        id,
        fields.status != null && typeof fields.status === 'object',
        name + '.status must supply six uint32 views'
      );
      validateStatusFields(
        id,
        fields.status,
        MESH_GEOMETRY_STATUS_FIELDS,
        field => `${name}.status.${String(field)} is unsupported; supply only geometry status views`
      );
      const mesh = new GPUIndexedMesh(`${id} ${name}`, fields);
      const {positions, triangles, normals, vertexSourceRows, triangleSourceRows, status} = mesh;
      validateRequirement(
        id,
        positions.length >= vertexCount,
        `${name}.positions.length must be at least vertexCount (${vertexCount})`
      );
      validateRequirement(
        id,
        triangles.length >= count,
        `${name}.triangles.length must be at least count (${count})`
      );
      validateRequirement(
        id,
        Boolean(normals) === hasNormals,
        name + '.normals must be supplied exactly when the primitive has NORMAL'
      );
      validateGraphViewsBelongToGraph(id + ' ' + name, graph, [
        positions,
        triangles,
        normals,
        vertexSourceRows,
        triangleSourceRows,
        ...Object.values(status)
      ]);
      const prepared = this.prepared[index];
      const enqueue = (field: string, view: GraphDataView, values: MeshUpload['values']) => {
        const path = name + '.' + field;
        const buffer = resolveMeshBuffer(id, path, view, graph.device, resolveBuffer, 'write');
        uploads.push({name: path, view, buffer, values});
      };
      enqueue('positions', positions, prepared.positions);
      enqueue('triangles', triangles, prepared.triangles);
      if (normals && prepared.normals) enqueue('normals', normals, prepared.normals);
      if (vertexSourceRows)
        enqueue('vertexSourceRows', vertexSourceRows, makeSequentialRows(vertexCount));
      if (triangleSourceRows)
        enqueue('triangleSourceRows', triangleSourceRows, makeSequentialRows(count));
      const words: GPUIndexedMeshStatusValues = {
        vertexCount,
        requiredVertexCount: vertexCount,
        count,
        requiredCount: count,
        overflow: 0,
        complete: 1
      };
      for (const field of MESH_GEOMETRY_STATUS_FIELDS) {
        enqueue('status.' + field, status[field], Uint32Array.of(words[field]));
      }
      meshes.push(mesh);
    }
    validateDisjointDestinations(id, uploads);
    for (const {buffer, view, values} of uploads) {
      if (values.length > 0) buffer.write(values, view.byteOffset);
    }
    return Object.freeze(meshes);
  }
}

function preparePrimitive(id: string, name: string, table: MeshArrowTable): PreparedPrimitive {
  const topology = table.schema.metadata.get('topology');
  const mode = table.schema.metadata.get('mode');
  validateRequirement(
    id,
    topology === 'triangle-list' && (mode === undefined || mode === '4'),
    name + '.topology must be triangle-list, with mode 4 when present'
  );
  validateCapacity(id, name + '.numRows', table.numRows, 0, MAXIMUM_VERTEX_COUNT);
  const positions = readFloatTriples(id, name, table, 'POSITION');
  const normals = table.getChild('NORMAL')
    ? readFloatTriples(id, name, table, 'NORMAL')
    : undefined;
  const indices = table.getChild('indices');
  if (indices) {
    validateRequirement(
      id,
      DataType.isList(indices.type) && indices.type.valueType.toString() === 'Uint32',
      name + '.indices must be List<Uint32>'
    );
    if (table.numRows === 0) return {positions, normals, triangles: new Uint32Array(0)};
    const first = indices.get(0);
    validateRequirement(
      id,
      first !== null && indices.nullCount === table.numRows - 1,
      name + '.indices must contain the index list only in row 0'
    );
    validateIndexCount(id, name + '.indices', first.length);
    const triangles = new Uint32Array(first.length);
    for (let index = 0; index < first.length; index++) {
      const vertex = first.get(index);
      validateRequirement(
        id,
        typeof vertex === 'number' && vertex < table.numRows,
        `${name}.indices[${index}] must be a nonnull vertex row in [0, ${table.numRows})`
      );
      triangles[index] = vertex;
    }
    return {positions, normals, triangles};
  }
  validateIndexCount(id, name + '.POSITION for unindexed topology', table.numRows);
  return {positions, normals, triangles: makeSequentialRows(table.numRows)};
}

function readFloatTriples(
  id: string,
  name: string,
  table: MeshArrowTable,
  field: 'POSITION' | 'NORMAL'
): Float32Array {
  const column = table.getChild(field);
  const path = name + '.' + field;
  validateRequirement(
    id,
    column !== null &&
      DataType.isFixedSizeList(column.type) &&
      column.type.listSize === 3 &&
      column.type.valueType.toString() === 'Float32',
    path + ' must be FixedSizeList<Float32, 3>'
  );
  const metadata = table.schema.fields.find(candidate => candidate.name === field)?.metadata;
  validateRequirement(
    id,
    metadata?.get('normalized') !== 'true' && !metadata?.has('loaders.gl.transform'),
    path + ' must have no normalization or deferred attribute transform'
  );
  const values = new Float32Array(table.numRows * 3);
  for (let vertex = 0; vertex < table.numRows; vertex++) {
    const triple = column.get(vertex);
    validateRequirement(id, triple !== null, `${path}[${vertex}] must be a nonnull XYZ row`);
    for (let axis = 0; axis < 3; axis++) {
      const component = triple.get(axis);
      validateRequirement(
        id,
        typeof component === 'number' && Number.isFinite(component),
        `${path}[${vertex}][${axis}] must be finite float32`
      );
      values[vertex * 3 + axis] = component;
    }
  }
  return values;
}

function validateIndexCount(id: string, name: string, length: number): void {
  validateCapacity(id, name + '.length', length, 0, MAXIMUM_MESH_ARROW_INDEX_COUNT);
  validateRequirement(id, length % 3 === 0, name + '.length must be divisible by 3');
}

function makeSequentialRows(count: number): Uint32Array {
  const rows = new Uint32Array(count);
  for (let row = 0; row < count; row++) rows[row] = row;
  return rows;
}

function validateDisjointDestinations(id: string, uploads: readonly MeshUpload[]): void {
  const bufferUploads = new Map<object, MeshUpload[]>();
  for (const upload of uploads) {
    if (upload.view.length === 0) continue;
    const identity = getMeshBufferIdentity(upload.buffer);
    const ranges = bufferUploads.get(identity) ?? [];
    ranges.push(upload);
    bufferUploads.set(identity, ranges);
  }
  for (const ranges of bufferUploads.values()) {
    ranges.sort((first, second) => first.view.byteOffset - second.view.byteOffset);
    for (let index = 1; index < ranges.length; index++) {
      const previous = ranges[index - 1];
      const current = ranges[index];
      validateRequirement(
        id,
        previous.view.byteOffset + previous.view.length * previous.view.byteStride <=
          current.view.byteOffset,
        current.name + ' must not overlap ' + previous.name
      );
    }
  }
}
