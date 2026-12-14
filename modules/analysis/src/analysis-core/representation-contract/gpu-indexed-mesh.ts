// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUSpatialContext} from '../contracts/spatial-context';
import type {GPUGeneratedGeometryStatusPort} from '../contracts/status';
import {
  captureConstructionFields,
  snapshotConstructionSpatialContext
} from '../kernels/construction-snapshot';
import {
  validateCapacity,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../kernels/gpu-contributor-utils';
import {sliceGraphChunkGroupView} from '../kernels/graph-chunk-groups';
import type {
  GPURepresentationDescriptor,
  GPURepresentationField,
  GPURepresentationFrame
} from './representation-descriptor';
import {validateGPURepresentationFrame} from './representation-frame';

const MESH_FIELDS = [
  'positions',
  'triangles',
  'normals',
  'vertexSourceRows',
  'triangleSourceRows'
] as const;
const STATUS_FIELDS = [
  'vertexCount',
  'requiredVertexCount',
  'count',
  'requiredCount',
  'overflow',
  'complete'
] as const;
const SMOOTHING_STATUS_FIELDS = ['iterationCount', 'converged', 'iterationLimitReached'] as const;
const ALL_STATUS_FIELDS = [...STATUS_FIELDS, ...SMOOTHING_STATUS_FIELDS] as const;

/** Counts are uint32. The all-ones source-row word denotes an unknown source row. */
const MAXIMUM_MESH_COUNT = 0xffffffff;

/** One-row uint32 views. The six geometry words are required. Supply all three smoothing words together. */
export type GPUIndexedMeshStatus = Readonly<
  Required<Pick<GPUGeneratedGeometryStatusPort, (typeof STATUS_FIELDS)[number]>> &
    Pick<GPUGeneratedGeometryStatusPort, (typeof SMOOTHING_STATUS_FIELDS)[number]>
>;

/** One submission's geometry status words and any smoothing words, obtained by the caller. */
export type GPUIndexedMeshStatusValues = Readonly<
  Record<(typeof STATUS_FIELDS)[number], number> &
    Partial<Record<(typeof SMOOTHING_STATUS_FIELDS)[number], number>>
>;

/** Caller-owned capacities. Triangles index the live position rows from zero. */
export type GPUIndexedMeshPort = Readonly<{
  /** Three axes in storage order, specifying the coordinates actually written by the producer. */
  frame: GPURepresentationFrame;
  positions: GraphDataView<'float32x3'>;
  triangles: GraphDataView<'uint32x3'>;
  /** One unitless XYZ normal per position, in the same axis order. */
  normals?: GraphDataView<'float32x3'>;
  /** Optional source-domain row per vertex, with 0xffffffff for an unknown row. */
  vertexSourceRows?: GraphDataView<'uint32'>;
  /** Optional source-domain row per triangle, with 0xffffffff for an unknown row. */
  triangleSourceRows?: GraphDataView<'uint32'>;
  /** Identifies the readable prefixes and reports loss. `complete` has the producer's scope. */
  status: GPUIndexedMeshStatus;
}>;

/** The common representation metadata specialized for an indexed triangle mesh. */
export type GPUIndexedMeshDescriptor = Readonly<
  Omit<GPURepresentationDescriptor, 'kind' | 'grid' | 'fields'> & {
    kind: 'mesh';
    fields: Readonly<
      Record<'positions' | 'triangles', GPURepresentationField> &
        Partial<
          Record<'normals' | 'vertexSourceRows' | 'triangleSourceRows', GPURepresentationField>
        >
    >;
  }
>;

/** Exact-length borrowed prefixes and the status from the submission that produced them. */
export type GPUIndexedMeshLiveViews = Omit<GPUIndexedMeshPort, 'status'> & {
  readonly status: GPUIndexedMeshStatusValues;
};

/**
 * Validates and borrows a packed mesh. Construction fixes the frame, views and capacities.
 * Contents, including status scalars, may change on each submission. The caller owns the buffers.
 * Only the prefixes delimited by `status.vertexCount` and `status.count` contain mesh data.
 */
export class GPUIndexedMesh implements GPUIndexedMeshPort {
  readonly id: string;
  readonly descriptor: GPUIndexedMeshDescriptor;
  readonly frame: GPURepresentationFrame;
  readonly positions: GraphDataView<'float32x3'>;
  readonly triangles: GraphDataView<'uint32x3'>;
  readonly normals?: GraphDataView<'float32x3'>;
  readonly vertexSourceRows?: GraphDataView<'uint32'>;
  readonly triangleSourceRows?: GraphDataView<'uint32'>;
  readonly status: GPUIndexedMeshStatus;

  constructor(id: string, mesh: GPUIndexedMeshPort) {
    validateRequirement(id, mesh != null && typeof mesh === 'object', 'mesh must be a mesh port');
    const {frame, positions, triangles, normals, vertexSourceRows, triangleSourceRows, status} =
      captureConstructionFields(mesh, ['frame', ...MESH_FIELDS, 'status']);
    const meshFrame = captureMeshFrame(id, frame);
    const identity = {id, contributor: 'GPUIndexedMesh'};
    validateSinglePackedView(positions, ['float32x3'], identity, 'positions');
    validateSinglePackedView(triangles, ['uint32x3'], identity, 'triangles');
    validateCapacity(id, 'positions.length', positions.length, 0, MAXIMUM_MESH_COUNT);
    validateCapacity(id, 'triangles.length', triangles.length, 0, MAXIMUM_MESH_COUNT);
    if (normals !== undefined) {
      validateSinglePackedView(normals, ['float32x3'], identity, 'normals');
      validateViewLength(id, 'normals', normals, positions.length);
    }
    if (vertexSourceRows !== undefined) {
      validateSinglePackedView(vertexSourceRows, ['uint32'], identity, 'vertexSourceRows');
      validateViewLength(id, 'vertexSourceRows', vertexSourceRows, positions.length);
    }
    if (triangleSourceRows !== undefined) {
      validateSinglePackedView(triangleSourceRows, ['uint32'], identity, 'triangleSourceRows');
      validateViewLength(id, 'triangleSourceRows', triangleSourceRows, triangles.length);
    }
    validateRequirement(
      id,
      status != null && typeof status === 'object',
      'status must supply six uint32 views'
    );
    const meshStatus = captureConstructionFields(status, ALL_STATUS_FIELDS);
    const hasSmoothingStatus = SMOOTHING_STATUS_FIELDS.some(name => meshStatus[name] !== undefined);
    for (const name of hasSmoothingStatus ? ALL_STATUS_FIELDS : STATUS_FIELDS) {
      const view = meshStatus[name];
      validateRequirement(id, view !== undefined, `status.${name} must be one packed uint32 view`);
      validateSinglePackedView(view, ['uint32'], identity, `status.${name}`);
      validateViewLength(id, `status.${name}`, view, 1);
    }
    this.id = id;
    this.frame = meshFrame;
    this.positions = positions;
    this.triangles = triangles;
    this.normals = normals;
    this.vertexSourceRows = vertexSourceRows;
    this.triangleSourceRows = triangleSourceRows;
    this.status = meshStatus;
    this.descriptor = Object.freeze({
      kind: 'mesh',
      frame: meshFrame,
      fields: Object.freeze({
        positions: meshField('float32x3', 12, 'vertices', 'frame-axis units'),
        triangles: meshField('uint32x3', 12, 'triangles', 'vertex row'),
        ...(normals && {normals: meshField('float32x3', 12, 'vertices', 'unitless')}),
        ...(vertexSourceRows && {
          vertexSourceRows: meshField('uint32', 4, 'vertices', 'source row')
        }),
        ...(triangleSourceRows && {
          triangleSourceRows: meshField('uint32', 4, 'triangles', 'source row')
        })
      })
    });
  }

  /**
   * Constructs exact-length views from one caller-supplied status snapshot. This is a host
   * boundary for consumers with static lengths. Keep the backing data and the supplied words
   * from the same submission. Obtain fresh status after every producer submission, including
   * when live counts are unchanged. Geometry stays resident and tail rows stay outside the views.
   */
  getLiveViews<Parameters>(
    graph: GPUCommandGraph<Parameters>,
    status: GPUIndexedMeshStatusValues
  ): GPUIndexedMeshLiveViews {
    const {id, positions, triangles, normals, vertexSourceRows, triangleSourceRows} = this;
    validateGraphViewsBelongToGraph(id, graph, [
      positions,
      triangles,
      normals,
      vertexSourceRows,
      triangleSourceRows,
      ...Object.values(this.status)
    ]);
    validateRequirement(
      id,
      status != null && typeof status === 'object',
      'status must supply six uint32 values'
    );
    const snapshot = captureConstructionFields(status, ALL_STATUS_FIELDS);
    const {count, requiredCount, vertexCount, requiredVertexCount, overflow, complete} = snapshot;
    validateCapacity(id, 'status.vertexCount', vertexCount, 0, positions.length);
    validateCapacity(id, 'status.count', count, 0, triangles.length);
    validateCapacity(
      id,
      'status.requiredVertexCount',
      requiredVertexCount,
      vertexCount,
      MAXIMUM_MESH_COUNT
    );
    validateCapacity(id, 'status.requiredCount', requiredCount, count, MAXIMUM_MESH_COUNT);
    validateCapacity(id, 'status.overflow', overflow, 0, 1);
    validateCapacity(id, 'status.complete', complete, 0, 1);
    for (const name of SMOOTHING_STATUS_FIELDS) {
      const value = snapshot[name];
      if (this.status[name] !== undefined) {
        const maximum = name === 'iterationCount' ? MAXIMUM_MESH_COUNT : 1;
        validateCapacity(id, `status.${name}`, value ?? NaN, 0, maximum);
      } else {
        validateRequirement(
          id,
          value === undefined,
          `status.${name} requires a matching mesh status view`
        );
      }
    }
    validateRequirement(
      id,
      count === 0 || vertexCount > 0,
      'status.vertexCount must be positive when status.count is positive'
    );
    validateRequirement(
      id,
      overflow === 1 || (vertexCount === requiredVertexCount && count === requiredCount),
      'status.overflow must be 1 when live counts fall short of required counts'
    );
    validateRequirement(
      id,
      complete === 0 || overflow === 0,
      'status.complete must be 0 when status.overflow is 1'
    );

    return Object.freeze({
      frame: this.frame,
      positions: meshPrefix(graph, positions, vertexCount),
      triangles: meshPrefix(graph, triangles, count),
      ...(normals && {normals: meshPrefix(graph, normals, vertexCount)}),
      ...(vertexSourceRows && {vertexSourceRows: meshPrefix(graph, vertexSourceRows, vertexCount)}),
      ...(triangleSourceRows && {triangleSourceRows: meshPrefix(graph, triangleSourceRows, count)}),
      status: snapshot
    });
  }
}

function meshPrefix<Format extends GraphDataView['format'], Parameters>(
  graph: GPUCommandGraph<Parameters>,
  view: GraphDataView<Format>,
  count: number
): GraphDataView<Format> {
  return count === view.length ? view : sliceGraphChunkGroupView(graph, view, 0, count);
}

function meshField(
  format: GPURepresentationField['format'],
  byteStride: number,
  rowDomain: 'vertices' | 'triangles',
  unit: string
): GPURepresentationField {
  const empty: GPURepresentationField['empty'] =
    format === 'uint32' ? {kind: 'sentinel', value: MAXIMUM_MESH_COUNT} : {kind: 'none'};
  return Object.freeze({format, byteStride, rowDomain, unit, empty: Object.freeze(empty)});
}

function captureMeshFrame(id: string, frame: GPURepresentationFrame): GPURepresentationFrame {
  validateRequirement(
    id,
    frame != null && typeof frame === 'object',
    'frame must be a three-axis representation frame'
  );
  const fields = captureConstructionFields(frame, [
    'id',
    'axes',
    'units',
    'origin',
    'spatialContext',
    'coordinateReferenceSystem',
    'verticalDatum',
    'epoch'
  ]);
  const {axes, units, origin, spatialContext, coordinateReferenceSystem} = fields;
  validateRequirement(
    id,
    Array.isArray(axes) && axes.length === 3,
    'frame.axes must have three labels in storage order'
  );
  const snapshot = {
    ...fields,
    axes: Object.freeze([...axes]) as GPURepresentationFrame['axes'],
    units: Array.isArray(units)
      ? (Object.freeze([...units]) as GPURepresentationFrame['units'])
      : units,
    origin: Array.isArray(origin)
      ? (Object.freeze([...origin]) as GPURepresentationFrame['origin'])
      : origin,
    spatialContext:
      spatialContext === undefined ? undefined : captureMeshSpatialContext(id, spatialContext),
    coordinateReferenceSystem:
      coordinateReferenceSystem && typeof coordinateReferenceSystem === 'object'
        ? captureConstructionFields(coordinateReferenceSystem, [
            'authority',
            'wellKnownText',
            'projectionJson'
          ])
        : coordinateReferenceSystem
  };
  const {crs} = validateGPURepresentationFrame(id, snapshot);
  const crsSnapshot = snapshot.coordinateReferenceSystem;
  return Object.freeze({
    ...snapshot,
    ...(crsSnapshot &&
      crs.projectionJson !== undefined && {
        coordinateReferenceSystem: Object.freeze({
          ...crsSnapshot,
          // The frame validator has already checked and serialized the projection JSON tree.
          projectionJson: JSON.parse(crs.projectionJson, (_key, value: unknown) =>
            value !== null && typeof value === 'object' ? Object.freeze(value) : value
          ) as Readonly<Record<string, unknown>>
        })
      })
  });
}

function captureMeshSpatialContext(
  id: string,
  spatialContext: GPUSpatialContext
): GPUSpatialContext {
  validateRequirement(
    id,
    spatialContext != null && typeof spatialContext === 'object',
    'frame.spatialContext must be an object'
  );
  const context = captureConstructionFields(spatialContext, [
    'coordinateSpace',
    'metric',
    'units',
    'sphereRadius',
    'ellipsoid',
    'edgeModel',
    'datum',
    'gridFamily',
    'gridResolution',
    'frame'
  ]);
  validateRequirement(
    id,
    context.ellipsoid === undefined ||
      (context.ellipsoid != null && typeof context.ellipsoid === 'object'),
    'frame.spatialContext.ellipsoid must be an object when supplied'
  );
  if (context.frame === undefined) return snapshotConstructionSpatialContext(context);
  const path = 'frame.spatialContext.frame';
  validateRequirement(
    id,
    context.frame != null && typeof context.frame === 'object',
    `${path} must be an object`
  );
  const frame = captureConstructionFields(context.frame, [
    'id',
    'kind',
    'origin',
    'crs',
    'signature',
    'unit',
    'axisOrder',
    'areaOfUse',
    'anchor',
    'precision'
  ]);
  const {origin, areaOfUse, unit} = frame;
  validateRequirement(
    id,
    origin === undefined ||
      (Array.isArray(origin) && origin.length === 2 && Array.from(origin).every(Number.isFinite)),
    `${path}.origin must contain two finite coordinates when supplied`
  );
  validateRequirement(
    id,
    areaOfUse === undefined ||
      (Array.isArray(areaOfUse) &&
        areaOfUse.length === 4 &&
        Array.from(areaOfUse).every(Number.isFinite)),
    `${path}.areaOfUse must contain four finite coordinates when supplied`
  );
  validateRequirement(
    id,
    unit === undefined || (unit != null && typeof unit === 'object'),
    `${path}.unit must be an object when supplied`
  );
  return snapshotConstructionSpatialContext({...context, frame});
}
