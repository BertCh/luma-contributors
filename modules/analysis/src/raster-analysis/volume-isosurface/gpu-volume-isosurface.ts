// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {GPUGeneratedGeometryStatusPort} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  GPU_CORE_MAX_STORAGE_BUFFER_BINDING_SIZE,
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getVolumeIsosurfaceNodes} from './volume-isosurface-nodes';
import {
  GPU_VOLUME_ISOSURFACE_PARAMETER_LENGTH,
  VOLUME_ISOSURFACE_ID,
  packVolumeIsosurfaceParameters,
  validateVolumeIsosurfaceDimensions,
  type GPUVolumeIsosurfaceGrid
} from './volume-isosurface-parameters';

const STATUS_FIELDS = [
  'count',
  'requiredCount',
  'vertexCount',
  'requiredVertexCount',
  'overflow',
  'complete'
] as const;

// Each packed position, normal or triangle row is 12 bytes in a core WebGPU binding.
const MAXIMUM_MESH_ROWS = Math.floor(GPU_CORE_MAX_STORAGE_BUFFER_BINDING_SIZE / 12);
// A packed scan below 2^25 rows needs at most four 256-way levels and three offset passes.
const MAXIMUM_SCAN_COMMAND_NODES = 7;

/** Six one-row uint32 views. Counts are exact before capacity is applied. */
export type GPUVolumeIsosurfaceStatus = Required<
  Pick<GPUGeneratedGeometryStatusPort, (typeof STATUS_FIELDS)[number]>
>;

/** Caller-owned, packed mesh views. Only the prefixes identified by status are live. */
export type GPUVolumeIsosurfaceOutput = {
  /** One float32x3 row per vertex. Length sets vertex capacity. */
  positions: GraphDataView<'float32x3'>;
  /** One float32x3 unit gradient normal per position, toward increasing field. */
  normals: GraphDataView<'float32x3'>;
  /** One uint32x3 row of zero-based vertex indices per triangle. Length sets triangle capacity. */
  triangles: GraphDataView<'uint32x3'>;
  /** X-fastest extraction cube row for every triangle. */
  sourceCellRows: GraphDataView<'uint32'>;
  /**
   * `count` is the triangle prefix fitting both capacities. `vertexCount` is the stored vertex
   * prefix. `requiredCount` and `requiredVertexCount` report unclamped totals. `overflow` is one
   * when either capacity drops rows. `complete` certifies all geometry over eligible cells for
   * the current valid parameters. In MC33 mode it also requires resolved cell topology. It is
   * zero on overflow, invalid raw parameters, or an uncertified topology in MC33 mode.
   */
  status: GPUVolumeIsosurfaceStatus;
};

/** Caller-owned views and grid/settings for {@link GPUVolumeIsosurface}. */
export type GPUVolumeIsosurfaceProps = {
  id?: string;
  grid: GPUVolumeIsosurfaceGrid;
  /** Packed float32 scalar samples at x + nx * (y + ny * z). */
  values: GraphDataView<'float32'>;
  /** Optional packed uint32 sample validity. Zero marks a missing sample. */
  validity?: GraphDataView<'uint32'>;
  /** Initial isovalue. Defaults to zero. */
  isovalue?: number;
  /** Compile-time interior topology mode. Defaults to 'face-decider'. */
  topology?: 'face-decider' | 'mc33';
  /** Optional seven-word float32 view replacing origin, spacing and isovalue on each submission. */
  parameters?: GraphDataView<'float32'>;
  /** Local Cartesian coordinates, with the native metric. */
  spatialContext?: GPUSpatialContext;
  output: GPUVolumeIsosurfaceOutput;
};

/**
 * Indexed marching cubes with a face asymptotic decider. Every eligible cell needs eight finite,
 * valid samples. Samples equal to the isovalue are on the greater side. Grid-edge crossings are
 * shared by index and linearly interpolated, with coordinates rounded within the source edge.
 * A face uses its canonical cyclic corner order on both incident cells and the same
 * deterministic diagonal on an exact zero determinant.
 *
 * Closed cycles of face segments are filled independently. A fan through a boundary vertex is
 * used when its diagonals stay off cube faces. Other cycles use a private interior fan vertex
 * on the trilinear level, using a bracket from the contour average toward an opposite corner.
 * This avoids adding diagonals to shared faces. Edge normals interpolate finite differences.
 * Fan normals use the analytic trilinear gradient at the solved point. Set `topology: 'mc33'`
 * to classify interior trilinear connectivity. The test uses operand-scaled rounding bounds
 * and retries orthogonal slices if a projection is inconclusive. Connected cycles bound an annulus.
 * A private bridge vertex keeps a strip diagonal off a shared face when necessary. If a mixed
 * cube has an iso-equal corner, a face saddle tie, or an uncertified interior test, it uses
 * the face-decider fill and clears `complete`. A homogeneous eligible cell with an iso-equal
 * sample also clears `complete`. A complete mesh may still have float32 position collapse or
 * geometric folds in the piecewise-linear approximation. Grid and validity boundaries can
 * leave open edges.
 *
 * Per-frame: the contents of values, validity and parameters. The parameters view carries
 * grid.origin, grid.spacing and isovalue. Without it the construction settings are uploaded.
 * Compile-time: id, topology, spatialContext, dimensions, presence of optional views, view identities and
 * shapes (including capacity). Triangles are ordered by cell and then by the local contour walk.
 * If a triangle cannot address a stored vertex, the live triangle prefix ends at that triangle.
 * When either required count exceeds the geometry row cap or the device binding limit, extract
 * smaller subvolumes with one shared layer of samples at each partition boundary.
 */
export class GPUVolumeIsosurface implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly estimatedCommandNodeCount: number;

  private readonly dimensions: readonly [number, number, number];
  private readonly edgeSlotCount: number;
  private readonly cellCount: number;
  private readonly resolveInterior: boolean;
  private readonly initialParameters: Float32Array;
  private readonly inputs: Pick<GPUVolumeIsosurfaceProps, 'values' | 'validity' | 'parameters'>;
  private readonly output: GPUVolumeIsosurfaceOutput;
  private readonly ownershipViews: readonly (GraphDataView | undefined)[];
  private readonly bindingViews: Readonly<Record<string, GraphDataView | undefined>>;

  constructor(props: GPUVolumeIsosurfaceProps) {
    const {
      id = VOLUME_ISOSURFACE_ID,
      grid,
      values,
      validity,
      isovalue = 0,
      topology = 'face-decider',
      parameters,
      spatialContext,
      output
    } = captureConstructionFields(props, [
      'id',
      'grid',
      'values',
      'validity',
      'isovalue',
      'topology',
      'parameters',
      'spatialContext',
      'output'
    ]);
    this.id = id;
    validateRequirement(
      id,
      topology === 'face-decider' || topology === 'mc33',
      "topology must be 'face-decider' or 'mc33'"
    );
    this.resolveInterior = topology === 'mc33';
    this.spatialContext = resolveGPUSpatialContext(id, spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native']
    });

    validateRequirement(id, grid != null, 'grid must be given');
    const gridSnapshot = captureConstructionFields(grid, ['nx', 'ny', 'nz', 'origin', 'spacing']);
    const sampleCount = validateVolumeIsosurfaceDimensions(id, gridSnapshot);
    const {nx, ny, nz} = gridSnapshot;
    this.dimensions = [nx, ny, nz];
    this.edgeSlotCount = 3 * sampleCount;
    this.cellCount = (nx - 1) * (ny - 1) * (nz - 1);
    this.initialParameters = packVolumeIsosurfaceParameters(id, gridSnapshot, isovalue);

    validateSinglePackedView(values, ['float32'], `${id} values`, id);
    validateViewLength(id, 'values', values, sampleCount);
    if (validity !== undefined) {
      validateSinglePackedView(validity, ['uint32'], `${id} validity`, id);
      validateViewLength(id, 'validity', validity, sampleCount);
    }
    if (parameters !== undefined) {
      validateSinglePackedView(parameters, ['float32'], `${id} parameters`, id);
      validateViewLength(id, 'parameters', parameters, GPU_VOLUME_ISOSURFACE_PARAMETER_LENGTH);
    }
    this.inputs = {values, validity, parameters};

    validateRequirement(id, output != null, 'output must be given');
    const {positions, normals, triangles, sourceCellRows, status} = captureConstructionFields(
      output,
      ['positions', 'normals', 'triangles', 'sourceCellRows', 'status']
    );
    validateSinglePackedView(positions, ['float32x3'], `${id} output.positions`, id);
    validateSinglePackedView(normals, ['float32x3'], `${id} output.normals`, id);
    validateSinglePackedView(triangles, ['uint32x3'], `${id} output.triangles`, id);
    validateSinglePackedView(sourceCellRows, ['uint32'], `${id} output.sourceCellRows`, id);
    validateCapacity(
      id,
      'output.positions.length',
      positions.length,
      0,
      MAXIMUM_MESH_ROWS,
      'MAXIMUM_MESH_ROWS'
    );
    validateCapacity(
      id,
      'output.triangles.length',
      triangles.length,
      0,
      MAXIMUM_MESH_ROWS,
      'MAXIMUM_MESH_ROWS'
    );
    validateViewLength(id, 'output.normals', normals, positions.length);
    validateViewLength(id, 'output.sourceCellRows', sourceCellRows, triangles.length);

    validateRequirement(id, status != null, 'output.status must provide all six status views');
    validateStatusFields(
      id,
      status,
      STATUS_FIELDS,
      name => `output.status.${String(name)} must be one of ${STATUS_FIELDS.join(', ')}`
    );
    const statusSnapshot = captureConstructionFields(status, STATUS_FIELDS);
    for (const name of STATUS_FIELDS) {
      const view = statusSnapshot[name];
      validateSinglePackedView(view, ['uint32'], `${id} output.status.${name}`, id);
      validateViewLength(id, `output.status.${name}`, view, 1);
    }
    this.output = {positions, normals, triangles, sourceCellRows, status: statusSnapshot};

    const vertexViews = {'output.positions': positions, 'output.normals': normals};
    const triangleViews = {'output.triangles': triangles, 'output.sourceCellRows': sourceCellRows};
    const vertexStatusViews = {
      'output.status.vertexCount': statusSnapshot.vertexCount,
      'output.status.requiredVertexCount': statusSnapshot.requiredVertexCount
    };
    const triangleStatusViews = {
      'output.status.count': statusSnapshot.count,
      'output.status.requiredCount': statusSnapshot.requiredCount,
      'output.status.overflow': statusSnapshot.overflow,
      'output.status.complete': statusSnapshot.complete
    };
    const outputViews = {
      ...vertexViews,
      ...triangleViews,
      ...vertexStatusViews,
      ...triangleStatusViews
    };
    const boundVertexViews = positions.length > 0 ? vertexViews : {};
    const boundTriangleViews = positions.length > 0 && triangles.length > 0 ? triangleViews : {};
    const boundOutputs = {
      ...boundVertexViews,
      ...boundTriangleViews,
      ...vertexStatusViews,
      ...triangleStatusViews
    };
    validateGraphOutputsDisjointFromInputs(id, boundOutputs, this.inputs);
    validateDisjointWritableViews(id, boundOutputs, {separateDispatches: true});
    for (const views of [
      boundVertexViews,
      boundTriangleViews,
      vertexStatusViews,
      triangleStatusViews
    ]) {
      validateDisjointWritableViews(id, views);
    }
    this.ownershipViews = Object.values({...this.inputs, ...outputViews});
    this.bindingViews = {...this.inputs, ...boundOutputs};
    this.estimatedCommandNodeCount = 8 + 2 * MAXIMUM_SCAN_COMMAND_NODES;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  /** Preflights graph ownership and storage ranges before declaring work. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, dimensions, edgeSlotCount, cellCount, initialParameters, inputs, output} = this;
    validateGraphViewsBelongToGraph(id, graph, this.ownershipViews);
    validateGraphChunkBindingRanges(graph, id, this.bindingViews);
    const scratchBytes = (edgeSlotCount + cellCount) * Uint32Array.BYTES_PER_ELEMENT;
    validateCapacity(
      id,
      'vertex scan scratch byteLength',
      scratchBytes,
      0,
      graph.device.limits.maxBufferSize,
      'device maxBufferSize'
    );
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'vertex scan scratch',
      scratchBytes,
      'reduce grid.nx, grid.ny or grid.nz'
    );
    return getVolumeIsosurfaceNodes(graph, {
      id,
      dimensions,
      edgeSlotCount,
      cellCount,
      resolveInterior: this.resolveInterior,
      initialParameters,
      output,
      ...inputs
    });
  }
}
