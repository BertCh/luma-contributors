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
import type {GPUBoundedResultStatusPort} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getSplatMeshNodes} from './splat-mesh-nodes';
import {snapshotSplatInputStatus} from './splat-frame-port';
import {validateSplatWritableStatus} from './splat-scene';
import {validateSplatVoxelGrid, type GPUSplatVoxelGrid} from './splat-voxel-grid';

const IDENTIFIER = 'gpu-splat-to-mesh';
const VERTICES_PER_TRIANGLE = 3;
const TRIANGLE_STATUS_FIELDS = ['count', 'requiredCount', 'overflow'] as const;
const FIELD_CAUSE_OUTPUTS = [
  'candidateOverflow',
  'approximation',
  'unresolvedCount',
  'precisionCullCount'
] as const;
const STATUS_FIELDS = [...TRIANGLE_STATUS_FIELDS, ...FIELD_CAUSE_OUTPUTS, 'complete'] as const;
const FIELD_STATUS_FIELDS = [
  'overflow',
  'candidateOverflow',
  'approximation',
  'unresolvedCount',
  'precisionCullCount',
  'complete'
] as const;
// A packed GPUScan of at most 2^25 entries takes up to four 256-way levels and three add passes.
const MAXIMUM_SCAN_COMMAND_NODES = 7;

/** Number of float32 words in a mesh parameter view (origin xyz, cell size, isovalue, weight). */
export const GPU_SPLAT_TO_MESH_PARAMETER_LENGTH = 6;

/** Largest output whose 36-byte triangles fit in a core 128 MiB storage binding. */
export const GPU_SPLAT_TO_MESH_MAXIMUM_TRIANGLES = 3728270;

/** Direction of normals and front faces relative to the scalar field. */
export type GPUSplatToMeshOrientation = 'decreasing' | 'increasing';

/** Per-frame settings for {@link getGPUSplatToMeshParameterValues}. */
export type GPUSplatToMeshSettings = {
  /** Isovalue of the extracted surface. Defaults to 0. */
  isovalue?: number;
  /** A supplied weight must be strictly above this nonnegative threshold. Defaults to 0. */
  minimumWeight?: number;
};

type SplatMeshStatusWords = GPUBoundedResultStatusPort & {
  precisionCullCount?: GraphDataView<'uint32'>;
};

/**
 * One-row uint32 diagnostics, all rewritten on every submission. `count` is whole triangles
 * written, `requiredCount` is the unclamped triangle count on the supplied field, and `overflow`
 * reports triangle capacity loss. The optional field diagnostics forward capacity loss
 * as `candidateOverflow`, intentional approximation as `approximation` and the original
 * unresolved work tally as `unresolvedCount`. `precisionCullCount` forwards the field's precision
 * cull count. Optional `complete` certifies this extraction
 * against the supplied field evidence, live mesh settings and triangle capacity.
 */
export type GPUSplatToMeshStatus = Required<
  Pick<GPUBoundedResultStatusPort, (typeof TRIANGLE_STATUS_FIELDS)[number]>
> &
  Pick<SplatMeshStatusWords, (typeof FIELD_CAUSE_OUTPUTS)[number] | 'complete'>;

/** Optional one-row uint32 evidence of field loss. A supplied zero complete means loss. */
export type GPUSplatToMeshFieldStatus = Partial<
  Pick<SplatMeshStatusWords, (typeof FIELD_STATUS_FIELDS)[number]>
>;

/** Caller-owned triangle soup and status views. Only the prefix identified by count is readable. */
export type GPUSplatToMeshOutput = {
  /** Packed float32x3 vertices, three consecutive rows per triangle. Its length sets capacity. */
  positions: GraphDataView<'float32x3'>;
  /** Optional packed float32x3 unit normals, one per position row. */
  normals?: GraphDataView<'float32x3'>;
  /** Optional uint32, one value per triangle, indexing extraction cells (cubes between voxel
   * samples) in x-fastest order. */
  extractionCellIndices?: GraphDataView<'uint32'>;
  /** Triangle counts, capacity overflow and optional upstream field loss. */
  status: GPUSplatToMeshStatus;
};

/** Caller-owned bindings and settings for {@link GPUSplatToMesh}. */
export type GPUSplatToMeshProps = GPUSplatToMeshSettings & {
  /** Optional contributor ID. */
  id?: string;
  /** Packed float32 field sampled at voxel centres, indexed x + nx * (y + ny * z). */
  field: GraphDataView<'float32'>;
  /** Optional field producer evidence. Each supplied cause or certificate needs its output view. */
  fieldStatus?: GPUSplatToMeshFieldStatus;
  /** Optional packed float32 weights, with the same length as the field. */
  weights?: GraphDataView<'float32'>;
  /** Fixed grid dimensions and initial local Cartesian grid affine. */
  grid: GPUSplatVoxelGrid;
  /** Optional float32 view from getGPUSplatToMeshParameterValues, replacing scalar settings and affine. */
  parameters?: GraphDataView<'float32'>;
  /** Front faces and normals point toward decreasing field by default. */
  orientation?: GPUSplatToMeshOrientation;
  /** Native planar context in the local Cartesian scene frame. */
  spatialContext?: GPUSpatialContext;
  /** Caller-owned triangle and status views. */
  output: GPUSplatToMeshOutput;
};

/**
 * Packs origin xyz, cell size, isovalue and minimum weight into six float32 words for a
 * GPUParameterBuffer. The parameter view keeps its binding and the grid dimensions stay fixed.
 */
export function getGPUSplatToMeshParameterValues(
  settings: GPUSplatToMeshSettings,
  grid: GPUSplatVoxelGrid
): Float32Array {
  validateSplatVoxelGrid(IDENTIFIER, grid);
  return packMeshParameters(IDENTIFIER, settings, grid);
}

function packMeshParameters(
  id: string,
  {isovalue = 0, minimumWeight = 0}: GPUSplatToMeshSettings,
  {origin, cellSize, dimensions}: GPUSplatVoxelGrid
): Float32Array {
  validateFiniteNumber(id, 'isovalue', isovalue);
  validateFiniteNumber(id, 'minimumWeight', minimumWeight, 0);
  for (const [axis, dimension] of dimensions.entries()) {
    const displacement = Math.fround((dimension - 0.5) * Math.fround(cellSize));
    const lastCentre = Math.fround(Math.fround(origin[axis]) + displacement);
    validateRequirement(
      id,
      Number.isFinite(displacement) && Number.isFinite(lastCentre),
      `grid.origin[${axis}] and grid.cellSize must give finite float32 voxel centres`
    );
  }
  return new Float32Array([...origin, cellSize, isovalue, minimumWeight]);
}

/**
 * Extracts the level surface `field = isovalue` from one packed scalar voxel grid using classic
 * marching cubes. Extraction cells span adjacent voxel centres. For a crossing from sample
 * `first` to `second`, the vertex uses edge fraction `(isovalue - first) / (second - first)`.
 * The kernel measures the displacement from the nearer endpoint in field value to preserve
 * crossings close to a voxel centre.
 * Samples equal to the isovalue are on the greater side. Triangles follow extraction-cell index
 * order, then lookup-table order. Position and gradient calculations use float32 local Cartesian
 * coordinates. Use GPUSplatTransform before voxelization when a large scene offset would lose
 * local precision.
 *
 * Per-frame: contents of field, fieldStatus, weights and parameters. Parameters hold isovalue (default 0),
 * minimumWeight (default 0), grid.origin and grid.cellSize. Without a parameters view, the
 * constructor settings initialize an internal parameter view each run.
 * Compile-time: id, spatialContext (native planar only), grid.dimensions, orientation
 * ('decreasing' by default or 'increasing'), optional bindings, and every view's identity and
 * shape. The triangle capacity is output.positions.length / 3.
 *
 * Each cell needs eight finite field values and, when weights are supplied, eight finite weights
 * strictly above minimumWeight. Missing or masked samples exclude the whole cell. Invalid raw
 * parameter values, including a cell size that is not positive and normal in float32, give an
 * empty mesh. Gradients use central differences between valid neighbors
 * and one-sided differences at a grid or validity boundary. The edge-interpolated gradients are
 * normalized in the chosen orientation. The oriented face normal replaces a zero or
 * unrepresentable gradient or one that points into the back hemisphere. For a degenerate face,
 * a zero or unrepresentable gradient falls back to the oriented crossing direction. Table
 * winding is counter-clockwise when viewed from the selected side.
 *
 * GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS (8192) keeps voxel-centre indices exact in float32;
 * GPU_SPLAT_MAXIMUM_VOXEL_CELLS (33,554,432) fits each scalar field and scratch column in
 * 128 MiB and keeps five triangles per cell below uint32 saturation.
 * GPU_SPLAT_TO_MESH_MAXIMUM_TRIANGLES (3,728,270) fits each packed vertex binding in 128 MiB.
 * Device storage/allocation limits also apply. One axis of length one gives zero extraction cells.
 *
 * Each run writes status.count (written triangles), status.requiredCount (before clamping) and
 * status.overflow (1 when triangles were dropped). A supplied fieldStatus overflow or
 * candidateOverflow is forwarded as candidateOverflow because the field is an intermediate
 * result. Approximation, unresolvedCount and precisionCullCount are forwarded separately.
 * If requested, complete is zero for field capacity loss, unresolved work, precision culls, a zero field certificate,
 * invalid live mesh settings on a grid with extraction cells, or triangle capacity loss.
 * Approximation alone permits a complete extraction. Meshing still uses the supplied field.
 * Field loss can create or remove crossings, so requiredCount describes only that field.
 * Only the written prefix is defined. Classic
 * marching cubes can leave holes at ambiguous faces. A surface reaching an invalid cell or grid
 * boundary is open. The triangles are unindexed, can contain coincident vertices and zero-area
 * faces, and require separate watertightness checks.
 */
export class GPUSplatToMesh implements GPUCommandNodeProducer {
  /** Node and resource ID prefix. */
  readonly id: string;
  /** Resolved native planar context. */
  readonly spatialContext: GPUSpatialContext;
  /** Upper bound on declared command nodes, including the published scan. */
  readonly estimatedCommandNodeCount: number;

  private readonly dimensions: GPUSplatVoxelGrid['dimensions'];
  private readonly extractionCellCount: number;
  private readonly capacity: number;
  private readonly orientation: GPUSplatToMeshOrientation;
  private readonly field: GraphDataView<'float32'>;
  private readonly fieldStatus?: GPUSplatToMeshFieldStatus;
  private readonly weights?: GraphDataView<'float32'>;
  private readonly parameters?: GraphDataView<'float32'>;
  private readonly initialValues: Float32Array;
  private readonly output: GPUSplatToMeshOutput;
  private readonly ownershipViews: readonly (GraphDataView | undefined)[];
  private readonly bindingViews: Readonly<Record<string, GraphDataView | undefined>>;

  /** Validates and snapshots the grid, settings and port maps. */
  constructor(props: GPUSplatToMeshProps) {
    const {
      id = IDENTIFIER,
      grid,
      spatialContext,
      orientation = 'decreasing',
      isovalue,
      minimumWeight,
      field,
      fieldStatus,
      weights,
      parameters,
      output
    } = captureConstructionFields(props, [
      'id',
      'grid',
      'spatialContext',
      'orientation',
      'isovalue',
      'minimumWeight',
      'field',
      'fieldStatus',
      'weights',
      'parameters',
      'output'
    ]);
    this.id = id;
    this.spatialContext = snapshotConstructionSpatialContext(
      resolveGPUSpatialContext(id, spatialContext, {
        coordinateSpaces: ['planar'],
        metrics: ['native']
      })
    );
    validateRequirement(
      id,
      orientation === 'decreasing' || orientation === 'increasing',
      "orientation must be 'decreasing' or 'increasing'"
    );
    this.orientation = orientation;

    validateRequirement(id, grid != null, 'grid must be given');
    const gridFields = captureConstructionFields(grid, ['origin', 'cellSize', 'dimensions']);
    const gridSnapshot: GPUSplatVoxelGrid = {
      ...gridFields,
      origin: gridFields.origin && [...gridFields.origin],
      dimensions: gridFields.dimensions && [...gridFields.dimensions]
    };
    const voxelCount = validateSplatVoxelGrid(id, gridSnapshot);
    this.dimensions = gridSnapshot.dimensions;
    const [columns, rows, layers] = this.dimensions;
    this.extractionCellCount = (columns - 1) * (rows - 1) * (layers - 1);
    this.initialValues = packMeshParameters(id, {isovalue, minimumWeight}, gridSnapshot);

    validateRequirement(id, field != null, 'field must be given');
    validateSinglePackedView(field, ['float32'], `${id} field`);
    validateViewLength(id, 'field', field, voxelCount);
    if (weights !== undefined) {
      validateSinglePackedView(weights, ['float32'], `${id} weights`);
      validateViewLength(id, 'weights', weights, voxelCount);
    }
    if (parameters !== undefined) {
      validateSinglePackedView(parameters, ['float32'], `${id} parameters`);
      validateViewLength(id, 'parameters', parameters, GPU_SPLAT_TO_MESH_PARAMETER_LENGTH);
    }
    this.field = field;
    const fieldStatusSnapshot = snapshotSplatInputStatus(
      id,
      'fieldStatus',
      fieldStatus,
      FIELD_STATUS_FIELDS
    );
    this.fieldStatus = fieldStatusSnapshot;
    this.weights = weights;
    this.parameters = parameters;

    validateRequirement(id, output != null, 'output must be given');
    const {
      positions,
      normals,
      extractionCellIndices,
      status: suppliedStatus
    } = captureConstructionFields(output, [
      'positions',
      'normals',
      'extractionCellIndices',
      'status'
    ]);
    validateRequirement(id, positions != null, 'output.positions must be given');
    validateSinglePackedView(positions, ['float32x3'], `${id} output.positions`);
    this.capacity = positions.length / VERTICES_PER_TRIANGLE;
    validateCapacity(
      id,
      'output.positions.length / 3 (triangle capacity)',
      this.capacity,
      0,
      GPU_SPLAT_TO_MESH_MAXIMUM_TRIANGLES,
      'GPU_SPLAT_TO_MESH_MAXIMUM_TRIANGLES'
    );
    if (normals !== undefined) {
      validateSinglePackedView(normals, ['float32x3'], `${id} output.normals`);
      validateViewLength(id, 'output.normals', normals, positions.length);
    }
    if (extractionCellIndices !== undefined) {
      validateSinglePackedView(
        extractionCellIndices,
        ['uint32'],
        `${id} output.extractionCellIndices`
      );
      validateViewLength(id, 'output.extractionCellIndices', extractionCellIndices, this.capacity);
    }
    validateSplatWritableStatus(id, suppliedStatus, STATUS_FIELDS);
    const status = captureConstructionFields(suppliedStatus, STATUS_FIELDS);
    const requiredStatus = {
      count: true,
      requiredCount: true,
      overflow: true,
      candidateOverflow: fieldStatusSnapshot.overflow || fieldStatusSnapshot.candidateOverflow,
      approximation: fieldStatusSnapshot.approximation,
      unresolvedCount: fieldStatusSnapshot.unresolvedCount,
      precisionCullCount: fieldStatusSnapshot.precisionCullCount,
      complete: fieldStatusSnapshot.complete
    };
    for (const name of STATUS_FIELDS) {
      const view = status[name];
      if (view === undefined && !requiredStatus[name]) continue;
      validateRequirement(id, view != null, `output.status.${name} must be given`);
      validateSinglePackedView(view, ['uint32'], `${id} output.status.${name}`);
      validateViewLength(id, `output.status.${name}`, view, 1);
    }
    this.output = {positions, normals, extractionCellIndices, status};
    const geometryViews = {
      'output.positions': positions,
      'output.normals': normals,
      'output.extractionCellIndices': extractionCellIndices
    };
    const statusViews = Object.fromEntries(
      STATUS_FIELDS.map(name => [`output.status.${name}`, status[name]])
    );
    const fieldStatusBindings = Object.fromEntries(
      FIELD_STATUS_FIELDS.map(name => [`fieldStatus.${name}`, fieldStatusSnapshot[name]])
    );
    const fieldStatusViews = Object.fromEntries(
      Object.entries(fieldStatusSnapshot).map(([name, view]) => [`fieldStatus.${name}`, view])
    );
    const outputViews = {...geometryViews, ...statusViews};
    const inputViews = {field, weights, parameters};
    validateGraphOutputsDisjointFromInputs(id, outputViews, {...inputViews, ...fieldStatusViews});
    validateDisjointWritableViews(id, outputViews, {separateDispatches: true});
    validateDisjointWritableViews(id, statusViews);
    const hasCells = this.extractionCellCount > 0;
    if (hasCells && this.capacity > 0) validateDisjointWritableViews(id, geometryViews);
    this.ownershipViews = Object.values({...inputViews, ...fieldStatusViews, ...outputViews});
    this.bindingViews = {
      ...statusViews,
      ...fieldStatusBindings,
      ...(hasCells ? inputViews : {}),
      ...(hasCells && this.capacity > 0 ? geometryViews : {})
    };

    this.estimatedCommandNodeCount =
      1 +
      Number(Boolean(status.candidateOverflow || status.approximation || status.unresolvedCount)) +
      Number(status.precisionCullCount !== undefined) +
      Number(status.complete !== undefined) +
      (hasCells
        ? MAXIMUM_SCAN_COMMAND_NODES + 1 + Number(!parameters) + Number(this.capacity > 0)
        : 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  /** Checks device binding limits before declaring count, scan, emit and publication passes. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {
      id,
      extractionCellCount,
      dimensions,
      orientation,
      weights,
      field,
      fieldStatus,
      parameters,
      initialValues,
      capacity,
      output
    } = this;
    validateGraphViewsBelongToGraph(id, graph, this.ownershipViews);
    validateGraphChunkBindingRanges(graph, id, this.bindingViews);
    if (extractionCellCount > 0) {
      const scratchBytes = Math.max(
        extractionCellCount * Uint32Array.BYTES_PER_ELEMENT,
        parameters ? 0 : initialValues.byteLength
      );
      validateCapacity(
        id,
        'mesh scratch allocation byteLength',
        scratchBytes,
        0,
        graph.device.limits.maxBufferSize,
        'device maxBufferSize'
      );
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        'mesh scratch',
        scratchBytes,
        'reduce grid.dimensions'
      );
    }
    return getSplatMeshNodes(graph, {
      id,
      extractionCellCount,
      dimensions,
      orientation,
      field,
      fieldStatus,
      weights,
      parameters,
      initialValues,
      capacity,
      output
    });
  }
}
