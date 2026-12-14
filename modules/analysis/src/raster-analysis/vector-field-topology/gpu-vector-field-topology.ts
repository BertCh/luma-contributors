// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {
  GPURasterBand,
  GPURasterBufferBand,
  GPURasterMetadata
} from '@luma.gl/graph/gpu-raster';
import type {GPURasterCellSizeMode} from '../../analysis-core/contracts/raster-grid';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {
  GPUCompletenessStatusPort,
  GPUUncertaintyStatusPort
} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import type {GPUCompactOutput} from '../../analysis-core/kernels/gpu-contributor-types';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateCompactOutput,
  validateFiniteNumber,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateRasterWritableDispatches} from '../raster-grid/raster-view-validation';
import {getVectorFieldTopologyNodes} from './vector-field-topology-nodes';
import {
  GPU_VECTOR_FIELD_TOPOLOGY_MAXIMUM_CRITICAL_POINT_COUNT,
  GPU_VECTOR_FIELD_TOPOLOGY_PARAMETER_LENGTH,
  VECTOR_FIELD_TOPOLOGY_ID,
  validateVectorFieldTopologyGrid
} from './vector-field-topology-parameters';

const STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'unresolvedCount',
  'complete'
] as const;

// At the cell cap the 256-way scan takes at most seven passes and the sum reduction at most
// five. Add six local kernel nodes and at most one upstream canonicalization node per band.
const MAXIMUM_TOPOLOGY_COMMAND_NODES = 20;

/** Exact compact cardinality and numerical completeness of the critical-point stage. */
export type GPUVectorFieldTopologyStatus = Required<
  Pick<
    GPUCompactOutput['status'] & GPUCompletenessStatusPort & GPUUncertaintyStatusPort,
    (typeof STATUS_FIELDS)[number]
  >
>;

/** Caller-owned compact list. Only rows below `status.count` are live. */
export type GPUVectorFieldCriticalPoints = Omit<GPUCompactOutput, 'status'> & {
  /** Interpolation-cell IDs, `row * (grid.width - 1) + column`; two roots can share an ID. */
  ids: GraphDataView<'uint32'>;
  /** Critical positions in affine world coordinates. Length must match `ids`. */
  positions: GraphDataView<'float32x2'>;
  /** Codes from {@link GPU_VECTOR_FIELD_CRITICAL_POINT_CLASS}. Length must match `ids`. */
  classes: GraphDataView<'uint32'>;
  /**
   * `requiredCount` counts classified roots before truncation, `count` clamps it to capacity,
   * and `overflow` indicates dropped rows. `unresolvedCount` counts eligible interpolation
   * cells with numerical ambiguity or non-isolated zeros. `complete` certifies the critical
   * list over eligible cells with usable settings and zero overflow and unresolved cells.
   */
  status: GPUVectorFieldTopologyStatus;
};

/** Caller-owned outputs. Raster views have exactly width * height packed rows in raster order. */
export type GPUVectorFieldTopologyOutput = {
  /** Float32x4 lanes are vorticity, divergence, Okubo–Weiss, and Q in that order. */
  diagnostics: GraphDataView<'float32x4'>;
  /** Imaginary eigenvalue magnitude; zero for real eigenvalues. */
  swirlingStrength: GraphDataView<'float32'>;
  /** 1 for usable diagnostics, 0 for missing samples or nonfinite or uncertified results. */
  validity: GraphDataView<'uint32'>;
  /** Compact list of classified, isolated bilinear critical points. */
  criticalPoints: GPUVectorFieldCriticalPoints;
};

/** Inputs, grid and caller-owned views for {@link GPUVectorFieldTopology}. */
export type GPUVectorFieldTopologyProps = {
  id?: string;
  /** World x / locally eastward velocity; a packed float32 buffer band, optionally calibrated. */
  u: GPURasterBand;
  /** World y / locally northward velocity; a packed float32 buffer band, optionally calibrated. */
  v: GPURasterBand;
  /** Affine of collocated raster samples. Area samples are at half-pixel offsets. */
  grid: GPURasterMetadata;
  /** Planar by default. Longitude-latitude is used with geographic spacing. */
  spatialContext?: GPUSpatialContext;
  /** Ground spacing convention. Geographic and Web Mercator require an axis-aligned affine. */
  cellSizeMode?: GPURasterCellSizeMode;
  /** Ten float32 words from `getGPUVectorFieldTopologyParameterValues`. */
  parameters: GraphDataView<'float32'>;
  output: GPUVectorFieldTopologyOutput;
};

/**
 * Instantaneous, frame-dependent diagnostics of a two-band vector raster. Derivatives use central
 * differences with first-order one-sided differences at outer samples, then transform to the
 * declared world basis. Both bands must be finite and valid at every stencil sample. Missing,
 * nonfinite or numerically uncertified diagnostics write NaNs and zero validity. Geographic and
 * Web Mercator use local WGS84 tangent scales. Geographic sample rows exclude the poles.
 * Derivatives use the supplied velocity components and affine without reprojection.
 *
 * A critical cell is the quad between four neighbouring sample centres. Up to two isolated zeros
 * of each bilinear interpolant are classified by its Jacobian. All four corners must be usable.
 * The first eligible incident cell in raster order owns a shared edge or corner. The owner
 * requires a nonsingular Jacobian and the same classification in every eligible incident cell
 * before emitting the root.
 * Compact order is cell-major, then increasing local column and row. Degenerate cases can
 * leave cells unresolved. The compact count is exact for accepted roots, including when capacity is zero.
 *
 * Per-frame: band-buffer contents and parameters (affine and degeneracy tolerance).
 * Compile-time: id, band metadata and view layouts, grid dimensions and pixel interpretation,
 * spatialContext, cellSizeMode, output views and compact capacity.
 */
export class GPUVectorFieldTopology implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly estimatedCommandNodeCount: number;

  private readonly grid: GPURasterMetadata;
  private readonly bandU: GPURasterBand;
  private readonly bandV: GPURasterBand;
  private readonly parameters: GraphDataView<'float32'>;
  private readonly cellSizeMode: GPURasterCellSizeMode;
  private readonly output: GPUVectorFieldTopologyOutput;
  private readonly bindingViews: Readonly<Record<string, GraphDataView | undefined>>;

  constructor(props: GPUVectorFieldTopologyProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'u',
      'v',
      'grid',
      'spatialContext',
      'cellSizeMode',
      'parameters',
      'output'
    ]);
    const id = captured.id ?? VECTOR_FIELD_TOPOLOGY_ID;
    const cellSizeMode = captured.cellSizeMode ?? 'uniform';
    const {cellCount, grid} = validateVectorFieldTopologyGrid(id, captured.grid, cellSizeMode);
    const bandU = captureVectorBand(id, 'u', captured.u, cellCount);
    const bandV = captureVectorBand(id, 'v', captured.v, cellCount);
    const spatialContext = resolveGPUSpatialContext(id, captured.spatialContext, {
      coordinateSpaces: ['planar', 'longitude-latitude'],
      metricsByCoordinateSpace: {planar: ['none', 'native'], 'longitude-latitude': ['none']}
    });
    validateRequirement(
      id,
      (spatialContext.coordinateSpace === 'longitude-latitude') === (cellSizeMode === 'geographic'),
      'longitude-latitude spatialContext and geographic cellSizeMode must be supplied together'
    );

    const inputs = {
      'u.storage.values': bandU.storage.values,
      'u.validity': bandU.validity,
      'v.storage.values': bandV.storage.values,
      'v.validity': bandV.validity,
      parameters: captured.parameters
    };
    validateSinglePackedView(captured.parameters, ['float32'], `${id} parameters`, id);
    validateViewLength(
      id,
      'parameters',
      captured.parameters,
      GPU_VECTOR_FIELD_TOPOLOGY_PARAMETER_LENGTH
    );

    validateRequirement(
      id,
      captured.output && typeof captured.output === 'object',
      'output must contain raster and criticalPoints views'
    );
    const {diagnostics, swirlingStrength, validity, criticalPoints} = captureConstructionFields(
      captured.output,
      ['diagnostics', 'swirlingStrength', 'validity', 'criticalPoints']
    );
    validateRequirement(
      id,
      criticalPoints && typeof criticalPoints === 'object',
      'output.criticalPoints must contain compact views and status'
    );
    const list = captureConstructionFields(criticalPoints, [
      'ids',
      'positions',
      'classes',
      'status'
    ]);
    const suppliedStatus = list.status;
    validateRequirement(
      id,
      suppliedStatus && typeof suppliedStatus === 'object',
      'output.criticalPoints.status must contain one uint32 view per status field'
    );
    for (
      let descriptor: object | null = suppliedStatus;
      descriptor && descriptor !== Object.prototype;
      descriptor = Object.getPrototypeOf(descriptor)
    ) {
      for (const key of Reflect.ownKeys(descriptor)) {
        if (descriptor !== suppliedStatus) {
          const property = Object.getOwnPropertyDescriptor(descriptor, key);
          if (key === 'constructor' || typeof property?.value === 'function') continue;
        }
        validateRequirement(
          id,
          STATUS_FIELDS.some(field => field === key),
          `output.criticalPoints.status.${String(key)} is unsupported; expected count, requiredCount, overflow, unresolvedCount or complete`
        );
      }
    }
    const status = captureConstructionFields(suppliedStatus, STATUS_FIELDS);
    validateCompactOutput(id, {ids: list.ids, status}, 'output.criticalPoints');
    validateCapacity(
      id,
      'output.criticalPoints.ids capacity',
      list.ids.length,
      0,
      GPU_VECTOR_FIELD_TOPOLOGY_MAXIMUM_CRITICAL_POINT_COUNT
    );
    for (const [size, path, view, format] of [
      [cellCount, 'output.diagnostics', diagnostics, 'float32x4'],
      [cellCount, 'output.swirlingStrength', swirlingStrength, 'float32'],
      [cellCount, 'output.validity', validity, 'uint32'],
      [list.ids.length, 'output.criticalPoints.positions', list.positions, 'float32x2'],
      [list.ids.length, 'output.criticalPoints.classes', list.classes, 'uint32'],
      ...STATUS_FIELDS.map(
        field => [1, `output.criticalPoints.status.${field}`, status[field], 'uint32'] as const
      )
    ] as const) {
      validateSinglePackedView(view, [format], `${id} ${path}`, id);
      validateViewLength(id, path, view, size);
    }
    const outputs = {
      'output.diagnostics': diagnostics,
      'output.swirlingStrength': swirlingStrength,
      'output.validity': validity,
      'output.criticalPoints.ids': list.ids,
      'output.criticalPoints.positions': list.positions,
      'output.criticalPoints.classes': list.classes,
      ...Object.fromEntries(
        STATUS_FIELDS.map(field => [`output.criticalPoints.status.${field}`, status[field]])
      )
    };
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs);
    // The publication dispatch reads the reduction result and writes the other status fields.
    const publicationDispatch = {
      inputs: [status.unresolvedCount],
      outputs: [status.count, status.requiredCount, status.overflow, status.complete]
    };
    validateRasterWritableDispatches(
      `${id} output.criticalPoints.status (reading unresolvedCount)`,
      publicationDispatch.inputs,
      publicationDispatch.outputs,
      [publicationDispatch]
    );
    this.id = id;
    this.spatialContext = spatialContext;
    this.estimatedCommandNodeCount = MAXIMUM_TOPOLOGY_COMMAND_NODES;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.grid = grid;
    this.bandU = bandU;
    this.bandV = bandV;
    this.parameters = captured.parameters;
    this.cellSizeMode = cellSizeMode;
    this.output = {diagnostics, swirlingStrength, validity, criticalPoints: {...list, status}};
    this.bindingViews = {...inputs, ...outputs};
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, grid, bandU, bandV, parameters, cellSizeMode, output} = this;
    validateGraphViewsBelongToGraph(id, graph, Object.values(this.bindingViews));
    validateGraphChunkBindingRanges(
      graph,
      id,
      Object.fromEntries(
        Object.entries(this.bindingViews).filter(([, view]) => view && view.length > 0)
      )
    );
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'interpolation cell position scratch',
      (grid.width - 1) * (grid.height - 1) * 16,
      'use a smaller grid'
    );
    return getVectorFieldTopologyNodes(graph, {
      id,
      grid,
      bandU,
      bandV,
      parameters,
      cellSizeMode,
      output
    });
  }
}

function captureVectorBand(
  id: string,
  name: 'u' | 'v',
  band: GPURasterBand,
  cellCount: number
): GPURasterBufferBand<'float32'> {
  validateRequirement(
    id,
    band !== null && typeof band === 'object',
    `${name} must be a raster band`
  );
  const {storage, format, ...metadata} = captureConstructionFields(band, [
    'storage',
    'format',
    'id',
    'validity',
    'scale',
    'offset',
    'noDataValue'
  ]);
  validateRequirement(
    id,
    storage !== null && typeof storage === 'object',
    `${name}.storage must be a buffer-backed float32 raster storage`
  );
  const kind = storage.kind;
  validateRequirement(
    id,
    kind === 'buffer' && format === 'float32',
    `${name} must be a buffer-backed float32 raster band`
  );
  const {values} = captureConstructionFields(storage, ['values']);
  validateRequirement(
    id,
    typeof metadata.id === 'string' && metadata.id.length > 0,
    `${name}.id must be a nonempty raster band identifier`
  );
  if (metadata.scale !== undefined) validateFiniteNumber(id, `${name}.scale`, metadata.scale);
  if (metadata.offset !== undefined) validateFiniteNumber(id, `${name}.offset`, metadata.offset);
  if (metadata.noDataValue !== undefined && !Number.isNaN(metadata.noDataValue)) {
    validateFiniteNumber(id, `${name}.noDataValue`, metadata.noDataValue);
  }
  validateSinglePackedView(values, ['float32'], `${id} ${name}.storage.values`, id);
  validateViewLength(id, `${name}.storage.values`, values, cellCount);
  if (metadata.validity !== undefined) {
    validateSinglePackedView(metadata.validity, ['uint32'], `${id} ${name}.validity`, id);
    validateViewLength(id, `${name}.validity`, metadata.validity, cellCount);
  }
  return {...metadata, format, storage: {kind, values}};
}
