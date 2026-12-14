// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPUGeneratedGeometryStatusPort} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateRasterGrid} from '../raster-band-utils';
import {snapshotRasterGrid} from '../raster-grid/raster-construction-snapshot';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {MASK_POLYGON_STATUS_FIELDS} from './mask-polygons-kernels';
import {createMaskPolygonNodes} from './mask-polygons-nodes';
import {
  GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH,
  validateMaskPolygonAffine
} from './mask-polygons-parameters';

/** Four side slots per cell, with up to four uint32 words each, keep a scratch binding at 16 MiB. */
export const GPU_RASTER_MASK_POLYGONS_MAXIMUM_CELL_COUNT = 262144;
const MAXIMUM_VERTEX_COUNT = 5 * GPU_RASTER_MASK_POLYGONS_MAXIMUM_CELL_COUNT;
const SCAN_NODE_ALLOWANCE = 16;
const SORT_NODE_ALLOWANCE = 256; // Published radix sort and its nested scans.
const FIXED_NODE_ALLOWANCE = 32;

/**
 * Each field is one uint32 row. Count fields describe the retained prefix. Required counts are
 * exact before output capacity is applied. Overflow is one when any polygon was dropped.
 * Complete is one when the output represents the entire valid class mask.
 */
export type GPURasterMaskPolygonsStatus = Required<
  Pick<GPUGeneratedGeometryStatusPort, (typeof MASK_POLYGON_STATUS_FIELDS)[number]>
>;

/** Caller-owned polygon buffers. Live offsets include their terminal entries. */
export type GPURasterMaskPolygonsOutput = {
  /** Closed rings in GPU interleaved XY. Use the GeoArrow materializer for native float64 XY. */
  positions: GraphDataView<'float32x2'>;
  /** Offsets into positions. Ring capacity is ringOffsets.length - 1. */
  ringOffsets: GraphDataView<'uint32'>;
  /** Offsets into rings. Polygon capacity is polygonOffsets.length - 1. */
  polygonOffsets: GraphDataView<'uint32'>;
  /** Raw categorical value of each polygon. At least polygon capacity rows. */
  polygonClassValue: GraphDataView<'uint32'>;
  /** Net area of each polygon in square units of the affine CRS. At least polygon capacity rows. */
  polygonArea: GraphDataView<'float32'>;
  /** First occupied row-major cell of each polygon. At least polygon capacity rows. */
  sourceFeatureRows: GraphDataView<'uint32'>;
  status: GPURasterMaskPolygonsStatus;
};

export type GPURasterMaskPolygonsProps = {
  id?: string;
  grid: GPURasterMetadata;
  /** Packed raw class IDs, using nonzero validity flags. Supply nodata through parameters. */
  input: GPURasterBufferBand<'uint32'>;
  /** Edge adjacency (default 4), or edge and corner adjacency (8). */
  connectivity?: 4 | 8;
  /** Uniform affine cell area in square CRS units. Defaults to uniform. */
  cellSizeMode?: 'uniform';
  /** Packed for this grid with getGPURasterMaskPolygonsParameterValues. */
  parameters: GraphDataView<'float32'>;
  output: GPURasterMaskPolygonsOutput;
};

/**
 * Extracts one polygon per connected class region. A ring starts at its smallest emitted (x, y)
 * and repeats that vertex to close. Shells are CCW and holes CW in the affine CRS. With
 * four-connectivity, touching holes of one region have separate rings. With eight-connectivity,
 * diagonal cell contacts can produce a ring that revisits a vertex.
 *
 * Polygons are ordered by first occupied cell, with the shell first and holes ordered by their
 * canonical grid edge IDs. Output capacities retain the longest prefix of whole polygons.
 *
 * Compile-time: grid, connectivity, cellSizeMode, view shapes and presence of validity.
 * Per-frame: input view contents, placement parameters packed for the raster affine and the
 * optional raw uint32 nodata class.
 */
export class GPURasterMaskPolygons implements GPUCommandNodeProducer {
  readonly id: string;
  readonly grid: Readonly<GPURasterMetadata>;
  readonly connectivity: 4 | 8;
  readonly estimatedCommandNodeCount: number;
  private readonly input: GPURasterBufferBand<'uint32'>;
  private readonly output: GPURasterMaskPolygonsOutput;
  private readonly parameters: GraphDataView<'float32'>;
  private readonly cellCount: number;
  private readonly doublingRounds: number;

  constructor(props: GPURasterMaskPolygonsProps) {
    const {
      id = 'raster-mask-polygons',
      grid,
      input,
      output,
      parameters,
      connectivity = 4,
      cellSizeMode = 'uniform'
    } = captureConstructionFields(props, [
      'id',
      'grid',
      'input',
      'output',
      'parameters',
      'connectivity',
      'cellSizeMode'
    ]);
    this.id = id;
    validateRequirement(
      id,
      grid && typeof grid === 'object',
      'grid must be a raster metadata object'
    );
    const gridFields = captureConstructionFields(grid, [
      'width',
      'height',
      'affine',
      'pixelInterpretation',
      'coordinateReferenceSystem',
      'level',
      'levelZeroOrigin'
    ]);
    validateRequirement(
      id,
      Array.isArray(gridFields.affine) && gridFields.affine.length === 6,
      'grid.affine must be six finite values'
    );
    this.grid = snapshotRasterGrid(gridFields);
    this.connectivity = connectivity;
    this.parameters = parameters;
    validateRequirement(
      id,
      input && typeof input === 'object',
      'input must be a packed uint32 buffer band'
    );
    const band = captureConstructionFields(input, [
      'id',
      'format',
      'storage',
      'validity',
      'noDataValue',
      'scale',
      'offset'
    ]);
    validateRequirement(
      id,
      band.storage && typeof band.storage === 'object',
      'input.storage must be a packed uint32 buffer descriptor'
    );
    this.input = {...band, storage: captureConstructionFields(band.storage, ['kind', 'values'])};
    validateRequirement(
      id,
      output && typeof output === 'object',
      'output must be a caller-owned polygon port'
    );
    const destinations = captureConstructionFields(output, [
      'positions',
      'ringOffsets',
      'polygonOffsets',
      'polygonClassValue',
      'polygonArea',
      'sourceFeatureRows',
      'status'
    ]);
    validateRequirement(
      id,
      destinations.status && typeof destinations.status === 'object',
      'output.status must provide the eight named uint32 scalar views'
    );
    this.output = {
      ...destinations,
      status: captureWritableStatusFields(id, destinations.status, MASK_POLYGON_STATUS_FIELDS)
    };
    this.cellCount = validateRasterGrid(id, this.grid);
    validateMaximumCount(
      id,
      'grid cell count',
      this.cellCount,
      GPU_RASTER_MASK_POLYGONS_MAXIMUM_CELL_COUNT
    );
    validateMaskPolygonAffine(id, this.grid, this.cellCount);
    validateRequirement(
      id,
      connectivity === 4 || connectivity === 8,
      'connectivity must be 4 or 8'
    );
    validateRequirement(
      id,
      cellSizeMode === 'uniform',
      'cellSizeMode must be uniform (affine CRS area)'
    );
    this.validateViews();
    this.doublingRounds = Math.ceil(Math.log2(4 * this.cellCount));
    this.estimatedCommandNodeCount =
      FIXED_NODE_ALLOWANCE +
      (connectivity === 4 ? 5 : 3) * this.doublingRounds +
      4 * SCAN_NODE_ALLOWANCE +
      SORT_NODE_ALLOWANCE;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const views = [...Object.values(this.inputViews), ...Object.values(this.outputViews)];
    validateGraphViewsBelongToGraph(this.id, graph, views);
    // polygon-extents uses seven bindings. Publishing positions or polygon columns uses eight.
    const publishesGeometry =
      this.output.positions.length > 0 || this.output.polygonOffsets.length > 1;
    const requiredStorageBindings = publishesGeometry ? 8 : 7;
    const {maxStorageBuffersPerShaderStage} = graph.device.limits;
    validateRequirement(
      this.id,
      requiredStorageBindings <= maxStorageBuffersPerShaderStage,
      `selected output path needs ${requiredStorageBindings} storage buffers per shader stage (maxStorageBuffersPerShaderStage ${maxStorageBuffersPerShaderStage})`
    );
    const edgeCount = 4 * this.cellCount;
    validateRasterStorageBindings(
      graph,
      this.id,
      views.filter(view => view && view.length > 0),
      {
        'ring trace state': 16 * edgeCount,
        'polygon extent': 4 * (this.cellCount + 1),
        'prefix scan input': 4 * (edgeCount + 1),
        'projected lattice vertices': 8 * (this.grid.width + 1) * (this.grid.height + 1)
      }
    );
    return createMaskPolygonNodes(graph, {
      id: this.id,
      grid: this.grid,
      input: this.input,
      parameters: this.parameters,
      output: this.output,
      connectivity: this.connectivity,
      cellCount: this.cellCount,
      doublingRounds: this.doublingRounds
    });
  }

  private get inputViews() {
    return {
      'input.storage.values': this.input.storage.values,
      'input.validity': this.input.validity,
      parameters: this.parameters
    };
  }

  private get outputViews() {
    const {status, ...output} = this.output;
    return {
      ...Object.fromEntries(Object.entries(output).map(([name, view]) => [`output.${name}`, view])),
      ...Object.fromEntries(
        MASK_POLYGON_STATUS_FIELDS.map(name => [`output.status.${name}`, status[name]])
      )
    };
  }

  private validateViews(): void {
    const {id, input, output, parameters, cellCount} = this;
    validateRequirement(
      id,
      typeof input.id === 'string' && input.id.length > 0,
      'input.id must be a nonempty string'
    );
    validateRequirement(
      id,
      input.format === 'uint32' && input.storage.kind === 'buffer',
      'input must be a packed uint32 buffer band'
    );
    validateRequirement(
      id,
      (input.scale ?? 1) === 1 && (input.offset ?? 0) === 0,
      'input.scale must be 1 and input.offset must be 0 for raw classes'
    );
    validateRequirement(
      id,
      input.noDataValue === undefined,
      'input.noDataValue must be supplied through getGPURasterMaskPolygonsParameterValues'
    );
    validateSinglePackedView(input.storage.values, ['uint32'], `${id} input.storage.values`);
    validateViewLength(id, 'input.storage.values', input.storage.values, cellCount);
    if (input.validity !== undefined) {
      validateSinglePackedView(input.validity, ['uint32'], `${id} input.validity`);
      validateViewLength(id, 'input.validity', input.validity, cellCount);
    }
    validateSinglePackedView(parameters, ['float32'], `${id} parameters`);
    validateViewLength(id, 'parameters', parameters, GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH);
    const {
      positions,
      polygonOffsets,
      ringOffsets,
      polygonClassValue,
      polygonArea,
      sourceFeatureRows,
      status
    } = output;
    validateSinglePackedView(positions, ['float32x2'], `${id} output.positions`);
    validateMaximumCount(id, 'output.positions length', positions.length, MAXIMUM_VERTEX_COUNT);
    for (const [name, view] of [
      ['ringOffsets', ringOffsets],
      ['polygonOffsets', polygonOffsets]
    ] as const) {
      validateSinglePackedView(view, ['uint32'], `${id} output.${name}`);
      validateCapacity(
        id,
        `output.${name} length`,
        view.length,
        1,
        GPU_RASTER_MASK_POLYGONS_MAXIMUM_CELL_COUNT + 1
      );
    }
    const polygonCapacity = polygonOffsets.length - 1;
    for (const [name, view, format] of [
      ['polygonClassValue', polygonClassValue, 'uint32'],
      ['polygonArea', polygonArea, 'float32'],
      ['sourceFeatureRows', sourceFeatureRows, 'uint32']
    ] as const) {
      validateSinglePackedView(view, [format], `${id} output.${name}`);
      validateRequirement(
        id,
        view.length >= polygonCapacity,
        `output.${name} must have at least ${polygonCapacity} rows (polygon capacity)`
      );
    }
    for (const name of MASK_POLYGON_STATUS_FIELDS) {
      const view = status[name];
      validateSinglePackedView(view, ['uint32'], `${id} output.status.${name}`);
      validateRequirement(
        id,
        view.length === 1,
        `output.status.${name} must contain one uint32 row`
      );
    }
    validateGraphOutputsDisjointFromInputs(id, this.outputViews, this.inputViews);
    validateDisjointWritableViews(id, this.outputViews, {separateDispatches: true});
    if (polygonCapacity > 0) {
      validateDisjointWritableViews(
        id,
        {'output.polygonClassValue': polygonClassValue, 'output.polygonArea': polygonArea},
        {strictAlignedBindings: true}
      );
    }
  }
}
