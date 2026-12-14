// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPURasterCellSizeMode} from '../../../analysis-core/contracts/raster-grid';
import type {GPUStatusScalar} from '../../../analysis-core/contracts/status';
import {
  snapshotRasterGrid,
  validateRasterGrid
} from '../../../analysis-core/graph-support/raster-grid-metadata';
import {captureConstructionFields} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {validateDisjointWritableViews} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {createSpatialStatisticsParameterNodes} from '../../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {
  createFillNode,
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {validateSpectralPoissonPlanarCRS} from '../../../raster-analysis/spectral-poisson/spectral-poisson-parameters';
import {validateTerrainBindings} from '../../terrain-processing/terrain-binding-preflight';
import {getPourPointSnapBody, POUR_POINT_SNAP_DECLARATIONS_WGSL} from './pour-point-snap-kernels';
import {getGPUTerrainPourPointSnapParameterValues} from './pour-point-snap-parameters';

const OPERATION = 'GPUTerrainPourPointSnap';
// A public GPUReduction level reduces up to 256 uint32 rows to one partial per workgroup.
const REDUCTION_ROWS_PER_WORKGROUP = 256;

export type GPUTerrainPourPointSnapStatus = {
  /** One uint32 row: number of input outlets with no published match. */
  unresolvedCount: GPUStatusScalar;
};

export type GPUTerrainPourPointSnapOutput = {
  /** Row-major snapped cell indices, or 0xffffffff for unresolved rows. */
  pourPoints: GraphDataView<'uint32'>;
  /** Caller IDs in input order, including for unresolved rows and duplicate destinations. */
  pourPointIds: GraphDataView<'uint32'>;
  /** Center-to-center ground distance, or NaN for unresolved rows. */
  distance: GraphDataView<'float32'>;
  /** One for a resolved outlet, zero for an unresolved outlet. */
  validity: GraphDataView<'uint32'>;
  status: GPUTerrainPourPointSnapStatus;
};

export type GPUTerrainPourPointSnapProps = {
  /** Node and transient ID prefix. Defaults to 'terrain-pour-point-snap'. */
  id?: string;
  /** Grid shared by accumulation and the watershed flow directions. */
  grid: GPURasterMetadata;
  /** Only 'uniform' is supported. Without CRS metadata, the caller supplies a linear affine. */
  cellSizeMode?: GPURasterCellSizeMode;
  /** Inclusive center-to-center distance in native grid units. Zero tests the original cell. */
  searchDistance: number;
  /**
   * Packed row-major float32 flow accumulation. Validity, raw no-data and calibration are honored.
   * An eligible cell has nonzero validity when provided, a finite raw sample, and a mathematical
   * calibrated value in [0, largest finite float32] using float32 scale and offset coefficients.
   * The band validity may also restrict snapping to streams.
   */
  accumulation: GPURasterBufferBand<'float32'>;
  /**
   * Optional upstream accumulation convergence word. A value other than 1 suppresses every match.
   * Supply GPUTerrainFlow's accumulationConverged to require a converged accumulation surface.
   */
  accumulationConverged?: GraphDataView<'uint32'>;
  /** Original outlet cells as row * grid.width + column. Out-of-grid indices are unresolved. */
  pourPoints: GraphDataView<'uint32'>;
  /** One arbitrary uint32 application ID per outlet. */
  pourPointIds: GraphDataView<'uint32'>;
  /** Caller-owned views. All row outputs have exactly the input outlet count. */
  output: GPUTerrainPourPointSnapOutput;
};

/**
 * Snaps each outlet independently to the eligible cell of highest accumulation within
 * searchDistance. Ties break by shortest squared ground distance, then lowest cell index.
 * The complete linear part of the uniform grid affine is used, including rotation and shear.
 * The exact ground-radius membership and distance order of the offsets are computed once from
 * the supplied affine. The published distances are float32. The affine-derived search window,
 * clipped to the tile dimensions, extends at most 32 cells along either pixel axis.
 *
 * Pass nonempty output.pourPoints directly to GPUTerrainWatersheds: unresolved cell indices are
 * ignored and collisions resolve to the first input row in that contributor. An outlet already
 * at its winning cell keeps its index and a zero distance. Matches never cross the tile edges.
 *
 * Compile-time: id, grid, cellSizeMode, searchDistance (sets window dimensions), band metadata,
 * view shapes and the presence of accumulation.validity and accumulationConverged.
 * Per-frame: contents of all supplied views. Outputs must be disjoint from input buffers and
 * from each other's storage binding ranges.
 */
export class GPUTerrainPourPointSnap implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: Readonly<GPUTerrainPourPointSnapProps>;
  private readonly search: ReturnType<typeof getGPUTerrainPourPointSnapParameterValues>;

  constructor(inputProps: GPUTerrainPourPointSnapProps) {
    const captured = captureConstructionFields(inputProps, [
      'id',
      'grid',
      'cellSizeMode',
      'searchDistance',
      'accumulation',
      'accumulationConverged',
      'pourPoints',
      'pourPointIds',
      'output'
    ]);
    const id = captured.id ?? 'terrain-pour-point-snap';
    this.id = id;
    validateRequirement(
      id,
      (captured.cellSizeMode ?? 'uniform') === 'uniform',
      'cellSizeMode must be uniform'
    );
    const grid = snapshotRasterGrid(captured.grid);
    const cellCount = validateRasterGrid(id, grid);
    validateSpectralPoissonPlanarCRS(id, grid.coordinateReferenceSystem);
    const band = captureConstructionFields(captured.accumulation, [
      'id',
      'format',
      'storage',
      'validity',
      'noDataValue',
      'scale',
      'offset'
    ]);
    const storage = band.storage;
    validateRequirement(
      id,
      band.format === 'float32' && storage?.kind === 'buffer',
      'accumulation must be a buffer-backed float32 raster band'
    );
    const accumulation = Object.freeze({
      ...band,
      storage: captureConstructionFields(storage, ['kind', 'values'])
    });
    const capturedOutput = captureConstructionFields(captured.output, [
      'pourPoints',
      'pourPointIds',
      'distance',
      'validity',
      'status'
    ]);
    validateRequirement(
      id,
      capturedOutput.status && typeof capturedOutput.status === 'object',
      'output.status must provide the unresolvedCount scalar view'
    );
    validateStatusFields(
      id,
      capturedOutput.status,
      ['unresolvedCount'],
      key => `output.status.${String(key)} is unsupported; only unresolvedCount is available`
    );
    const output = Object.freeze({
      ...capturedOutput,
      status: captureConstructionFields(capturedOutput.status, ['unresolvedCount'])
    });
    this.props = Object.freeze({...captured, grid, accumulation, output});
    this.search = getGPUTerrainPourPointSnapParameterValues(
      id,
      grid,
      captured.searchDistance,
      accumulation
    );

    validateSinglePackedView(captured.pourPoints, ['uint32'], `${id} pourPoints`);
    const outletCount = captured.pourPoints.length;
    validateCapacity(id, 'pourPoints length', outletCount, 0);
    for (const [name, view, length] of [
      ['pourPointIds', captured.pourPointIds, outletCount],
      ['accumulation.validity', accumulation.validity, cellCount],
      ['accumulationConverged', captured.accumulationConverged, 1],
      ['output.pourPoints', output.pourPoints, outletCount],
      ['output.pourPointIds', output.pourPointIds, outletCount],
      ['output.validity', output.validity, outletCount],
      ['output.status.unresolvedCount', output.status.unresolvedCount, 1]
    ] as const) {
      if (
        view === undefined &&
        (name === 'accumulation.validity' || name === 'accumulationConverged')
      ) {
        continue;
      }
      validateRequirement(id, view !== undefined, `${name} must be a packed uint32 view`);
      validateSinglePackedView(view, ['uint32'], `${id} ${name}`);
      validateViewLength(id, name, view, length);
    }
    validateSinglePackedView(
      accumulation.storage.values,
      ['float32'],
      `${id} accumulation.storage.values`
    );
    validateViewLength(id, 'accumulation.storage.values', accumulation.storage.values, cellCount);
    validateSinglePackedView(output.distance, ['float32'], `${id} output.distance`);
    validateViewLength(id, 'output.distance', output.distance, outletCount);

    const hasOutlets = outletCount > 0;
    const writableViews = {
      'output.pourPoints': hasOutlets ? output.pourPoints : undefined,
      'output.pourPointIds': hasOutlets ? output.pourPointIds : undefined,
      'output.distance': hasOutlets ? output.distance : undefined,
      'output.validity': hasOutlets ? output.validity : undefined,
      'output.status.unresolvedCount': output.status.unresolvedCount
    };
    // The status scalar is still written for an empty submission. Protect upstream rasters and
    // certificates even when no row views are bound.
    validateGraphOutputsDisjointFromInputs(id, writableViews, {
      pourPoints: hasOutlets ? captured.pourPoints : undefined,
      pourPointIds: hasOutlets ? captured.pourPointIds : undefined,
      'accumulation.storage.values': accumulation.storage.values,
      'accumulation.validity': accumulation.validity,
      accumulationConverged: captured.accumulationConverged
    });
    if (hasOutlets) {
      validateDisjointWritableViews(id, writableViews, {strictAlignedBindings: true});
    }

    const reductionLevels = Math.max(
      1,
      Math.ceil(Math.log2(Math.max(outletCount, 1)) / Math.log2(REDUCTION_ROWS_PER_WORKGROUP))
    );
    // Upload, snap, ID copy, status publish, and reduction levels plus its finalizer.
    this.estimatedCommandNodeCount = outletCount === 0 ? 1 : 5 + reductionLevels;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, search} = this;
    const {grid, accumulation, accumulationConverged, pourPoints, pourPointIds, output} = props;
    const {unresolvedCount} = output.status;
    const outletCount = pourPoints.length;
    if (outletCount === 0) {
      validateTerrainBindings(graph, id, {output: {status: {unresolvedCount}}});
      return [
        createFillNode(graph, {
          id: `${id}-publish-unresolved-count`,
          operation: OPERATION,
          view: unresolvedCount,
          type: 'u32',
          value: '0u'
        })
      ];
    }
    validateTerrainBindings(graph, id, props, {
      parameters: search.values.byteLength,
      'reduction scratch':
        Math.ceil(outletCount / REDUCTION_ROWS_PER_WORKGROUP) * Uint32Array.BYTES_PER_ELEMENT
    });

    const parameterUpload = createSpatialStatisticsParameterNodes(
      graph,
      `${id}-parameters`,
      search.values
    );
    const bindings: WGSLKernelBinding[] = [
      {name: 'outlets', view: pourPoints, type: 'u32', access: 'read'},
      {name: 'parameters', view: parameterUpload.parameters, type: 'u32', access: 'read'},
      {name: 'sourceAccumulation', view: accumulation.storage.values, type: 'u32', access: 'read'},
      {name: 'snappedCells', view: output.pourPoints, type: 'u32', access: 'read_write'},
      {name: 'validity', view: output.validity, type: 'u32', access: 'read_write'},
      {name: 'distance', view: output.distance, type: 'u32', access: 'read_write'}
    ];
    if (accumulation.validity) {
      bindings.push({
        name: 'sourceValidity',
        view: accumulation.validity,
        type: 'u32',
        access: 'read'
      });
    }
    if (accumulationConverged) {
      bindings.push({
        name: 'accumulationConverged',
        view: accumulationConverged,
        type: 'u32',
        access: 'read'
      });
    }
    const snap = createWGSLKernelNode(graph, {
      id: `${id}-snap`,
      operation: OPERATION,
      invocationCount: outletCount,
      bindings,
      declarations: POUR_POINT_SNAP_DECLARATIONS_WGSL,
      constants: {
        WIDTH: grid.width,
        HEIGHT: grid.height,
        OFFSET_COUNT: search.offsetCount
      },
      body: getPourPointSnapBody(Boolean(accumulation.validity), Boolean(accumulationConverged))
    });
    const copyIds = createWGSLKernelNode(graph, {
      id: `${id}-publish-ids`,
      operation: OPERATION,
      invocationCount: outletCount,
      bindings: [
        {name: 'sourceIds', view: pourPointIds, type: 'u32', access: 'read'},
        {name: 'resultIds', view: output.pourPointIds, type: 'u32', access: 'read_write'}
      ],
      body: 'resultIds[resultIdsOffset + index] = sourceIds[sourceIdsOffset + index];'
    });
    const resolvedCount = createTransientView(graph, `${id}-resolved-count`, 'uint32', 1);
    const reduction = new GPUReduction({
      id: `${id}-reduce-validity`,
      input: output.validity,
      output: resolvedCount,
      operation: 'sum'
    }).getCommandNodes(graph);
    const publishStatus = createWGSLKernelNode(graph, {
      id: `${id}-publish-unresolved-count`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        {name: 'resolvedCount', view: resolvedCount, type: 'u32', access: 'read'},
        {name: 'unresolvedCount', view: unresolvedCount, type: 'u32', access: 'read_write'}
      ],
      declarations: 'override OUTLET_COUNT: u32;',
      constants: {OUTLET_COUNT: outletCount},
      body: 'unresolvedCount[unresolvedCountOffset] = OUTLET_COUNT - resolvedCount[resolvedCountOffset];'
    });
    return [...parameterUpload.nodes, snap, copyIds, ...reduction, publishStatus];
  }
}
