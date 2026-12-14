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
import type {GPUBoundedResultStatusPort} from '../../analysis-core/contracts/status';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {getViewFactorHitNodes} from './view-factor-hits-nodes';
import {
  getViewFactorCellSizes,
  GPU_VIEW_FACTOR_HITS_PARAMETER_LENGTH,
  GPU_VIEW_FACTOR_MAXIMUM_ELEMENT_COUNT,
  GPU_VIEW_FACTOR_MAXIMUM_RAY_CELLS,
  GPU_VIEW_FACTOR_MAXIMUM_RAY_COUNT,
  GPU_VIEW_FACTOR_MAXIMUM_SAMPLES_PER_ELEMENT,
  GPU_VIEW_FACTOR_MAXIMUM_VISIBILITY_BYTES,
  getViewFactorBandSettings,
  VIEW_FACTOR_HITS_ID
} from './view-factor-radiosity-parameters';
import {captureRadiosityStatus, validateRadiosityView} from './view-factor-radiosity-views';

const STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'unresolvedCount',
  'invalidCount',
  'complete',
  'approximation'
] as const;

// For the capped ray and element counts, covers the radix passes, one scan and two reductions.
const HIT_PRIMITIVE_NODE_ALLOWANCE = 128;
const HIT_LOCAL_NODE_COUNT = 8;

/** All fields are single uint32 words, rewritten on every submission. */
export type GPUViewFactorHitsStatus = Required<
  Pick<GPUBoundedResultStatusPort, (typeof STATUS_FIELDS)[number]>
>;

/** Caller-owned CSR and element diagnostics in affine raster order. */
export type GPUViewFactorHitsOutput = {
  /** CSR offsets, length elementCount + 1. The final offset equals status.count. */
  offsets: GraphDataView<'uint32'>;
  /** Strictly ascending unique target IDs within each row. Only the prefix up to count is live. */
  targets: GraphDataView<'uint32'>;
  /** Same capacity as targets. Each factor is the target's hit count divided by all row samples. */
  weights: GraphDataView<'float32'>;
  /** Physical facet area in squared native units. Inactive slots contain zero. */
  area: GraphDataView<'float32'>;
  /** Fraction escaping the finite DSM at or above the horizon. Inactive slots contain NaN. */
  skyFraction: GraphDataView<'float32'>;
  /** Fraction leaving the finite DSM below the horizon. Inactive slots contain NaN. */
  belowHorizonEscapeFraction: GraphDataView<'float32'>;
  /** Both escape fractions plus the retained hit weights. Inactive slots contain NaN. */
  rowSum: GraphDataView<'float32'>;
  /** Maximum outgoing retained-pair |A_i F_ij - A_j F_ji|. Absent reverse entries count as zero. */
  reciprocityError: GraphDataView<'float32'>;
  /** One for active rows with all rays resolved and all hits retained, zero otherwise. */
  validity: GraphDataView<'uint32'>;
  /** Count and requiredCount count distinct directed hits. unresolvedCount counts unclassified rays. */
  status: GPUViewFactorHitsStatus;
};

/** DSM, bounded sampling plan, live seed and caller-owned outputs. */
export type GPUViewFactorHitsProps = {
  id?: string;
  /** Local planar native coordinates. Heights and the raster axes use the same units. */
  spatialContext?: GPUSpatialContext;
  /** Axis-aligned affine, with either sign on each axis. */
  grid: GPURasterMetadata;
  cellSizeMode?: 'uniform';
  /** Packed raw float32 DSM with optional validity. Pass its calibration to the parameter packer. */
  elevation: GPURasterBufferBand<'float32'>;
  /** Live seed, affine cell sizes and band calibration from getGPUViewFactorHitsParameterValues. */
  parameters: GraphDataView<'uint32'>;
  samplesPerElement: number;
  /** Includes the positive-column and positive-row internal edge slots per cell. Defaults to true. */
  includeWalls?: boolean;
  /** Defaults to min(width + height, GPU_VIEW_FACTOR_MAXIMUM_RAY_CELLS). */
  maximumRayCells?: number;
  /** Payload bytes available for target and factor entries. Metadata and transient scratch are separate. */
  maximumVisibilityBytes: number;
  output: GPUViewFactorHitsOutput;
};

/**
 * Builds sparse view factors for a stepped 2.5D solid by emitting one cosine-weighted ray per
 * counter, uniformly sampling the entire source facet. Element IDs are cell-major. With walls
 * enabled, each cell has three slots: top, edge at its positive column, edge at its positive row.
 * An internal edge spans the two cell heights and faces the lower cell. Equal-height, invalid
 * and outer edges are inactive. With walls disabled, the top ID is the cell index and a ray
 * blocked by a step is unresolved. Boundary escapes at or above the horizon reach the sky,
 * while downward escapes contribute to belowHorizonEscapeFraction.
 *
 * Per-frame: packed elevation, validity, seed, affine cell sizes and band calibration from the
 * parameter view, and all output contents. Repack parameters for affine or calibration changes
 * on the same shape. Compile-time: ID, contexts, grid shape, port bindings, sampling and visibility
 * budgets, includeWalls.
 * Missing cells are holes in the input evidence. Rays entering them are unresolved. The result
 * is certified complete when every valid facet's samples are classified, all hit entries fit,
 * and the DSM has no invalid cells. Monte Carlo approximation is always reported.
 */
export class GPUViewFactorHits implements GPUCommandNodeProducer {
  readonly id: string;
  readonly elementCount: number;
  readonly estimatedCommandNodeCount = HIT_LOCAL_NODE_COUNT + HIT_PRIMITIVE_NODE_ALLOWANCE;

  private readonly plan: {
    width: number;
    height: number;
    elementCount: number;
    elementsPerCell: number;
    samplesPerElement: number;
    maximumRayCells: number;
    capacity: number;
    elevation: GPURasterBufferBand<'float32'>;
    parameters: GraphDataView<'uint32'>;
    output: GPUViewFactorHitsOutput;
  };

  constructor(props: GPUViewFactorHitsProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'spatialContext',
      'cellSizeMode',
      'elevation',
      'parameters',
      'samplesPerElement',
      'includeWalls',
      'maximumRayCells',
      'maximumVisibilityBytes',
      'output'
    ]);
    const id = captured.id ?? VIEW_FACTOR_HITS_ID;
    this.id = id;
    resolveGPUSpatialContext(id, captured.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native']
    });
    validateRequirement(
      id,
      captured.cellSizeMode === undefined || captured.cellSizeMode === 'uniform',
      "cellSizeMode must be 'uniform'"
    );
    validateRequirement(id, captured.grid != null, 'grid must be supplied');
    const gridFields = captureConstructionFields(captured.grid, [
      'width',
      'height',
      'affine',
      'pixelInterpretation'
    ]);
    validateRequirement(
      id,
      Array.isArray(gridFields.affine) && gridFields.affine.length === 6,
      'grid.affine must contain six finite values'
    );
    const {affine} = gridFields;
    const grid = {
      ...gridFields,
      affine: [affine[0], affine[1], affine[2], affine[3], affine[4], affine[5]] as const
    };
    getViewFactorCellSizes(id, grid);
    const {width, height} = grid;

    const includeWalls = captured.includeWalls === undefined ? true : captured.includeWalls;
    validateRequirement(id, typeof includeWalls === 'boolean', 'includeWalls must be boolean');
    const elementsPerCell = includeWalls ? 3 : 1;
    const elementCount = width * height * elementsPerCell;
    this.elementCount = elementCount;
    validateMaximumCount(
      id,
      'elementCount',
      elementCount,
      GPU_VIEW_FACTOR_MAXIMUM_ELEMENT_COUNT,
      'GPU_VIEW_FACTOR_MAXIMUM_ELEMENT_COUNT'
    );
    const {samplesPerElement, parameters} = captured;
    validateCapacity(
      id,
      'samplesPerElement',
      samplesPerElement,
      1,
      GPU_VIEW_FACTOR_MAXIMUM_SAMPLES_PER_ELEMENT,
      'GPU_VIEW_FACTOR_MAXIMUM_SAMPLES_PER_ELEMENT'
    );
    validateMaximumCount(
      id,
      'elementCount * samplesPerElement',
      elementCount * samplesPerElement,
      GPU_VIEW_FACTOR_MAXIMUM_RAY_COUNT,
      'GPU_VIEW_FACTOR_MAXIMUM_RAY_COUNT'
    );
    const maximumRayCells =
      captured.maximumRayCells ?? Math.min(width + height, GPU_VIEW_FACTOR_MAXIMUM_RAY_CELLS);
    validateCapacity(
      id,
      'maximumRayCells',
      maximumRayCells,
      1,
      GPU_VIEW_FACTOR_MAXIMUM_RAY_CELLS,
      'GPU_VIEW_FACTOR_MAXIMUM_RAY_CELLS'
    );
    validateCapacity(
      id,
      'maximumVisibilityBytes',
      captured.maximumVisibilityBytes,
      0,
      GPU_VIEW_FACTOR_MAXIMUM_VISIBILITY_BYTES,
      'GPU_VIEW_FACTOR_MAXIMUM_VISIBILITY_BYTES'
    );

    validateRequirement(
      id,
      captured.elevation != null,
      'elevation must be a packed float32 buffer band'
    );
    const band = captureConstructionFields(captured.elevation, [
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
      band.format === 'float32' && band.storage?.kind === 'buffer',
      'elevation must be a packed float32 buffer band'
    );
    const elevation = {
      ...band,
      storage: captureConstructionFields(band.storage, ['kind', 'values'])
    };
    validateRadiosityView(
      id,
      'elevation.storage.values',
      elevation.storage.values,
      'float32',
      width * height
    );
    if (elevation.validity !== undefined) {
      validateRadiosityView(id, 'elevation.validity', elevation.validity, 'uint32', width * height);
    }
    getViewFactorBandSettings(id, elevation);
    validateRadiosityView(
      id,
      'parameters',
      parameters,
      'uint32',
      GPU_VIEW_FACTOR_HITS_PARAMETER_LENGTH
    );

    validateRequirement(id, captured.output != null, 'output must be supplied');
    const ports = captureConstructionFields(captured.output, [
      'offsets',
      'targets',
      'weights',
      'area',
      'skyFraction',
      'belowHorizonEscapeFraction',
      'rowSum',
      'reciprocityError',
      'validity',
      'status'
    ]);
    const status = captureRadiosityStatus(id, ports.status, STATUS_FIELDS);
    const output = {...ports, status};
    validateRadiosityView(id, 'output.offsets', output.offsets, 'uint32', elementCount + 1);
    validateRadiosityView(id, 'output.targets', output.targets, 'uint32');
    validateMaximumCount(
      id,
      'output.targets capacity',
      output.targets.length,
      GPU_VIEW_FACTOR_MAXIMUM_RAY_COUNT,
      'GPU_VIEW_FACTOR_MAXIMUM_RAY_COUNT'
    );
    validateRadiosityView(id, 'output.weights', output.weights, 'float32', output.targets.length);
    validateRadiosityView(id, 'output.validity', output.validity, 'uint32', elementCount);
    for (const name of [
      'area',
      'skyFraction',
      'belowHorizonEscapeFraction',
      'rowSum',
      'reciprocityError'
    ] as const) {
      validateRadiosityView(id, `output.${name}`, output[name], 'float32', elementCount);
    }
    const capacity = Math.min(
      output.targets.length,
      Math.floor(captured.maximumVisibilityBytes / 8)
    );
    const {status: outputStatus, ...outputViews} = output;
    const writable = {...outputViews, ...outputStatus};
    validateDisjointWritableViews(id, writable, {strictAlignedBindings: true});
    validateGraphOutputsDisjointFromInputs(id, writable, {
      'elevation.storage.values': elevation.storage.values,
      'elevation.validity': elevation.validity,
      parameters
    });
    if (capacity > 0) {
      validateWritableBuffersDisjointFromReadOnly(
        id,
        {'output.reciprocityError': output.reciprocityError},
        {
          'output.offsets': output.offsets,
          'output.area': output.area,
          'output.targets': output.targets,
          'output.weights': output.weights
        }
      );
    }
    validateWritableBuffersDisjointFromReadOnly(
      id,
      {
        'output.status.count': status.count,
        'output.status.requiredCount': status.requiredCount,
        'output.status.overflow': status.overflow,
        'output.status.complete': status.complete,
        'output.status.approximation': status.approximation
      },
      {
        'output.status.invalidCount': status.invalidCount,
        'output.status.unresolvedCount': status.unresolvedCount
      }
    );
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.plan = {
      width,
      height,
      elementCount,
      elementsPerCell,
      samplesPerElement,
      maximumRayCells,
      capacity,
      elevation,
      parameters,
      output
    };
  }

  /** Declares ray tracing, sparse compaction and diagnostics for graph replay. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {elevation, parameters, output, elementCount, samplesPerElement} = this.plan;
    const {status, ...outputViews} = output;
    const views = [
      elevation.storage.values,
      elevation.validity,
      parameters,
      ...Object.values(outputViews),
      ...Object.values(status)
    ];
    validateGraphViewsBelongToGraph(this.id, graph, views);
    validateRasterStorageBindings(
      graph,
      this.id,
      views.filter(view => view?.length !== 0),
      {
        'ray sort column': 4 * elementCount * samplesPerElement,
        'CSR count and offset column': 4 * (elementCount + 1)
      }
    );
    return getViewFactorHitNodes(graph, this.id, this.plan, HIT_PRIMITIVE_NODE_ALLOWANCE);
  }
}
