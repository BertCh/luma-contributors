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
import {
  type GPUSpatialContext,
  type GPUCompletenessStatusPort,
  type GPUInvalidStatusPort,
  type GPUIterationStatusPort,
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateMaximumCount,
  validateRequirement,
  validateViewLength
} from '@luma-contributors/analysis/analysis-core';
import {getGraphViewBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import type {GPUVerticalDatumMetadata} from '../../analysis-core/contracts/vertical-datum';
import {
  validateGraphViewsBelongToGraph,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {snapshotRasterBand, validateRasterGrid} from '../raster-band-utils';
import {snapshotRasterGrid} from '../raster-grid/raster-construction-snapshot';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {
  createReactionDiffusionNodes,
  REACTION_DIFFUSION_COEFFICIENT_COUNT
} from './reaction-diffusion-kernels';
import {
  getReactionDiffusionPlan,
  GPU_REACTION_DIFFUSION_MAXIMUM_CELL_COUNT,
  GPU_REACTION_DIFFUSION_MAXIMUM_STEP_COUNT,
  GPU_REACTION_DIFFUSION_PARAMETER_LENGTH
} from './reaction-diffusion-parameters';

const STATUS_KEYS = ['iterationCount', 'invalidCount', 'complete'] as const;

/** A uint32 sum over at most 2^24 cells needs at most three 256-way levels and finalization. */
const INVALID_COUNT_NODE_ALLOWANCE = 4;
/** The published raster neighborhood pass dispatches its rate-band identity filter in 8×8 tiles. */
const RATE_BAND_WORKGROUP_SIDE = 8;

export type GPUReactionDiffusionBoundary = 'no-flux' | 'periodic';

export type GPUReactionDiffusionStatus = Required<
  Pick<GPUIterationStatusPort, 'iterationCount'> &
    Pick<GPUInvalidStatusPort, 'invalidCount'> &
    Pick<GPUCompletenessStatusPort, 'complete'>
>;

export type GPUReactionDiffusionOutput = {
  /** Second caller-owned packed (U,V) state. Its contents are scratch after submission. */
  alternate: GraphDataView<'float32x2'>;
  /** Each field is one packed uint32 row, rewritten on each submission. */
  status: GPUReactionDiffusionStatus;
};

export type GPUReactionDiffusionProps = {
  id?: string;
  /**
   * Orthogonal planar raster. Its affine axis lengths are the minimum supported frame spacings.
   * Diffusivities are expressed in squared affine units per model time.
   * A declared CRS must establish matching linear units for the horizontal axes and spatial context.
   */
  grid: GPURasterMetadata;
  spatialContext?: GPUSpatialContext;
  /** Uniform planar cell spacing, independent of geographic latitude. */
  cellSizeMode?: 'uniform';
  /** Caller-owned state, packed (U,V) in raster order. Receives the last completed step in place. */
  state: GraphDataView<'float32x2'>;
  /** Optional cell mask. Nonzero includes the cell; masked faces have zero flux. */
  mask?: GraphDataView<'uint32'>;
  /** Two co-registered buffer bands replacing the scalar feed and kill rates, after calibration. */
  rateRaster?: {
    feed: GPURasterBufferBand<'float32'>;
    kill: GPURasterBufferBand<'float32'>;
  };
  /** Packed settings from getGPUReactionDiffusionParameterValues in a GPUParameterBuffer. */
  parameters: GraphDataView<'float32'>;
  /** Maximum time step allowed in parameters. */
  maximumTimeStep: number;
  /** Upper bound on both diffusivities in parameters. */
  maximumDiffusivity: number;
  /** Defaults to no-flux. Periodic wraps both axes. */
  boundary?: GPUReactionDiffusionBoundary;
  /** Number of explicit time steps per submission. Zero validates inputs without advancing. */
  stepCount: number;
  output: GPUReactionDiffusionOutput;
};

/**
 * Advances a Gray–Scott raster with a synchronous five-point diffusion stencil and forward Euler.
 *
 * Per-frame: state, mask, feed/kill band contents and settings, including the frame's axis metrics.
 * Compile-time: raster dimensions, minimum axis spacings, spatial context, boundary, step count,
 * stability envelope, band metadata and view bindings.
 *
 * Masked cells keep their values and close all incident faces. Missing or out-of-range rates
 * and concentrations outside the finite range [0, 2^120] in unmasked cells refuse the whole run.
 * Status.invalidCount counts those cells once each. Invalid runtime settings also refuse the run.
 * A trial step producing any active concentration outside [0, 2^120] is discarded. Remaining
 * raster steps are disarmed and the last accepted state is published in the primary view.
 * Status.iterationCount counts accepted steps. Status.complete certifies that settings and inputs
 * were usable and that all requested steps finished, including a zero-step request.
 */
export class GPUReactionDiffusion implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: GPUReactionDiffusionProps;
  private readonly cellCount: number;
  private readonly plan: ReturnType<typeof getReactionDiffusionPlan>;

  constructor(props: GPUReactionDiffusionProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'spatialContext',
      'cellSizeMode',
      'state',
      'mask',
      'rateRaster',
      'parameters',
      'maximumTimeStep',
      'maximumDiffusivity',
      'boundary',
      'stepCount',
      'output'
    ]);
    const id = captured.id ?? 'reaction-diffusion';
    this.id = id;
    const grid = snapshotRasterGrid(captured.grid);
    const cellCount = validateRasterGrid(id, grid);
    validateCapacity(
      id,
      'grid cell count',
      cellCount,
      1,
      GPU_REACTION_DIFFUSION_MAXIMUM_CELL_COUNT
    );
    validateRequirement(
      id,
      grid.pixelInterpretation === 'area' || grid.pixelInterpretation === 'point',
      "grid.pixelInterpretation must be 'area' or 'point'"
    );
    validateRequirement(
      id,
      (captured.cellSizeMode ?? 'uniform') === 'uniform',
      "cellSizeMode must be 'uniform' for planar ground spacing"
    );
    this.plan = getReactionDiffusionPlan(
      id,
      captured.maximumTimeStep,
      captured.maximumDiffusivity,
      grid,
      captured.spatialContext
    );
    const boundary = captured.boundary ?? 'no-flux';
    validateRequirement(
      id,
      boundary === 'no-flux' || boundary === 'periodic',
      "boundary must be 'no-flux' or 'periodic'"
    );
    validateCapacity(
      id,
      'stepCount',
      captured.stepCount,
      0,
      GPU_REACTION_DIFFUSION_MAXIMUM_STEP_COUNT
    );

    const capturedRates =
      captured.rateRaster && captureConstructionFields(captured.rateRaster, ['feed', 'kill']);
    const rateRaster = capturedRates && {
      feed: captureRateBand(id, 'rateRaster.feed', capturedRates.feed, cellCount),
      kill: captureRateBand(id, 'rateRaster.kill', capturedRates.kill, cellCount)
    };
    const output = captureConstructionFields(captured.output, ['alternate', 'status']);
    validateReactionStatusFields(id, output.status);
    const status = captureConstructionFields(output.status, STATUS_KEYS);

    validateReactionView(
      id,
      'parameters',
      captured.parameters,
      'float32',
      GPU_REACTION_DIFFUSION_PARAMETER_LENGTH
    );
    if (captured.mask !== undefined)
      validateReactionView(id, 'mask', captured.mask, 'uint32', cellCount);
    validateReactionView(id, 'state', captured.state, 'float32x2', cellCount);
    validateReactionView(id, 'output.alternate', output.alternate, 'float32x2', cellCount);
    for (const name of STATUS_KEYS) {
      validateReactionView(id, `output.status.${name}`, status[name], 'uint32', 1);
    }

    const sources = [
      captured.parameters,
      captured.mask,
      rateRaster?.feed.storage.values,
      rateRaster?.feed.validity,
      rateRaster?.kill.storage.values,
      rateRaster?.kill.validity
    ];
    const buffers = new Map<object, string>();
    for (const view of sources) {
      if (view) buffers.set(getGraphViewBufferIdentity(view), 'a read-only input');
    }
    for (const [name, view] of [
      ['state', captured.state],
      ['output.alternate', output.alternate],
      ...STATUS_KEYS.map(key => [`output.status.${key}`, status[key]] as const)
    ] as const) {
      const buffer = getGraphViewBufferIdentity(view);
      const conflictingPort = buffers.get(buffer);
      validateRequirement(
        id,
        !conflictingPort,
        `${name} must use a distinct buffer from ${conflictingPort}`
      );
      buffers.set(buffer, name);
    }

    this.cellCount = cellCount;
    this.estimatedCommandNodeCount =
      4 + INVALID_COUNT_NODE_ALLOWANCE + 2 * captured.stepCount + (rateRaster ? 2 : 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.props = {...captured, grid, boundary, rateRaster, output: {...output, status}};
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, cellCount} = this;
    const {state, mask, rateRaster, parameters, output} = props;
    const views = [
      state,
      mask,
      parameters,
      output.alternate,
      ...Object.values(output.status),
      rateRaster?.feed.storage.values,
      rateRaster?.feed.validity,
      rateRaster?.kill.storage.values,
      rateRaster?.kill.validity
    ];
    validateGraphViewsBelongToGraph(id, graph, views);
    if (rateRaster) {
      const maximumAxis =
        RATE_BAND_WORKGROUP_SIDE * graph.device.limits.maxComputeWorkgroupsPerDimension;
      validateMaximumCount(
        id,
        'grid.width with rateRaster',
        props.grid.width,
        maximumAxis,
        'published raster neighborhood dispatch'
      );
      validateMaximumCount(
        id,
        'grid.height with rateRaster',
        props.grid.height,
        maximumAxis,
        'published raster neighborhood dispatch'
      );
    }
    validateRasterStorageBindings(graph, id, views, {
      'packed cell rates': cellCount * 8,
      'invalid cell flags and reduction levels': cellCount * 4,
      'run state': 12,
      'step coefficients': REACTION_DIFFUSION_COEFFICIENT_COUNT * 4,
      'indirect dispatch': 12
    });
    return createReactionDiffusionNodes(graph, id, props, this.plan);
  }
}

function validateReactionStatusFields(id: string, status: GPUReactionDiffusionStatus): void {
  validateRequirement(id, Boolean(status), `output.status must provide ${STATUS_KEYS.join(', ')}`);
  // Inspect property names without invoking getter-backed status ports.
  for (
    let owner: object | null = status;
    owner && owner !== Object.prototype;
    owner = Object.getPrototypeOf(owner)
  ) {
    for (const field of Reflect.ownKeys(owner)) {
      if (owner !== status && field === 'constructor') continue;
      validateRequirement(
        id,
        STATUS_KEYS.some(allowed => field === allowed),
        `output.status.${String(field)} is unsupported (allowed: ${STATUS_KEYS.join(', ')})`
      );
    }
  }
}

function captureRateBand(
  id: string,
  name: string,
  input: GPURasterBufferBand<'float32'> & GPUVerticalDatumMetadata,
  cellCount: number
): GPURasterBufferBand<'float32'> {
  const captured =
    input &&
    captureConstructionFields(input, [
      'id',
      'format',
      'storage',
      'validity',
      'noDataValue',
      'scale',
      'offset',
      'verticalDatum'
    ]);
  validateRequirement(id, !!captured?.storage, `${name} must be a float32 buffer band`);
  const band = snapshotRasterBand(captured);
  validateRequirement(
    id,
    band.format === 'float32' && band.storage.kind === 'buffer',
    `${name} must be a float32 buffer band`
  );
  validateRequirement(
    id,
    typeof band.id === 'string' && band.id.length > 0,
    `${name}.id must be a nonempty string`
  );
  if (band.scale !== undefined) validateFiniteNumber(id, `${name}.scale`, band.scale);
  if (band.offset !== undefined) validateFiniteNumber(id, `${name}.offset`, band.offset);
  if (band.noDataValue !== undefined && !Number.isNaN(band.noDataValue)) {
    validateFiniteNumber(id, `${name}.noDataValue`, band.noDataValue);
  }
  validateReactionView(id, `${name}.storage.values`, band.storage.values, 'float32', cellCount);
  if (band.validity !== undefined)
    validateReactionView(id, `${name}.validity`, band.validity, 'uint32', cellCount);
  return band as GPURasterBufferBand<'float32'>;
}

function validateReactionView(
  id: string,
  name: string,
  view: GraphDataView,
  format: 'float32' | 'float32x2' | 'uint32',
  length: number
): void {
  validateSinglePackedView(view, [format], `${id} ${name}`, id);
  validateViewLength(id, name, view, length);
}
