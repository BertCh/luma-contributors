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
} from '../../../analysis-core/contracts/spatial-context';
import type {
  GPUApproximationStatusPort,
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort
} from '../../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {hasWidePointDensityBounds} from '../point-density-rectangular-route';
import {createProgressiveDensityNodes} from './progressive-density-kernels';
import {
  MAXIMUM_PROGRESSIVE_DENSITY_CELL_COUNT,
  MAXIMUM_PROGRESSIVE_DENSITY_TOTAL,
  PROGRESSIVE_DENSITY_PARAMETER_WORD_COUNT,
  PROGRESSIVE_DENSITY_PROGRESS_WORD_COUNT
} from './progressive-density-parameters';

type UintView = GraphDataView<'uint32'>;
type FloatView = GraphDataView<'float32'>;

export type GPUProgressiveDensityStatus = Required<
  GPUCompletenessStatusPort & GPUApproximationStatusPort & GPUInvalidStatusPort
>;

/** Caller-owned retained storage in separate non-transient buffers. Zero all words before use. */
export type GPUProgressiveDensityState = {
  /** Three uint32 words: consumed rows, rejected weights, and the retained cap encoded as cap + 1. */
  progress: UintView;
  /** One running uint32 density total per row-major cell. */
  sum: UintView;
};

export type GPUProgressiveDensityOutput = {
  /** Observed float32 density per cell, the inclusive lower bound on census density. */
  values: FloatView;
  /** Inclusive float32 upper bound per cell, including all possible unseen contributions. */
  upperBound: FloatView;
  /** One uint32: consumed rows with valid contributions, including off-grid rows. */
  rowCount: UintView;
  /** One float32: rowCount / populationRowCount, or 1 for an empty population. */
  coverage: FloatView;
  /**
   * complete certifies the census under the upstream float32 cell assignment.
   * approximation marks a usable partial grid. invalidCount counts invalid weights in
   * admitted batches and makes both cell fields unavailable (NaN).
   */
  status: GPUProgressiveDensityStatus;
};

export type GPUProgressiveDensityProps = {
  id?: string;
  /** Planar coordinates. Omitted means native planar coordinates. */
  spatialContext?: GPUSpatialContext;
  populationRowCount: number;
  /** One packed batch of XY positions. The view length is the batch row count. */
  positions: GraphDataView<'float32x2'>;
  /** Optional packed float32 nonnegative integer contribution per position. Omit for counts. */
  weights?: FloatView;
  /** Three uint32 words: rowOffset, remainingRowCount after this batch, maximumContribution. */
  parameters: UintView;
  /** Fixed inclusive [minX, minY, maxX, maxY] in the position frame. */
  bounds: readonly [number, number, number, number];
  /** Fixed positive [columns, rows]. */
  gridSize: readonly [number, number];
  state: GPUProgressiveDensityState;
  output: GPUProgressiveDensityOutput;
};

const STATUS_FIELDS = ['complete', 'approximation', 'invalidCount'] as const;
const OUTPUT_FIELDS = ['values', 'upperBound', 'rowCount', 'coverage'] as const;
const STATE_FIELDS = ['progress', 'sum'] as const;
// GPUPointDensity declares a count clear and accumulation, a finalize pass, and up to one
// bounds upload. Weighted batches add the atomic sum clear and accumulation.
const MAXIMUM_BATCH_DENSITY_NODES = 4;
const WEIGHTED_SUM_NODES = 2;

function getWritableViews(props: GPUProgressiveDensityProps): Record<string, GraphDataView> {
  const {state, output} = props;
  return {
    'state.progress': state.progress,
    'state.sum': state.sum,
    'output.values': output.values,
    'output.upperBound': output.upperBound,
    'output.rowCount': output.rowCount,
    'output.coverage': output.coverage,
    'output.status.complete': output.status.complete,
    'output.status.approximation': output.status.approximation,
    'output.status.invalidCount': output.status.invalidCount
  };
}

/**
 * Rectangular point density over consecutive batches in any caller-defined order.
 * Each unseen row can add between zero and maximumContribution to any one cell. Thus the
 * inclusive interval is [observed, observed + remainingRowCount * maximumContribution].
 * Both endpoints and the completion certificate use the upstream grid primitives' float32
 * cell assignment. Float32 rounding can move a point across an exact geometric cell edge.
 *
 * Submit on one queue with exclusive ownership of the non-transient retained state. For a
 * different batch length, import the same state into a new graph. Keep the grid, bounds,
 * weighting mode, populationRowCount and maximumContribution fixed. Off-grid and nonfinite
 * positions contribute zero and count toward coverage. All supplied weights must be valid,
 * including weights paired with off-grid positions.
 *
 * A replay, skipped offset, inconsistent remaining count, or incompatible contribution cap
 * leaves the retained prefix unchanged. An empty batch at the next offset publishes the
 * current prefix (and can initialize the cap). Before initialization, the cell fields are NaN.
 * A weight outside [0, maximumContribution], nonintegral or nonfinite invalidates the stream
 * until the state is cleared. Coverage counts admitted rows except those with invalid weights.
 *
 * Compile-time: populationRowCount, spatialContext, literal bounds, gridSize, view layouts
 * and the presence of weights. Per-frame: positions, weights and the batch parameter words.
 * The budget populationRowCount * maximumContribution must be at most 2^24. With that budget,
 * integer counts and sums match the unsmoothed rectangular GPUPointDensity count and atomic-sum
 * routes at census for finite positions, including positive zero for empty cells. Nonfinite
 * positions are explicitly excluded before either upstream primitive receives them.
 */
export class GPUProgressiveDensity implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly estimatedCommandNodeCount: number;
  private readonly cellCount: number;
  private readonly props: GPUProgressiveDensityProps;

  constructor(props: GPUProgressiveDensityProps) {
    const input = captureConstructionFields(props, [
      'id',
      'spatialContext',
      'populationRowCount',
      'positions',
      'weights',
      'parameters',
      'bounds',
      'gridSize',
      'state',
      'output'
    ]);
    const id = input.id ?? 'progressive-density';
    const identity = {id, contributor: 'GPUProgressiveDensity'};
    this.id = id;
    this.spatialContext = resolveGPUSpatialContext(id, input.spatialContext);
    validateRequirement(
      id,
      Array.isArray(input.bounds) && input.bounds.length === 4,
      'bounds must contain four literal endpoints [minX, minY, maxX, maxY]'
    );
    const bounds = [input.bounds[0], input.bounds[1], input.bounds[2], input.bounds[3]] as const;
    validateRequirement(
      id,
      bounds.every(value => typeof value === 'number' && Number.isFinite(Math.fround(value))) &&
        bounds[0] <= bounds[2] &&
        bounds[1] <= bounds[3],
      'bounds must be ordered finite float32 endpoints'
    );
    validateRequirement(
      id,
      !hasWidePointDensityBounds(bounds),
      'bounds must stay below the ordinary point density wide-bound threshold'
    );
    validateRequirement(
      id,
      Array.isArray(input.gridSize) && input.gridSize.length === 2,
      'gridSize must contain two integers [columns, rows]'
    );
    const gridSize = [input.gridSize[0], input.gridSize[1]] as const;
    const [columns, rows] = gridSize;
    validateCapacity(id, 'gridSize[0]', columns, 1, MAXIMUM_PROGRESSIVE_DENSITY_CELL_COUNT);
    validateCapacity(id, 'gridSize[1]', rows, 1, MAXIMUM_PROGRESSIVE_DENSITY_CELL_COUNT);
    this.cellCount = columns * rows;
    validateMaximumCount(
      id,
      'gridSize[0] * gridSize[1]',
      this.cellCount,
      MAXIMUM_PROGRESSIVE_DENSITY_CELL_COUNT
    );
    validateCapacity(
      id,
      'populationRowCount',
      input.populationRowCount,
      0,
      MAXIMUM_PROGRESSIVE_DENSITY_TOTAL
    );
    validateRequirement(
      id,
      input.state && typeof input.state === 'object',
      'state must be a map of packed views'
    );
    validateRequirement(
      id,
      input.output && typeof input.output === 'object',
      'output must be a map of packed views'
    );
    const state = captureConstructionFields(input.state, STATE_FIELDS);
    const output = captureConstructionFields(input.output, [...OUTPUT_FIELDS, 'status']);
    validateRequirement(
      id,
      output.status && typeof output.status === 'object',
      'output.status must be a map of one-row uint32 views'
    );
    this.props = {
      ...input,
      spatialContext: this.spatialContext,
      bounds,
      gridSize,
      state,
      output: {...output, status: captureWritableStatusFields(id, output.status, STATUS_FIELDS)}
    };
    const {positions, weights, parameters} = this.props;
    validateSinglePackedView(positions, ['float32x2'], identity, 'positions');
    validateCapacity(id, 'positions.length', positions.length, 0, input.populationRowCount);
    if (weights !== undefined) {
      validateSinglePackedView(weights, ['float32'], identity, 'weights');
      validateViewLength(id, 'weights', weights, positions.length);
    }
    const layouts = [
      ['parameters', parameters, 'uint32', PROGRESSIVE_DENSITY_PARAMETER_WORD_COUNT],
      ['state.progress', state.progress, 'uint32', PROGRESSIVE_DENSITY_PROGRESS_WORD_COUNT],
      ['state.sum', state.sum, 'uint32', this.cellCount],
      ['output.values', output.values, 'float32', this.cellCount],
      ['output.upperBound', output.upperBound, 'float32', this.cellCount],
      ['output.rowCount', output.rowCount, 'uint32', 1],
      ['output.coverage', output.coverage, 'float32', 1],
      ...STATUS_FIELDS.map(
        field => [`output.status.${field}`, this.props.output.status[field], 'uint32', 1] as const
      )
    ] as const;
    for (const [name, view, format, length] of layouts) {
      validateSinglePackedView(view, [format], identity, name);
      validateViewLength(id, name, view, length);
    }
    for (const field of STATE_FIELDS) {
      validateRequirement(
        id,
        !state[field].buffer.transient,
        `state.${field} must use a non-transient buffer`
      );
    }
    const writable = getWritableViews(this.props);
    validateGraphOutputsDisjointFromInputs(id, writable, {positions, weights, parameters});
    // The interval pass reads progress, and reads the running grid on an empty batch.
    const {'state.progress': progress, 'state.sum': sum, ...outputViews} = writable;
    validateGraphOutputsDisjointFromInputs(id, outputViews, {
      'state.progress': progress,
      'state.sum': sum
    });
    validateGraphOutputsDisjointFromInputs(id, {'state.sum': sum}, {'state.progress': progress});
    validateDisjointWritableViews(id, writable, {strictAlignedBindings: true});
    // Three stream nodes plus position sanitization, the density graph and optional weight validation.
    const batchNodes =
      positions.length > 0
        ? 1 + MAXIMUM_BATCH_DENSITY_NODES + (weights ? 1 + WEIGHTED_SUM_NODES : 0)
        : 0;
    this.estimatedCommandNodeCount = 3 + batchNodes;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {positions, weights, parameters} = props;
    const publishedViews = {parameters, ...getWritableViews(props)};
    if (positions.length === 0) {
      validateGraphViewsBelongToGraph(id, graph, [positions, weights]);
    }
    validateGraphChunkBindingRanges(
      graph,
      id,
      positions.length > 0 ? {positions, weights, ...publishedViews} : publishedViews
    );
    validateMaximumCount(
      id,
      'storage buffers per shader stage',
      7,
      graph.device.limits.maxStorageBuffersPerShaderStage
    );
    const scratch = [
      ['batch decision scratch', 4],
      ...(positions.length > 0
        ? ([
            ['batch position scratch', positions.length * 2 * Float32Array.BYTES_PER_ELEMENT],
            ['batch grid scratch', this.cellCount * Uint32Array.BYTES_PER_ELEMENT]
          ] as const)
        : []),
      ...(weights && weights.length > 0
        ? ([['batch weight scratch', weights.length * 4]] as const)
        : [])
    ] as const;
    for (const [name, byteLength] of scratch) {
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        name,
        byteLength,
        'reduce batch or grid size'
      );
      validateMaximumCount(id, `${name} byteLength`, byteLength, graph.device.limits.maxBufferSize);
    }
    return createProgressiveDensityNodes(graph, id, props);
  }
}
