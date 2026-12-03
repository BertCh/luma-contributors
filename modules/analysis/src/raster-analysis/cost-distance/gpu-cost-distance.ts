// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUHistogram,
  getViewBindingRange,
  type GPUCommandGraph,
  type GPUCommandGraphNodeCondition,
  type GPUCommandNode,
  type GraphBufferUse,
  type GraphDataView
} from '@luma.gl/graph/gpu-core';
import {GPURaster, type GPURasterBand, type GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUCommandNodeProducer} from '@luma.gl/graph/gpu-core';
import {
  validateGraphViewsBelongToGraph,
  validateFiniteNumber,
  validateCapacity,
  validateCommandNodeBudget,
  validateRequirement,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateRasterCellSizeMode,
  type GPURasterCellSizeMode
} from '../../analysis-core/contracts/raster-grid';
import {
  getRasterBandViews,
  getRasterBufferBandNodes,
  snapshotRasterBand,
  snapshotRasterGrid,
  validateParameterTarget,
  validateRasterBandBelongsToGraph,
  validateRasterGrid,
  validateRasterGridAxisAligned,
  validateRasterGridOrthogonal,
  validateRasterParameters
} from '../raster-band-utils';
import {
  createContributorTransientView,
  getRasterGridWGSL,
  writeRasterGridPrefix
} from './raster-grid-utils';
import {
  createIterationFinalizeNode,
  createIterationState,
  getIterationCondition,
  ITERATION_GATE_INTERVAL,
  ITERATION_GATE_WORKGROUP_SIZE,
  validateIterationBudget,
  type IterationState
} from '../../analysis-core/kernels/iteration-gate/index';
import {
  createRasterTiledRelaxation,
  createRasterTiledRelaxationNodes,
  getGPURasterRelaxationContinuationStateLength,
  getRasterRelaxationTileWGSL,
  RASTER_RELAXATION_TILE_SIZE
} from './raster-relaxation';
import {createCostDistanceRepairNodes} from './cost-distance-repair-nodes';
import {
  validateCostDistanceRepair,
  type GPUCostDistanceRepair
} from './cost-distance-repair-parameters';
import {getGraphViewBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {GET_QUIET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateRasterFractionalBindingByteLength,
  validateRasterFractionalWritableViews
} from '../fractional-coverage/raster-fractional-tile-kernel';

const OPERATION = 'GPUCostDistance';
const DEFAULT_MAXIMUM_ITERATIONS = 512;
/**
 * Default iterations per execution with `continuation`: 64 unrolled rounds are 16 gate nodes and
 * about 80 graph nodes instead of 640, and two executions cover the 96 plain tiled rounds that
 * precede the first directional sweep, so even a corridor needs a handful of submissions.
 */
const DEFAULT_CONTINUATION_MAXIMUM_ITERATIONS = 64;
const DEFAULT_SWEEP_AFTER_ITERATION = 96;
/** Each gate slot begins at the WebGPU storage binding alignment, matching the shared slot table. */
const GATE_SLOT_BYTE_STRIDE = 256;
/** The sweep switch is an unsigned round index interpolated into WGSL. */
const MAXIMUM_SWEEP_AFTER_ITERATION = 0xffffffff;
/** Covers band canonicalization, reset/publication, seed, optional bands/histogram and tie setup. */
const FIXED_COMMAND_NODE_ALLOWANCE = 64;
/** Covers repair's invalidation reset, seed, slot table, and warm initialization. */
const REPAIR_COMMAND_NODE_ALLOWANCE = 5;
const STATUS_FIELDS = ['converged', 'iterationCount', 'iterationLimitReached'] as const;

/** Number of float32 values read from {@link GPUCostDistanceProps.parameters}. */
export const GPU_COST_DISTANCE_PARAMETER_LENGTH = 8;

/** Sentinel written for "no back-link" (unreached or impassable) and "no band". */
export const GPU_COST_DISTANCE_NONE = 0xffffffff;

/**
 * Back-link, band and band count written when the iteration budget ran out before the value
 * could be certified (costs are then NaN, see {@link GPUCostDistanceOutput.costs}). Back-links: every
 * passable cell when the cost relaxation did not converge (its cost may still drop, and an
 * infinite cost may still become finite), and a zero-cost plateau cell whose tie level did not
 * converge. A converged run never writes it.
 */
export const GPU_COST_DISTANCE_UNRESOLVED = 0xfffffffe;

/**
 * CPU description of the settings packed by {@link getGPUCostDistanceParameterValues}. Cell size
 * and latitude band come from the grid passed next to it.
 */
export type GPUCostDistanceSettings = {
  /** Candidate costs above this value stay unreached. Defaults to `Infinity`. */
  costLimit?: number;
};

/**
 * Packs settings into the 8-float layout read by {@link GPUCostDistance}:
 * `[cellSizeX, cellSizeY, northEdge, southEdge, costLimit, 0, 0, 0]`, with the cell size and the
 * row-edge world y taken from `grid`.
 *
 * @throws If the pixel axes of `grid.affine` are not orthogonal (a sheared grid); rotated grids pass.
 */
export function getGPUCostDistanceParameterValues(
  settings: GPUCostDistanceSettings,
  grid: GPURasterMetadata,
  target: Float32Array = new Float32Array(GPU_COST_DISTANCE_PARAMETER_LENGTH)
): Float32Array {
  validateParameterTarget(
    'getGPUCostDistanceParameterValues',
    target,
    GPU_COST_DISTANCE_PARAMETER_LENGTH
  );
  validateRasterGridOrthogonal('getGPUCostDistanceParameterValues', grid);
  target.fill(0, 0, GPU_COST_DISTANCE_PARAMETER_LENGTH);
  writeRasterGridPrefix(target, grid);
  target[4] = settings.costLimit ?? Infinity;
  return target;
}

/** One-row status words of {@link GPUCostDistance}, named as in `GPUIterationStatusPort`. */
export type GPUCostDistanceStatus = {
  /**
   * One row: 1 when relaxation reached a fixpoint, 0 when `maximumIterations` stopped it. With
   * `output.backLinks`, also 0 when `maximumTieIterations` stopped the tie phase; the affected
   * back-links then read `GPU_COST_DISTANCE_UNRESOLVED`.
   */
  converged?: GraphDataView<'uint32'>;
  /**
   * One row: logical cost-relaxation rounds, including the first unchanged round on convergence.
   * Schedule-dependent: neighboring workgroups can observe updates within the same round.
   * At most `maximumIterations` new rounds per execution; cumulative with continuation. Compare final
   * costs and poll `converged`, rather than requiring equal counts between executions or devices.
   */
  iterationCount?: GraphDataView<'uint32'>;
  /**
   * One row: 1 when an iteration limit (`maximumIterations`, or `maximumTieIterations` with
   * `output.backLinks`) stopped the run before a fixpoint, else 0; always `1 - converged`.
   */
  iterationLimitReached?: GraphDataView<'uint32'>;
};

/**
 * Caller-owned state that lets {@link GPUCostDistance} spread one relaxation over several
 * executions (submissions) instead of unrolling every round into one graph.
 *
 * WebGPU has no GPU-side command loop, so rounds beyond the unrolled count can only run in a later
 * submission. The progress must outlive an execution, and graph transients may be aliased by the
 * lifetime planner, so both views must be imported buffers that nothing else writes.
 */
export type GPUCostDistanceContinuation = {
  /**
   * `uint32` state of {@link getGPURasterRelaxationContinuationStateLength} words (loop status,
   * restart word, tile activity). Create it zero-filled: zero means "no previous execution".
   * To force a restart, write a nonzero value at element
   * {@link GPU_RASTER_RELAXATION_RESTART_WORD} before the execution; the GPU clears it.
   */
  state: GraphDataView<'uint32'>;
  /**
   * `float32` working costs, one per cell, distinct from `output.costs`. They carry the partial
   * result between executions, while `output.costs` is rewritten each execution (NaN where
   * unresolved, see {@link GPUCostDistanceOutput.costs}).
   */
  values: GraphDataView<'float32'>;
};

/** Caller-owned outputs of {@link GPUCostDistance}. */
export type GPUCostDistanceOutput = {
  /**
   * Cost per cell, `+Infinity` when unreached or impassable. Its length must equal
   * `grid.width * grid.height`. When `maximumIterations` stopped the cost relaxation before a
   * fixpoint, every passable cell is NaN (unresolved: its cost might still drop, and an unreached
   * cell might still be reached), so a truncated run never reads as a converged one (library
   * rule 9). A converged run never writes NaN.
   */
  costs: GraphDataView<'float32'>;
  /**
   * Optional diagnostic stamps: per cell, the 1-based gated relaxation round in which its cost last decreased
   * (0 for source cells and cells whose cost never decreased). For a converged run this is the round in which the
   * cell settled, so it draws the propagation wavefront. Stamps depend on workgroup scheduling,
   * even when final costs are identical. Adds one store per improved cell; omit it in production.
   * With continuation, stamps use cumulative rounds and persist until a restart. Import this
   * output from a caller-owned buffer, like the other continuation state, so it survives submissions.
   * With repair, labels reused without a decrease also have stamp 0.
   */
  settledAt?: GraphDataView<'uint32'>;
  /**
   * Optional D8 code (ESRI power of two) of the move from a cell toward the next cell on a
   * least-cost path back to a source. 0 at cells reached as a source,
   * `GPU_COST_DISTANCE_NONE` when unreached or impassable, and `GPU_COST_DISTANCE_UNRESOLVED`
   * when an iteration budget ran out first (see that constant), so a truncated run never
   * produces a link that reads as a source or a path that looks complete.
   *
   * A tight move from a lower-cost neighbor takes precedence over a source root. Both full runs
   * and repairs use the same float32 tightness tolerance. A cell reached only across equal-cost
   * edges links to the smallest-direction neighbor whose move rounds to the same cost and whose
   * tie level is one lower. Following links always reaches a source. The tie phase runs only
   * when this view is requested.
   */
  backLinks?: GraphDataView<'uint32'>;
  /**
   * Optional band per cell: cost in `(costBreaks[i - 1], costBreaks[i]]`, `GPU_COST_DISTANCE_NONE`
   * beyond the last break or unreached, and `GPU_COST_DISTANCE_UNRESOLVED` where the cost is
   * unresolved (see `costs`).
   */
  bands?: GraphDataView<'uint32'>;
  /**
   * Optional cell count per band (composes `GPUHistogram`). Every count is
   * `GPU_COST_DISTANCE_UNRESOLVED` when the cost relaxation did not converge, since unresolved
   * cells belong to no band yet.
   */
  bandCounts?: GraphDataView<'uint32'>;
  /** Optional one-row convergence and iteration-count words. */
  status?: GPUCostDistanceStatus;
};

/**
 * Properties for {@link GPUCostDistance}.
 *
 * Compile-time: `grid` size, `cellSizeMode`, `maximumIterations`, the capacity of `sources`, the
 * friction band's format and calibration, and which optional views exist. Per-frame: the contents
 * of `friction`, `parameters` (cell size, latitude edges, `costLimit`), `sources`, `sourceCosts`,
 * `sourceCount`, `sourceMask`, `costBreaks`, and the packed `repair` views, if present.
 */
export type GPUCostDistanceProps = {
  /** Prefix for generated node and transient IDs. Defaults to `'cost-distance'`. */
  id?: string;
  /** Raster grid: its width and height size the kernels. */
  grid: GPURasterMetadata;
  /**
   * Cost per ground meter. Compile-time format and calibration; contents are per-frame. Validity,
   * nodata, scale, and offset are honored. Invalid, NaN, infinite, or negative samples are
   * impassable barriers; zero friction is allowed.
   */
  friction: GPURasterBand;
  /**
   * Optional per-frame friction calibration with at least 2 float32 values
   * `[scale, offset]`, applied after the band's own calibration: `friction = value * scale +
   * offset`. Presence is compile-time; contents are per-frame, so a slider can change the cost
   * surface without recompiling. Absent means the identity. Results that turn negative or
   * non-finite are impassable like any other invalid friction.
   */
  frictionParameters?: GraphDataView<'float32'>;
  /** Per-frame parameters with at least 8 float32 values, see {@link getGPUCostDistanceParameterValues}. */
  parameters: GraphDataView<'float32'>;
  /** Cell size interpretation. Compile-time. Defaults to `'uniform'`. */
  cellSizeMode?: GPURasterCellSizeMode;
  /**
   * Source cell indices (`row * width + column`). Capacity is the length (compile-time); contents
   * are per-frame. Out-of-range or impassable cells are ignored.
   */
  sources?: GraphDataView<'uint32'>;
  /** Optional initial cost per source row, default 0. Negative or non-finite costs are ignored. Per-frame contents. */
  sourceCosts?: GraphDataView<'float32'>;
  /** Optional one-row active source count; rows at or after it are ignored. Per-frame contents. */
  sourceCount?: GraphDataView<'uint32'>;
  /** Optional per-cell mask; a nonzero cell is a source at cost 0. Per-frame contents. */
  sourceMask?: GraphDataView<'uint32'>;
  /**
   * Number of unrolled gated relaxation iterations, 1 to `GPU_RASTER_MAXIMUM_ITERATIONS`.
   * Compile-time. Defaults to 512, or to 64 with `continuation`, where it is the budget of one
   * execution.
   */
  maximumIterations?: number;
  /**
   * Opt-in continuation across executions, see {@link GPUCostDistanceContinuation}. Each
   * execution resumes where the previous one stopped unconverged: it skips initialization and
   * seeding and runs up to `maximumIterations` more rounds, with the sweep schedule following the
   * cumulative iteration count. `output.status` reports `converged` and `iterationCount`
   * cumulatively; `output.costs` is NaN for passable cells until the execution that converges.
   * An execution after a converged one, or after the restart word was set, starts from scratch. A
   * caller that changes any input (friction, parameters, sources) must set the restart word;
   * between restarts, inputs must stay unchanged. The caller polls `converged` (a readback of its
   * choosing) and submits again until it is 1 or its own budget ends. Not supported with
   * `output.backLinks`. Absent, behavior is unchanged and every encoding
   * starts from scratch.
   */
  continuation?: GPUCostDistanceContinuation;
  /**
   * Opt-in repair after a local friction or validity edit. Supply a certifiably converged previous
   * field computed with the same grid, `cellSizeMode`, device, source inputs and cost settings. The
   * edit rectangle must contain all changes to effective friction, including calibration changes.
   * Prior costs and status must be separate from destinations. Repair reuses eligible labels and
   * runs the regular back-link and band stages on the repaired field. To carry costs and their
   * certificate across submissions, import persistent caller-owned buffers for both views.
   * The invalidation pass has its own `maximumIterations` rounds. If it exhausts them or the
   * supplied certificate or bounds preclude reuse, the cost pass starts from scratch. Reuse
   * requires positive finite cell sizes.
   * Geographic reuse requires both latitude edges within ±89.95° so horizontal steps remain
   * nonnegative in float32. Mutually exclusive with `continuation`.
   */
  repair?: GPUCostDistanceRepair;
  /**
   * Iteration index at which relaxation switches from plain tiled passes to a cycle of tiled and
   * directional tile sweeps (right, left, down, up). Compile-time. Defaults to 96. Plain tiled
   * passes move a front one 16x16 tile per iteration; a sweep pass carries it along a whole row or
   * column of tiles, so long corridors, serpentines, and spirals converge in far fewer iterations.
   * Open terrain normally converges before the switch and is unaffected. Set it to `maximumIterations`
   * or more to keep plain tiled passes only.
   */
  sweepAfterIteration?: number;
  /**
   * Number of unrolled gated tie-level iterations, 1 to `GPU_RASTER_MAXIMUM_ITERATIONS`. Compile-time.
   * Defaults to `maximumIterations`. Used only when `output.backLinks` is requested. The tie relaxation uses
   * the cost phase's schedule: plain tiled passes (one 16x16 tile of plateau per iteration), then
   * directional tile sweeps from `sweepAfterIteration` on, so long or winding zero-cost plateaus
   * converge. Iterations after convergence are skipped on the GPU. A plateau that the budget
   * cannot cover leaves `output.status.converged` at 0 and its unresolved cells at
   * `GPU_COST_DISTANCE_UNRESOLVED`.
   */
  maximumTieIterations?: number;
  /** Isochrone cost breaks, ascending. Required when `output.bands` or `output.bandCounts` is given. Per-frame contents, compile-time length. */
  costBreaks?: GraphDataView<'float32'>;
  /** Caller-owned outputs. */
  output: GPUCostDistanceOutput;
};

/**
 * Computes least-accumulated-cost distance over an 8-connected raster friction surface, with
 * optional back-links, isochrone bands, per-cell settling stamps, and a GPU convergence flag.
 *
 * The edge cost of a D8 move is the ground length of the move times the mean friction of its two
 * cells. The ground lengths are `hypot(a, d)` along a row, `hypot(b, e)` along a column and the
 * root of the sum of their squares on a diagonal, so the grid affine must have orthogonal pixel
 * axes: axis-aligned and rotated grids are accepted, a sheared one throws at construction. Relaxation is tiled min-relaxation: each 16x16 workgroup tile repeats the update in
 * workgroup memory, and a GPU-written indirect dispatch switches the remaining unrolled
 * iterations off once nothing changes, so nothing is read back. Diagonal moves are allowed
 * whenever both endpoints are passable (no corner-cutting restriction). Every encoding recomputes
 * from scratch, unless `continuation` resumes an unconverged run or `repair` reuses a converged
 * field after a local edit. Zero-friction plateau cells share their cost with the source; their back-links
 * still walk to the source (see `backLinks`).
 *
 * Non-goals: anisotropic or vertical-factor costs (slope-dependent, Tobler hiking), knight's-move
 * (16-neighbor) connectivity, corner-cutting rules, multi-tile or cross-tile seams, and an
 * allocation (nearest-source ID) output, which is an open extension.
 */
export class GPUCostDistance implements GPUCommandNodeProducer {
  /** Prefix for every node and transient ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props: GPUCostDistanceProps;
  /** Resolved compile-time iteration count. */
  readonly maximumIterations: number;
  /** Resolved compile-time tie-phase iteration count. */
  readonly maximumTieIterations: number;
  readonly estimatedCommandNodeCount: number;

  constructor(inputProps: GPUCostDistanceProps) {
    const {
      output: suppliedOutput,
      continuation,
      repair,
      ...inputs
    } = captureConstructionFields(inputProps, [
      'id',
      'grid',
      'friction',
      'frictionParameters',
      'parameters',
      'cellSizeMode',
      'sources',
      'sourceCosts',
      'sourceCount',
      'sourceMask',
      'maximumIterations',
      'continuation',
      'repair',
      'sweepAfterIteration',
      'maximumTieIterations',
      'costBreaks',
      'output'
    ]);
    const id = inputs.id ?? 'cost-distance';
    const outputFields = captureConstructionFields(suppliedOutput, [
      'costs',
      'settledAt',
      'backLinks',
      'bands',
      'bandCounts',
      'status'
    ]);
    const props: GPUCostDistanceProps = {
      ...inputs,
      grid: snapshotRasterGrid(inputs.grid),
      friction: snapshotRasterBand(inputs.friction),
      continuation: continuation && captureConstructionFields(continuation, ['state', 'values']),
      repair:
        repair &&
        captureConstructionFields(repair, ['previousCosts', 'previousConverged', 'editBounds']),
      output: {
        ...outputFields,
        status:
          outputFields.status && captureWritableStatusFields(id, outputFields.status, STATUS_FIELDS)
      }
    };
    this.id = id;
    this.props = props;
    this.maximumIterations =
      props.maximumIterations ??
      (props.continuation ? DEFAULT_CONTINUATION_MAXIMUM_ITERATIONS : DEFAULT_MAXIMUM_ITERATIONS);
    const {output} = props;
    const cellCount = validateRasterGrid(id, props.grid);
    if (props.repair) {
      validateRequirement(id, !props.continuation, 'repair requires continuation to be absent');
      validateCostDistanceRepair(id, props.repair, cellCount);
    }
    validateFiniteNumber(id, 'friction.scale', props.friction.scale ?? 1);
    validateFiniteNumber(id, 'friction.offset', props.friction.offset ?? 0);
    new GPURaster({id: `${id} friction`, metadata: props.grid, bands: [props.friction]});
    validateRasterCellSizeMode(id, props.cellSizeMode);
    validateRasterGridAxisAligned(id, props.grid, props.cellSizeMode);
    // The diagonal D8 length is sqrt(cellSizeX^2 + cellSizeY^2), which needs perpendicular axes.
    validateRasterGridOrthogonal(id, props.grid);
    validateIterationBudget(id, 'maximumIterations', this.maximumIterations);
    this.maximumTieIterations = props.maximumTieIterations ?? this.maximumIterations;
    validateIterationBudget(id, 'maximumTieIterations', this.maximumTieIterations);
    validateCapacity(
      id,
      'sweepAfterIteration',
      props.sweepAfterIteration ?? DEFAULT_SWEEP_AFTER_ITERATION,
      0,
      MAXIMUM_SWEEP_AFTER_ITERATION
    );
    this.estimatedCommandNodeCount =
      FIXED_COMMAND_NODE_ALLOWANCE +
      this.maximumIterations +
      Math.ceil(this.maximumIterations / ITERATION_GATE_INTERVAL) +
      (props.repair
        ? REPAIR_COMMAND_NODE_ALLOWANCE +
          this.maximumIterations +
          Math.ceil(this.maximumIterations / ITERATION_GATE_INTERVAL)
        : 0) +
      (output.backLinks
        ? this.maximumTieIterations + Math.ceil(this.maximumTieIterations / ITERATION_GATE_INTERVAL)
        : 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    validateRasterParameters(id, props.parameters, GPU_COST_DISTANCE_PARAMETER_LENGTH);
    for (const [name, view] of [
      ['sources', props.sources],
      ['sourceCount', props.sourceCount],
      ['sourceMask', props.sourceMask],
      ['output.backLinks', output.backLinks],
      ['output.settledAt', output.settledAt],
      ['output.bands', output.bands],
      ['output.bandCounts', output.bandCounts],
      ['output.status.converged', output.status?.converged],
      ['output.status.iterationCount', output.status?.iterationCount],
      ['output.status.iterationLimitReached', output.status?.iterationLimitReached]
    ] as const) {
      if (view) {
        validateSinglePackedView(view, ['uint32'], `${id} ${name}`);
      }
    }
    for (const [name, view] of [
      ['sourceCosts', props.sourceCosts],
      ['output.costs', output.costs],
      ['costBreaks', props.costBreaks],
      ['frictionParameters', props.frictionParameters],
      ['continuation.values', props.continuation?.values]
    ] as const) {
      if (view) {
        validateSinglePackedView(view, ['float32'], `${id} ${name}`);
      }
    }
    if (props.continuation) {
      validateSinglePackedView(props.continuation.state, ['uint32'], `${id} continuation.state`);
      if (output.backLinks) {
        throw new Error(`${id} continuation does not support output.backLinks`);
      }
      if (props.continuation.values.length !== cellCount) {
        throw new Error(`${id} continuation.values must contain one value per cell`);
      }
      if (
        props.continuation.state.length !==
        getGPURasterRelaxationContinuationStateLength(props.grid)
      ) {
        throw new Error(`${id} continuation.state has the wrong length`);
      }
      for (const [name, view] of [
        ['continuation.state', props.continuation.state],
        ['continuation.values', props.continuation.values],
        ['output.settledAt', output.settledAt]
      ] as const) {
        if (view) {
          validateRequirement(
            id,
            !view.buffer.transient,
            `${name} must use imported persistent storage with continuation`
          );
        }
      }
    }
    const frictionStorage = props.friction.storage;
    if (frictionStorage.kind === 'buffer' && frictionStorage.values.length !== cellCount) {
      throw new Error(`${id} friction must contain one value per cell`);
    }
    if (props.friction.validity && props.friction.validity.length !== cellCount) {
      throw new Error(`${id} friction validity must contain one value per cell`);
    }
    if (!props.sources && !props.sourceMask) {
      throw new Error(`${id} requires sources or sourceMask`);
    }
    if ((props.sourceCosts || props.sourceCount) && !props.sources) {
      throw new Error(`${id} sourceCosts and sourceCount require sources`);
    }
    if (props.sourceCosts && props.sourceCosts.length !== props.sources?.length) {
      throw new Error(`${id} sourceCosts length must equal sources length`);
    }
    if (props.sourceMask && props.sourceMask.length !== cellCount) {
      throw new Error(`${id} sourceMask must contain one value per cell`);
    }
    for (const [name, view] of [
      ['output.costs', output.costs],
      ['output.backLinks', output.backLinks],
      ['output.settledAt', output.settledAt],
      ['output.bands', output.bands]
    ] as const) {
      if (view && view.length !== cellCount) {
        throw new Error(`${id} ${name} must contain one value per cell`);
      }
    }
    for (const [name, view] of [
      ['sourceCount', props.sourceCount],
      ['output.status.converged', output.status?.converged],
      ['output.status.iterationCount', output.status?.iterationCount],
      ['output.status.iterationLimitReached', output.status?.iterationLimitReached]
    ] as const) {
      if (view && view.length !== 1) {
        throw new Error(`${id} ${name} must contain exactly one row`);
      }
    }
    if (props.frictionParameters && props.frictionParameters.length < 2) {
      throw new Error(`${id} frictionParameters must contain at least 2 values`);
    }
    const needsCostBreaks = Boolean(output.bands || output.bandCounts);
    if (needsCostBreaks !== Boolean(props.costBreaks)) {
      throw new Error(
        `${id} costBreaks is required exactly when output.bands or output.bandCounts is given`
      );
    }
    if (props.costBreaks && props.costBreaks.length < 1) {
      throw new Error(`${id} costBreaks must contain at least one break`);
    }
    if (output.bandCounts && output.bandCounts.length !== props.costBreaks?.length) {
      throw new Error(`${id} output.bandCounts length must equal costBreaks length`);
    }
    if (props.repair) {
      for (const [name, view] of [
        ['repair.previousCosts', props.repair.previousCosts],
        ['repair.previousConverged', props.repair.previousConverged],
        ['repair.editBounds', props.repair.editBounds]
      ] as const) {
        validateRequirement(
          id,
          getGraphViewBufferIdentity(output.costs) !== getGraphViewBufferIdentity(view),
          `${name} must use a separate buffer from output.costs`
        );
      }
    }
    validateRasterFractionalWritableViews(
      id,
      {
        ...output,
        continuationState: props.continuation?.state,
        continuationValues: props.continuation?.values
      },
      [
        ...getRasterBandViews(props.friction),
        props.parameters,
        props.sources,
        props.sourceCosts,
        props.sourceCount,
        props.sourceMask,
        props.costBreaks,
        props.frictionParameters,
        props.repair?.previousCosts,
        props.repair?.previousConverged,
        props.repair?.editBounds
      ],
      [
        {
          writes: [
            props.continuation?.values ?? output.costs,
            props.continuation?.state,
            output.settledAt
          ],
          reads: [props.parameters]
        },
        {
          writes: [props.continuation?.values ?? output.costs, props.continuation?.state],
          reads: [
            props.sources,
            props.sourceCosts,
            props.sourceCount,
            props.sourceMask,
            props.parameters
          ]
        },
        {writes: [output.costs], reads: [props.continuation?.values]},
        {writes: [output.backLinks], reads: [output.costs, props.parameters]},
        {writes: [output.bands], reads: [output.costs, props.costBreaks]},
        {writes: [output.bandCounts], reads: [output.bands]},
        {writes: [output.bandCounts], reads: [props.continuation?.state]},
        {
          writes: [
            output.status?.converged,
            output.status?.iterationCount,
            output.status?.iterationLimitReached
          ],
          reads: [props.continuation?.state]
        }
      ]
    );
  }

  /** Returns friction preparation, gated tiled relaxation, and optional output nodes. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, maximumIterations} = this;
    const {output} = props;
    const {width, height} = props.grid;
    const cellSizeMode = props.cellSizeMode ?? 'uniform';
    const repairViews = [
      props.repair?.previousCosts,
      props.repair?.previousConverged,
      props.repair?.editBounds
    ];
    validateRasterBandBelongsToGraph(id, graph, props.friction, []);
    validateGraphViewsBelongToGraph(id, graph, [
      props.parameters,
      props.frictionParameters,
      props.sources,
      props.sourceCosts,
      props.sourceCount,
      props.sourceMask,
      output.costs,
      output.backLinks,
      output.settledAt,
      props.costBreaks,
      output.bands,
      output.bandCounts,
      output.status?.converged,
      output.status?.iterationCount,
      output.status?.iterationLimitReached,
      props.continuation?.state,
      props.continuation?.values,
      ...repairViews
    ]);
    const cellCount = width * height;
    const callerViews = [
      ...getRasterBandViews(props.friction),
      props.parameters,
      props.frictionParameters,
      props.sources,
      props.sourceCosts,
      props.sourceCount,
      props.sourceMask,
      props.costBreaks,
      output.costs,
      output.backLinks,
      output.settledAt,
      output.bands,
      output.bandCounts,
      output.status?.converged,
      output.status?.iterationCount,
      output.status?.iterationLimitReached,
      props.continuation?.state,
      props.continuation?.values,
      ...repairViews
    ];
    validateGraphChunkBindingRanges(
      graph,
      id,
      Object.fromEntries(callerViews.map((view, index) => [`view.${index}`, view]))
    );
    for (const view of callerViews) {
      if (view) {
        validateRasterFractionalBindingByteLength(
          graph.device,
          id,
          view.buffer.id,
          getViewBindingRange(view).size,
          'reduce the packed raster or source capacity',
          view.buffer.byteLength
        );
      }
    }
    // Every row-proportional transient (canonical friction/validity, auxiliary, optional repair
    // markers, tie levels/masks and bands) is a scalar word per cell. The remaining planes are
    // tile stamps and the fixed gate-slot table, checked before band canonicalization.
    for (const [name, bytes] of [
      ['per-cell scratch', cellCount * 4],
      [
        'tile stamps',
        Math.ceil(width / RASTER_RELAXATION_TILE_SIZE) *
          Math.ceil(height / RASTER_RELAXATION_TILE_SIZE) *
          4
      ],
      [
        'gate slots',
        (Math.min(
          ITERATION_GATE_INTERVAL,
          Math.max(maximumIterations, output.backLinks ? this.maximumTieIterations : 0)
        ) +
          1) *
          GATE_SLOT_BYTE_STRIDE
      ]
    ] as const) {
      validateRasterFractionalBindingByteLength(
        graph.device,
        id,
        name,
        bytes,
        'reduce grid dimensions'
      );
    }
    const friction = getRasterBufferBandNodes(
      graph,
      `${id}-friction`,
      props.friction,
      props.grid,
      true
    );
    const auxiliary = createContributorTransientView(
      graph,
      OPERATION,
      id,
      `${id}-friction-auxiliary`,
      'float32',
      cellCount
    );
    const nodes: GPUCommandNode<Parameters>[] = [
      ...friction.nodes,
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-friction-prepare`,
        operation: OPERATION,
        variant: 'friction-prepare',
        bindings: [
          {
            name: 'frictionValues',
            view: (friction.band.storage as {values: GraphDataView<'float32'>}).values,
            type: 'f32',
            access: 'read'
          },
          {
            name: 'frictionValidity',
            view: friction.band.validity!,
            type: 'u32',
            access: 'read'
          },
          {
            name: 'auxiliary',
            view: auxiliary,
            type: 'f32',
            access: 'read_write'
          },
          ...(props.frictionParameters
            ? [
                {
                  name: 'frictionParameters',
                  view: props.frictionParameters,
                  type: 'f32' as const,
                  access: 'read' as const
                }
              ]
            : [])
        ],
        invocationCount: cellCount,
        declarations: /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${GET_QUIET_NAN_WGSL}`,
        body: `${
          props.frictionParameters
            ? 'let value = frictionValues[frictionValuesOffset + index] * frictionParameters[frictionParametersOffset] + frictionParameters[frictionParametersOffset + 1u];'
            : 'let value = frictionValues[frictionValuesOffset + index];'
        }
  let passable = frictionValidity[frictionValidityOffset + index] != 0u && isFiniteValue(value) && value >= 0.0;
  auxiliary[auxiliaryOffset + index] = select(getQuietNaN(), value, passable);`
      })
    ];
    const {continuation} = props;
    // A continued run keeps its progress in the caller-owned working costs; `output.costs` is
    // republished from them each execution, because the unresolved pass overwrites it with NaN.
    const working = continuation?.values ?? output.costs;
    const seedCapacity = Math.max(props.sources?.length ?? 0, props.sourceMask ? cellCount : 0);
    const relaxationProps = {
      id,
      operation: OPERATION,
      width,
      height,
      cellSizeMode,
      maximumIterations: maximumIterations,
      continuation: continuation && {
        state: continuation.state,
        // Slot 0 is the engine's tile reset; these are the initialize and seed kernels.
        restartShapes: [[cellCount], [Math.max(seedCapacity, 1)]] as const
      }
    };
    const sweepAfterIteration = props.sweepAfterIteration ?? DEFAULT_SWEEP_AFTER_ITERATION;
    const {relaxation, resetNodes} = createRasterTiledRelaxation<Parameters>(
      graph,
      relaxationProps,
      false
    );
    const initializeGate = relaxation.continuation?.getRestartGate(0, `${id}-initialize`);
    nodes.push(...resetNodes);
    if (props.repair) {
      nodes.push(
        ...createCostDistanceRepairNodes(graph, {
          id,
          operation: OPERATION,
          width,
          height,
          cellSizeMode,
          maximumIterations,
          sweepAfterIteration,
          repair: props.repair,
          costs: working,
          tileStamps: relaxation.tileStamps,
          settings: props.parameters
        })
      );
    } else {
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-initialize`,
          operation: OPERATION,
          variant: 'initialize',
          bindings: [
            {
              name: 'costs',
              view: working,
              type: 'u32',
              access: 'read_write'
            }
          ],
          invocationCount: cellCount,
          body: 'costs[costsOffset + index] = 0x7f800000u;',
          condition: initializeGate?.condition,
          extraResources: initializeGate?.extraResources
        })
      );
    }
    let hasSeedNode = false;
    if ((props.sources?.length ?? 0) > 0 || props.sourceMask) {
      nodes.push(
        this.getSeedNode(graph, auxiliary, relaxation.tileStamps, cellSizeMode, 'costs', {
          costs: working,
          gate: relaxation.continuation?.getRestartGate(1, `${id}-seed`)
        })
      );
      hasSeedNode = true;
    }
    nodes.push(
      ...createRasterTiledRelaxationNodes<Parameters>(graph, {
        ...relaxationProps,
        relaxation,
        sweepAfterIteration,
        values: working,
        settledAt: output.settledAt,
        settledAtResetGate: initializeGate,
        auxiliary,
        settings: props.parameters,
        additiveEdgeCosts: true,
        declarations: /* wgsl */ `
${EDGE_COST_WGSL}
fn getRelaxationEdgeCost(neighborAuxiliary: f32, centerAuxiliary: f32, centerRow: u32, direction: u32) -> f32 {
  return getEdgeCost(direction, centerRow, neighborAuxiliary, centerAuxiliary);
}
fn getRelaxationLimit() -> f32 { return settings[settingsOffset + 4u]; }`
      })
    );
    let tie: {levels: GraphDataView<'float32'>; masks: GraphDataView<'float32'>} | undefined;
    if (output.backLinks) {
      tie = this.getTieNodes(graph, {
        nodes,
        auxiliary,
        cellSizeMode,
        hasSeedNode,
        sweepAfterIteration,
        costState: relaxation.state
      });
    } else if (
      output.status?.converged ||
      output.status?.iterationCount ||
      output.status?.iterationLimitReached
    ) {
      nodes.push(
        createIterationFinalizeNode<Parameters>(graph, {
          id: `${id}-finalize`,
          operation: OPERATION,
          state: relaxation.state,
          converged: output.status?.converged,
          iterationCount: output.status?.iterationCount,
          iterationLimitReached: output.status?.iterationLimitReached
        })
      );
    }
    if (output.backLinks && tie) {
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-back-links`,
          operation: OPERATION,
          variant: 'back-links',
          bindings: [
            {name: 'costs', view: output.costs, type: 'f32', access: 'read'},
            {name: 'auxiliary', view: auxiliary, type: 'f32', access: 'read'},
            {
              name: 'settings',
              view: props.parameters,
              type: 'f32',
              access: 'read'
            },
            {name: 'levels', view: tie.levels, type: 'f32', access: 'read'},
            {name: 'masks', view: tie.masks, type: 'f32', access: 'read'},
            {
              name: 'costStatus',
              view: relaxation.state.status,
              type: 'u32',
              access: 'read'
            },
            {
              name: 'backLinks',
              view: output.backLinks,
              type: 'u32',
              access: 'read_write'
            }
          ],
          invocationCount: cellCount,
          declarations: `${getRasterGridWGSL({width, height, cellSizeMode})}
${EDGE_COST_WGSL}
${STRICT_PREDECESSOR_WGSL}
const UNRESOLVED: u32 = ${GPU_COST_DISTANCE_UNRESOLVED}u;`,
          body: `let centerAuxiliary = auxiliary[auxiliaryOffset + index];
  let centerCost = costs[costsOffset + index];
  var link = GRID_NONE;
  if (!isNaNValue(centerAuxiliary) && costStatus[costStatusOffset + 3u] == 0u) {
    // The cost relaxation stopped at maxIterations: any cost may still drop and an infinite
    // cost may still become finite, so no link of a passable cell is certified.
    link = UNRESOLVED;
  } else if (!isNaNValue(centerAuxiliary) && isFiniteValue(centerCost)) {
    let strictDirection = getStrictDirection(index, centerAuxiliary, centerCost);
    if (strictDirection != GRID_NONE) {
      link = getD8Code(strictDirection);
    } else {
      // Reached across equal-cost moves (or a root source): link to the smallest direction
      // one tie level lower. Level 0 without a strict link is a root (link 0). A level the tie
      // relaxation never reached, or one with no neighbor one level lower (a budget cut it
      // short), is unresolved: link 0 would claim a source.
      let level = levels[levelsOffset + index];
      if (isFiniteValue(level) && level < 0.5) {
        link = 0u;
      } else {
        link = UNRESOLVED;
        if (isFiniteValue(level)) {
          let mask = u32(masks[masksOffset + index]);
          for (var direction = 0u; direction < 8u; direction++) {
            if (((mask >> direction) & 1u) == 0u) { continue; }
            let neighbor = getD8Neighbor(index, direction);
            if (neighbor != GRID_NONE && levels[levelsOffset + neighbor] == level - 1.0) {
              link = getD8Code(direction);
              break;
            }
          }
        }
      }
    }
  }
  backLinks[backLinksOffset + index] = link;`
        })
      );
    }
    if (continuation) {
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-publish`,
          operation: OPERATION,
          variant: 'publish',
          bindings: [
            {name: 'working', view: continuation.values, type: 'u32', access: 'read'},
            {name: 'costs', view: output.costs, type: 'u32', access: 'read_write'}
          ],
          invocationCount: cellCount,
          body: 'costs[costsOffset + index] = working[workingOffset + index];'
        })
      );
    }
    nodes.push(...this.getUnresolvedCostNodes(graph, auxiliary, relaxation.state));
    if (props.costBreaks && (output.bands || output.bandCounts)) {
      const bands =
        output.bands ??
        createContributorTransientView(
          graph,
          OPERATION,
          id,
          `${id}-bands-scratch`,
          'uint32',
          cellCount
        );
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-bands`,
          operation: OPERATION,
          variant: 'bands',
          bindings: [
            {name: 'costs', view: output.costs, type: 'f32', access: 'read'},
            {
              name: 'thresholds',
              view: props.costBreaks,
              type: 'f32',
              access: 'read'
            },
            {name: 'bands', view: bands, type: 'u32', access: 'read_write'}
          ],
          invocationCount: cellCount,
          declarations: `const THRESHOLD_COUNT: u32 = ${props.costBreaks.length}u;`,
          body: `let cost = costs[costsOffset + index];
  var band = ${GPU_COST_DISTANCE_NONE}u;
  if ((bitcast<u32>(cost) & 0x7fffffffu) > 0x7f800000u) {
    // NaN: the cost relaxation did not converge, so the cell's band is not known yet.
    band = ${GPU_COST_DISTANCE_UNRESOLVED}u;
  } else if (bitcast<u32>(cost) < 0x7f800000u) {
    var passedCount = 0u;
    for (var thresholdIndex = 0u; thresholdIndex < THRESHOLD_COUNT; thresholdIndex++) {
      if (thresholds[thresholdsOffset + thresholdIndex] < cost) { passedCount++; }
    }
    if (passedCount < THRESHOLD_COUNT) { band = passedCount; }
  }
  bands[bandsOffset + index] = band;`
        })
      );
      if (output.bandCounts) {
        nodes.push(
          ...new GPUHistogram({
            id: `${id}-band-counts`,
            input: bands,
            output: output.bandCounts,
            domain: [0, props.costBreaks.length]
          }).getCommandNodes(graph)
        );
        nodes.push(
          createWGSLKernelNode<Parameters>(graph, {
            id: `${id}-band-counts-unresolved`,
            operation: OPERATION,
            variant: 'band-counts-unresolved',
            bindings: [
              {name: 'costStatus', view: relaxation.state.status, type: 'u32', access: 'read'},
              {name: 'bandCounts', view: output.bandCounts, type: 'u32', access: 'read_write'}
            ],
            invocationCount: output.bandCounts.length,
            body: `if (costStatus[costStatusOffset + 3u] == 0u) {
    bandCounts[bandCountsOffset + index] = ${GPU_COST_DISTANCE_UNRESOLVED}u;
  }`
          })
        );
      }
    }
    return nodes;
  }

  /**
   * Returns the nodes that mark every passable cost NaN when the cost relaxation stopped at
   * `maximumIterations` (library rule 9): a one-thread node arms an indirect dispatch only in that
   * case, so a converged run pays one tiny dispatch, not a pass over the grid.
   */
  private getUnresolvedCostNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>,
    auxiliary: GraphDataView<'float32'>,
    costState: IterationState<Parameters>
  ): GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {output} = props;
    const cellCount = props.grid.width * props.grid.height;
    const unresolvedState = createIterationState(graph, `${id}-unresolved`, OPERATION, cellCount, id);
    const {condition, extraResources} = getIterationCondition<Parameters>(
      unresolvedState,
      `${id}-unresolved-costs`
    );
    return [
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-unresolved-arm`,
        operation: OPERATION,
        variant: 'unresolved-arm',
        bindings: [
          {name: 'costStatus', view: costState.status, type: 'u32', access: 'read'},
          unresolvedState.gate.binding
        ],
        invocationCount: 1,
        body: `let converged = costStatus[costStatusOffset + 3u] != 0u;
  ${unresolvedState.gate.armWGSL}
  if (converged) { ${unresolvedState.gate.disarmWGSL} }`
      }),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-unresolved-costs`,
        operation: OPERATION,
        variant: 'unresolved-costs',
        bindings: [
          {name: 'auxiliary', view: auxiliary, type: 'f32', access: 'read'},
          {name: 'costs', view: output.costs, type: 'u32', access: 'read_write'}
        ],
        invocationCount: unresolvedState.invocationCount,
        workgroupSize: ITERATION_GATE_WORKGROUP_SIZE,
        // Passable cells have a non-NaN auxiliary friction; the quiet NaN is written as bits.
        body: `if ((bitcast<u32>(auxiliary[auxiliaryOffset + index]) & 0x7fffffffu) <= 0x7f800000u) {
    costs[costsOffset + index] = 0x7fc00000u;
  }`,
        condition,
        extraResources
      })
    ];
  }

  /**
   * Appends the tie-level phase, the combined finalize node, and returns the tie views read by the
   * back-link kernel.
   *
   * `tie-prepare` writes the equal-cost neighbor masks and assigns level 0 to strict entries.
   * `tie-roots` assigns level 0 to seeds whose cost survived. Tiled relaxation propagates
   * `level + 1` across masked edges. `finalize` reports `converged` when both phases settle.
   */
  private getTieNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>,
    context: {
      nodes: GPUCommandNode<Parameters>[];
      auxiliary: GraphDataView<'float32'>;
      cellSizeMode: GPURasterCellSizeMode;
      hasSeedNode: boolean;
      sweepAfterIteration: number;
      costState: IterationState<Parameters>;
    }
  ): {levels: GraphDataView<'float32'>; masks: GraphDataView<'float32'>} {
    const {id, props, maximumTieIterations} = this;
    const {output} = props;
    const {width, height} = props.grid;
    const {nodes, auxiliary, cellSizeMode} = context;
    const cellCount = width * height;
    const levels = createContributorTransientView(
      graph,
      OPERATION,
      id,
      `${id}-tie-levels`,
      'float32',
      cellCount
    );
    const masks = createContributorTransientView(
      graph,
      OPERATION,
      id,
      `${id}-tie-masks`,
      'float32',
      cellCount
    );
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-tie-prepare`,
        operation: OPERATION,
        variant: 'tie-prepare',
        bindings: [
          {name: 'costs', view: output.costs, type: 'f32', access: 'read'},
          {name: 'auxiliary', view: auxiliary, type: 'f32', access: 'read'},
          {
            name: 'settings',
            view: props.parameters,
            type: 'f32',
            access: 'read'
          },
          {name: 'levels', view: levels, type: 'u32', access: 'read_write'},
          {name: 'masks', view: masks, type: 'f32', access: 'read_write'}
        ],
        invocationCount: cellCount,
        declarations: `${getRasterGridWGSL({width, height, cellSizeMode})}
${EDGE_COST_WGSL}
${STRICT_PREDECESSOR_WGSL}`,
        body: `let centerAuxiliary = auxiliary[auxiliaryOffset + index];
  let centerCost = costs[costsOffset + index];
  var level = 0x7f800000u;
  var mask = 0u;
  var maskValue = getQuietNaN();
  if (!isNaNValue(centerAuxiliary) && isFiniteValue(centerCost)) {
    if (getStrictDirection(index, centerAuxiliary, centerCost) != GRID_NONE) { level = 0u; }
    let centerRow = index / GRID_WIDTH;
    for (var direction = 0u; direction < 8u; direction++) {
      let neighbor = getD8Neighbor(index, direction);
      if (neighbor == GRID_NONE) { continue; }
      let neighborAuxiliary = auxiliary[auxiliaryOffset + neighbor];
      let neighborCost = costs[costsOffset + neighbor];
      if (isNaNValue(neighborAuxiliary) || !(neighborCost == centerCost)) { continue; }
      // A tight tie edge leaves the f32 sum exactly at the neighbor cost.
      if (neighborCost + getEdgeCost(direction, centerRow, neighborAuxiliary, centerAuxiliary) <= centerCost) {
        mask |= 1u << direction;
      }
    }
    maskValue = f32(mask);
  }
  levels[levelsOffset + index] = level;
  masks[masksOffset + index] = maskValue;`
      })
    );
    if (context.hasSeedNode) {
      nodes.push(this.getSeedNode(graph, auxiliary, levels, cellSizeMode, 'roots'));
    }
    const tieProps = {
      id: `${id}-tie`,
      operation: OPERATION,
      width,
      height,
      cellSizeMode,
      maximumIterations: maximumTieIterations
    };
    const {relaxation: tieRelaxation, resetNodes} = createRasterTiledRelaxation<Parameters>(
      graph,
      tieProps,
      true
    );
    nodes.push(
      ...resetNodes,
      ...createRasterTiledRelaxationNodes<Parameters>(graph, {
        ...tieProps,
        relaxation: tieRelaxation,
        sweepAfterIteration: context.sweepAfterIteration,
        values: levels,
        auxiliary: masks,
        settings: props.parameters,
        additiveEdgeCosts: true,
        declarations: /* wgsl */ `
fn getRelaxationEdgeCost(neighborAuxiliary: f32, centerAuxiliary: f32, centerRow: u32, direction: u32) -> f32 {
  if (((u32(centerAuxiliary) >> direction) & 1u) == 0u) { return getInfinity(); }
  return 1.0;
}
fn getRelaxationLimit() -> f32 { return getInfinity(); }`
      })
    );
    const bindings: WGSLKernelBinding[] = [
      {
        name: 'costStatus',
        view: context.costState.status,
        type: 'u32',
        access: 'read'
      },
      {
        name: 'tieStatus',
        view: tieRelaxation.state.status,
        type: 'u32',
        access: 'read'
      }
    ];
    if (output.status?.converged) {
      bindings.push({
        name: 'converged',
        view: output.status?.converged,
        type: 'u32',
        access: 'read_write'
      });
    }
    if (output.status?.iterationCount) {
      bindings.push({
        name: 'iterationCount',
        view: output.status?.iterationCount,
        type: 'u32',
        access: 'read_write'
      });
    }
    if (output.status?.iterationLimitReached) {
      bindings.push({
        name: 'iterationLimitReached',
        view: output.status.iterationLimitReached,
        type: 'u32',
        access: 'read_write'
      });
    }
    if (
      output.status?.converged ||
      output.status?.iterationCount ||
      output.status?.iterationLimitReached
    ) {
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-finalize`,
          operation: OPERATION,
          variant: 'tie-finalize',
          bindings,
          invocationCount: 1,
          body: `${output.status?.converged ? 'converged[convergedOffset] = costStatus[costStatusOffset + 3u] & tieStatus[tieStatusOffset + 3u];' : ''}
  ${output.status?.iterationCount ? 'iterationCount[iterationCountOffset] = costStatus[costStatusOffset + 2u];' : ''}
  ${output.status?.iterationLimitReached ? 'iterationLimitReached[iterationLimitReachedOffset] = 1u - (costStatus[costStatusOffset + 3u] & tieStatus[tieStatusOffset + 3u]);' : ''}`
        })
      );
    }
    return {levels, masks};
  }

  /**
   * Builds the seed kernel. In `'costs'` mode it writes initial source costs and marks their tiles.
   * In `'roots'` mode it assigns tie level 0 to every seed whose cost survived relaxation.
   */
  private getSeedNode<Parameters>(
    graph: GPUCommandGraph<Parameters>,
    auxiliary: GraphDataView<'float32'>,
    target: GraphDataView<'uint32'> | GraphDataView<'float32'>,
    cellSizeMode: GPURasterCellSizeMode,
    mode: 'costs' | 'roots' = 'costs',
    options: {
      /** Cost values the seed kernel writes; defaults to `output.costs`. */
      costs?: GraphDataView<'float32'>;
      /** Restart gate: seed only when a continued execution starts from scratch. */
      gate?: {
        condition: GPUCommandGraphNodeCondition<Parameters>;
        extraResources: GraphBufferUse[];
      };
    } = {}
  ): GPUCommandNode<Parameters> {
    const {id, props} = this;
    const {output} = props;
    const {width, height} = props.grid;
    const sourceCapacity = props.sources?.length ?? 0;
    const cellCount = width * height;
    const bindings: WGSLKernelBinding[] = [
      {name: 'auxiliary', view: auxiliary, type: 'f32', access: 'read'},
      {name: 'settings', view: props.parameters, type: 'f32', access: 'read'}
    ];
    if (props.sources) {
      bindings.push({
        name: 'sources',
        view: props.sources,
        type: 'u32',
        access: 'read'
      });
    }
    if (props.sourceCosts) {
      bindings.push({
        name: 'sourceCosts',
        view: props.sourceCosts,
        type: 'f32',
        access: 'read'
      });
    }
    if (props.sourceCount) {
      bindings.push({
        name: 'sourceCount',
        view: props.sourceCount,
        type: 'u32',
        access: 'read'
      });
    }
    if (props.sourceMask) {
      bindings.push({
        name: 'sourceMask',
        view: props.sourceMask,
        type: 'u32',
        access: 'read'
      });
    }
    bindings.push(
      {
        name: 'costBits',
        view: options.costs ?? output.costs,
        type: 'atomic<u32>',
        access: 'read_write'
      },
      mode === 'costs'
        ? {
            name: 'tileStamps',
            view: target as GraphDataView<'uint32'>,
            type: 'atomic<u32>',
            access: 'read_write'
          }
        : {
            name: 'levelBits',
            view: target as GraphDataView<'float32'>,
            type: 'atomic<u32>',
            access: 'read_write'
          }
    );
    return createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-${mode === 'costs' ? 'seed' : 'tie-roots'}`,
      operation: OPERATION,
      variant: mode === 'costs' ? 'seed' : 'tie-roots',
      bindings,
      invocationCount: Math.max(sourceCapacity, props.sourceMask ? cellCount : 0),
      declarations: `${getRasterGridWGSL({width, height, cellSizeMode})}
${mode === 'costs' ? getRasterRelaxationTileWGSL(width) : ''}
const CELL_COUNT: u32 = ${cellCount}u;
const SOURCE_CAPACITY: u32 = ${sourceCapacity}u;

fn seedCell(cell: u32, cost: f32) {
  if (cell >= CELL_COUNT) { return; }
  if (!(cost >= 0.0) || cost > settings[settingsOffset + 4u]) { return; }
  let friction = auxiliary[auxiliaryOffset + cell];
  // Compare bits: NaN comparisons may be folded away by shader compilers.
  if ((bitcast<u32>(friction) & 0x7fffffffu) > 0x7f800000u) { return; }
  // Fold -0.0 so the u32 bit order of non-negative floats matches numeric order.
  let bits = select(bitcast<u32>(cost), 0u, cost == 0.0);
  if (bits >= 0x7f800000u) { return; }
${
  mode === 'costs'
    ? `${props.repair ? 'if (atomicMin(&costBits[costBitsOffset + cell], bits) <= bits) { return; }' : 'atomicMin(&costBits[costBitsOffset + cell], bits);'}
  atomicMax(&tileStamps[tileStampsOffset + getRelaxationTile(cell)], 1u);`
    : `if (atomicLoad(&costBits[costBitsOffset + cell]) == bits) {
    atomicStore(&levelBits[levelBitsOffset + cell], 0u);
  }`
}
}`,
      body: `${
        props.sources
          ? `if (index < SOURCE_CAPACITY${props.sourceCount ? ' && index < sourceCount[sourceCountOffset]' : ''}) {
    seedCell(sources[sourcesOffset + index], ${props.sourceCosts ? 'sourceCosts[sourceCostsOffset + index]' : '0.0'});
  }`
          : ''
      }
  ${props.sourceMask ? 'if (index < CELL_COUNT && sourceMask[sourceMaskOffset + index] != 0u) { seedCell(index, 0.0); }' : ''}`,
      condition: options.gate?.condition,
      extraResources: options.gate?.extraResources
    });
  }
}

/** Shared edge cost: ground distance of the move times the mean friction of both cells. */
const EDGE_COST_WGSL = /* wgsl */ `
fn getEdgeCost(direction: u32, centerRow: u32, neighborFriction: f32, centerFriction: f32) -> f32 {
  return getD8Distance(direction, centerRow) * (0.5 * (neighborFriction + centerFriction));
}`;

/**
 * Returns the direction of the strictly cheaper tight neighbor with the smallest candidate cost (the
 * smallest direction on exact ties), or GRID_NONE when no strictly cheaper neighbor is tight. Shared
 * by the tie preparation and back-link kernels so that both agree on which cells link strictly.
 *
 * Tight means the recomputed move cost is within 4 ulp of the cell cost. The relaxation stored
 * `fl(neighborCost + fl(edge))`; a compiler that contracts the recomputation into
 * `fma(distance, meanFriction, neighborCost)` differs from it by at most the product rounding
 * (0.5 ulp of the edge, which is at most the cost) plus both sum roundings, 1.5 ulp in all. A wider
 * relative slack (formerly 1e-5) let a cell reached across a zero-cost edge link to a strictly
 * cheaper neighbor whose move costs more, off the least-cost path.
 */
const STRICT_PREDECESSOR_WGSL = /* wgsl */ `
fn getStrictDirection(index: u32, centerAuxiliary: f32, centerCost: f32) -> u32 {
  var bestCandidate = getInfinity();
  var bestDirection = GRID_NONE;
  let centerRow = index / GRID_WIDTH;
  for (var direction = 0u; direction < 8u; direction++) {
    let neighbor = getD8Neighbor(index, direction);
    if (neighbor == GRID_NONE) { continue; }
    let neighborAuxiliary = auxiliary[auxiliaryOffset + neighbor];
    let neighborCost = costs[costsOffset + neighbor];
    if (isNaNValue(neighborAuxiliary) || !(neighborCost < centerCost)) { continue; }
    let candidate = neighborCost + getEdgeCost(direction, centerRow, neighborAuxiliary, centerAuxiliary);
    if (candidate < bestCandidate) {
      bestCandidate = candidate;
      bestDirection = direction;
    }
  }
  // 4 ulp of f32 (2^-21) relative: see the derivation in the TSDoc of STRICT_PREDECESSOR_WGSL.
  if (bestDirection != GRID_NONE && bestCandidate <= centerCost * (1.0 + 4.76837158e-7)) { return bestDirection; }
  return GRID_NONE;
}`;
