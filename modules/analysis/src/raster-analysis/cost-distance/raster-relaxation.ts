// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNodeCondition,
  GPUCommandNode,
  GraphBufferUse,
  GraphDataView
} from '@luma.gl/graph/gpu-core';
import type {GPURasterCellSizeMode} from '../../analysis-core/contracts/raster-grid';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {validateSinglePackedView} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createGatedLoopNodes,
  createIterationResetNode,
  createIterationState,
  ITERATION_GATE_INTERVAL,
  ITERATION_GATE_WORKGROUP_SIZE,
  MAXIMUM_GATED_ITERATIONS,
  type IterationState
} from '../../analysis-core/kernels/iteration-gate/index';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {getRasterGridWGSL} from './raster-grid-utils';

/** Largest accepted compile-time iteration count for GPU-gated raster iterations. */
export const GPU_RASTER_MAXIMUM_ITERATIONS = MAXIMUM_GATED_ITERATIONS;

/** Edge length of one square relaxation tile; one 256-invocation workgroup owns one tile. @internal */
export const RASTER_RELAXATION_TILE_SIZE = 16;

// Grid-implicit relaxation, not GPUGraphAlgorithmsSingleSourceShortestPath: that needs explicit CSR (8N edges) and has no anisotropic cell-size, tie or tile-wise rules.

/** Element offset of the tile stamps inside a continuation state: 256 bytes, the binding alignment. */
const CONTINUATION_STAMP_OFFSET = 64;

/** State word holding the iteration count at which the current execution stops. */
const CONTINUATION_LIMIT_WORD = 4;

/**
 * Index of the restart word inside a continuation state. A caller sets it to a nonzero value
 * before an execution that must start from scratch (inputs changed); the GPU clears it when the
 * execution has consumed it.
 */
export const GPU_RASTER_RELAXATION_RESTART_WORD = 5;

/**
 * Returns the word count of the caller-owned state that lets a tiled relaxation of a `grid`-sized
 * raster continue across executions: `[changed, enabled, iterationCount, converged, limit,
 * restart]` padded to 256 bytes, then one stamp per 16x16 tile. A zero-filled state means "no
 * previous execution", so the first execution starts from scratch.
 */
export function getGPURasterRelaxationContinuationStateLength(grid: {
  width: number;
  height: number;
}): number {
  const tileCount =
    Math.ceil(grid.width / RASTER_RELAXATION_TILE_SIZE) *
    Math.ceil(grid.height / RASTER_RELAXATION_TILE_SIZE);
  return CONTINUATION_STAMP_OFFSET + tileCount;
}

/**
 * Continuation of a tiled relaxation across executions, see {@link RasterTiledRelaxationProps}.
 *
 * @internal
 */
export type RasterTiledRelaxationContinuation = {
  /**
   * Caller-owned state of {@link getGPURasterRelaxationContinuationStateLength} words. It must
   * outlive an execution (an imported buffer, never a graph transient, which the lifetime planner
   * may alias).
   */
  state: GraphDataView<'uint32'>;
  /** Keep a completed stage frozen until an explicit restart (dependent multi-stage consumers). */
  retainConverged?: boolean;
  /** Optional preceding relaxation state; run only after its converged word is set. */
  prerequisite?: GraphDataView<'uint32'>;

  /**
   * `[invocationCount, workgroupSize?]` of the consumer kernels that must run only on a restart
   * (value initialization, seeding). Shape `i` is gated by `getRestartGate(i, ...)`.
   */
  restartShapes?: readonly (readonly [invocationCount: number, workgroupSize?: number])[];
};

/** Graph-owned state of one tiled min-relaxation. @internal */
export type RasterTiledRelaxation<Parameters> = {
  /** Gated-loop state; the gated kernel runs one workgroup per tile. */
  state: IterationState<Parameters>;
  /**
   * Per-tile activity stamps. A tile is processed in iteration `i` when it or one of its eight
   * neighbor tiles holds a stamp `>= i + 1`. Seeds mark a tile with `atomicMax(&stamp, 1u)`.
   */
  tileStamps: GraphDataView<'uint32'>;
  /** Tiles per row. */
  tilesX: number;
  /** Tile count. */
  tileCount: number;
  /** Present for a continued relaxation. */
  continuation?: {
    /**
     * Returns the indirect condition and resource use that run a consumer kernel only when this
     * execution restarts (shape `shapeIndex` of `restartShapes`, named `nodeId`'s gate).
     */
    getRestartGate: (
      shapeIndex: number,
      nodeId: string
    ) => {condition: GPUCommandGraphNodeCondition<Parameters>; extraResources: GraphBufferUse[]};
  };
};

/** Properties for {@link createRasterTiledRelaxation}. @internal */
export type RasterTiledRelaxationProps = {
  /** Prefix for relaxation node and transient IDs. */
  id: string;
  /** Operation name for workload estimates. */
  operation: string;
  width: number;
  height: number;
  cellSizeMode: GPURasterCellSizeMode;
  /**
   * Unrolled iterations per execution. With `continuation` this is a budget per submission and
   * the iteration count accumulates across executions.
   */
  maximumIterations: number;
  /**
   * Opt-in continuation. An execution then resumes the previous one (no reset, no consumer
   * initialization) when the state says that one stopped unconverged and its restart word is 0,
   * and otherwise restarts from scratch. The working values must be caller-owned too: they carry
   * the progress. Callers that change any input must set the restart word. The schedule (plain
   * tiled passes, then sweeps from `sweepAfterIteration`) follows the cumulative iteration count,
   * preserving the pass sequence. In-place halo visibility can change the trajectory and round
   * count between executions; the converged fixed point remains the same.
   */
  continuation?: RasterTiledRelaxationContinuation;
};

/**
 * Creates the state for a tiled min-relaxation and returns it with its reset nodes.
 *
 * Schedule order: `resetNodes`, then the contributor's own value initialization and seed nodes (which
 * may mark tiles), then {@link createRasterTiledRelaxationNodes}, then an optional
 * `createIterationFinalizeNode`.
 *
 * @param activateAllTiles When true every tile starts active; otherwise only seeded tiles.
 * @internal
 */
export function createRasterTiledRelaxation<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: RasterTiledRelaxationProps,
  activateAllTiles: boolean
): {relaxation: RasterTiledRelaxation<Parameters>; resetNodes: GPUCommandNode<Parameters>[]} {
  const tilesX = Math.ceil(props.width / RASTER_RELAXATION_TILE_SIZE);
  const tilesY = Math.ceil(props.height / RASTER_RELAXATION_TILE_SIZE);
  const tileCount = tilesX * tilesY;
  const {continuation} = props;
  if (continuation) {
    return createContinuedRelaxation(graph, props, continuation, activateAllTiles);
  }
  const state = createIterationState(
    graph,
    `${props.id}-relax`,
    props.operation,
    tileCount * ITERATION_GATE_WORKGROUP_SIZE,
    props.id
  );
  const tileStamps = createContributorTransientView(
    graph,
    props.operation,
    props.id,
    `${props.id}-tile-stamps`,
    'uint32',
    tileCount
  );
  const resetNodes = [
    createIterationResetNode<Parameters>(graph, {
      id: `${props.id}-relax-reset`,
      operation: props.operation,
      state
    }),
    createWGSLKernelNode<Parameters>(graph, {
      id: `${props.id}-tile-reset`,
      operation: props.operation,
      variant: 'tile-reset',
      bindings: [{name: 'tileStamps', view: tileStamps, type: 'u32', access: 'read_write'}],
      invocationCount: tileCount,
      body: `tileStamps[tileStampsOffset + index] = ${activateAllTiles ? 1 : 0}u;`
    })
  ];
  return {relaxation: {state, tileStamps, tilesX, tileCount}, resetNodes};
}

/** WGSL that decides whether this execution resumes; shared by the nodes that read the decision. */
const CONTINUATION_RESUME_WGSL = `// Resume only a previous execution that stopped unconverged, unless the caller asked to restart.
  let canResume = state[stateOffset + ${GPU_RASTER_RELAXATION_RESTART_WORD}u] == 0u &&
    state[stateOffset + 3u] == 0u && state[stateOffset + 2u] > 0u;`;

function createContinuedRelaxation<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: RasterTiledRelaxationProps,
  continuation: RasterTiledRelaxationContinuation,
  activateAllTiles: boolean
): {relaxation: RasterTiledRelaxation<Parameters>; resetNodes: GPUCommandNode<Parameters>[]} {
  const tilesX = Math.ceil(props.width / RASTER_RELAXATION_TILE_SIZE);
  const tilesY = Math.ceil(props.height / RASTER_RELAXATION_TILE_SIZE);
  const tileCount = tilesX * tilesY;
  const {state: stateView} = continuation;
  if (stateView.length !== getGPURasterRelaxationContinuationStateLength(props)) {
    throw new Error(`${props.operation} "${props.id}": continuation state has the wrong length`);
  }
  const state = createIterationState(
    graph,
    `${props.id}-relax`,
    props.operation,
    tileCount * ITERATION_GATE_WORKGROUP_SIZE,
    props.id,
    {status: stateView, limitWord: CONTINUATION_LIMIT_WORD}
  );
  // A sub-view of the caller's state; the relaxation kernels address it through `status`.
  const tileStamps = graph.createDataView(stateView.buffer, {
    format: 'uint32',
    length: tileCount,
    byteOffset: stateView.byteOffset + CONTINUATION_STAMP_OFFSET * 4
  });
  const restartGate = createWGSLDispatchGate(graph, {
    id: `${props.id}-restart`,
    operation: props.operation,
    shapes: [[tileCount], ...(continuation.restartShapes ?? [])]
  });
  const getRestartGate = (shapeIndex: number, nodeId: string) => {
    const {condition, extraResources} = restartGate.getGate(shapeIndex + 1);
    return {condition: {...condition, id: `${nodeId}-gate`}, extraResources};
  };
  const tileReset = getRestartGate(-1, `${props.id}-tile-reset`);
  const prerequisiteBindings: WGSLKernelBinding[] = continuation.prerequisite
    ? [{name: 'prerequisite', view: continuation.prerequisite, type: 'u32', access: 'read'}]
    : [];
  const skipWGSL = `let skipStage = ${continuation.prerequisite ? 'prerequisite[prerequisiteOffset + 3u] == 0u || ' : ''}${continuation.retainConverged ? `(state[stateOffset + 3u] != 0u && state[stateOffset + ${GPU_RASTER_RELAXATION_RESTART_WORD}u] == 0u)` : 'false'};`;
  const resetNodes = [
    createWGSLKernelNode<Parameters>(graph, {
      id: `${props.id}-restart-gate`,
      operation: props.operation,
      variant: 'continuation-gate',
      bindings: [
        ...prerequisiteBindings,
        {name: 'state', view: stateView, type: 'u32', access: 'read'},
        restartGate.binding
      ],
      invocationCount: 1,
      body: `${CONTINUATION_RESUME_WGSL}
  ${skipWGSL}
  if (canResume || skipStage) {
    ${restartGate.disarmWGSL}
  } else {
    ${restartGate.armWGSL}
  }`
    }),
    createWGSLKernelNode<Parameters>(graph, {
      id: `${props.id}-relax-reset`,
      operation: props.operation,
      variant: 'continuation-arm',
      bindings: [
        ...prerequisiteBindings,
        {name: 'state', view: stateView, type: 'u32', access: 'read_write'},
        state.gate.binding
      ],
      invocationCount: 1,
      body: `${CONTINUATION_RESUME_WGSL}
  ${skipWGSL}
  if (skipStage) { ${state.gate.disarmWGSL} return; }
  state[stateOffset + ${GPU_RASTER_RELAXATION_RESTART_WORD}u] = 0u;
  state[stateOffset + 0u] = 0u;
  state[stateOffset + 1u] = 1u;
  state[stateOffset + 3u] = 0u;
  if (!canResume) { state[stateOffset + 2u] = 0u; }
  state[stateOffset + ${CONTINUATION_LIMIT_WORD}u] = state[stateOffset + 2u] + ${props.maximumIterations}u;
  ${state.gate.armWGSL}`
    }),
    createWGSLKernelNode<Parameters>(graph, {
      id: `${props.id}-tile-reset`,
      operation: props.operation,
      variant: 'tile-reset',
      bindings: [{name: 'tileStamps', view: tileStamps, type: 'u32', access: 'read_write'}],
      invocationCount: tileCount,
      body: `tileStamps[tileStampsOffset + index] = ${activateAllTiles ? 1 : 0}u;`,
      condition: tileReset.condition,
      extraResources: tileReset.extraResources
    })
  ];
  return {
    relaxation: {state, tileStamps, tilesX, tileCount, continuation: {getRestartGate}},
    resetNodes
  };
}

/** Returns WGSL `getRelaxationTile(cell) -> u32` for seed kernels that mark tiles. @internal */
export function getRasterRelaxationTileWGSL(width: number): string {
  const tilesX = Math.ceil(width / RASTER_RELAXATION_TILE_SIZE);
  return /* wgsl */ `
fn getRelaxationTile(cell: u32) -> u32 {
  return (cell / ${width}u / ${RASTER_RELAXATION_TILE_SIZE}u) * ${tilesX}u +
    (cell % ${width}u) / ${RASTER_RELAXATION_TILE_SIZE}u;
}`;
}

/**
 * Returns `maximumIterations` pairs of GPU-gated tiled relaxation and gate nodes.
 *
 * Each relaxation computes, for every valid cell `c` of an active tile,
 * `value[c] = min(value[c], min over valid D8 neighbors n of getRelaxationCandidate(...))`.
 * A workgroup loads its 16x16 tile plus a one-cell halo of `values` and `auxiliary` into
 * workgroup memory and repeats the update up to `innerIterations` times with barriers, so a
 * global iteration propagates across a whole tile. Only the owning workgroup writes a cell, but
 * another workgroup can observe those writes in its halo during the same round. The completed
 * fixed point is deterministic; trajectories, last-decrease stamps, round counts and whether a
 * fixed budget suffices can depend on scheduling. Values may be any finite or infinite float
 * (no unsigned bit-order trick). A cell or neighbor whose
 * auxiliary value is NaN is excluded.
 *
 * Unless `additiveEdgeCosts` is set, `declarations` must define
 * `fn getRelaxationCandidate(neighborValue: f32, neighborAuxiliary: f32, centerAuxiliary: f32, centerRow: u32, direction: u32) -> f32`
 * and may use the {@link getRasterGridWGSL} helpers and the `settings` binding.
 *
 * @internal
 */
export function createRasterTiledRelaxationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: RasterTiledRelaxationProps & {
    relaxation: RasterTiledRelaxation<Parameters>;
    /** Working values, bound as `atomic<u32>` float bits and updated in place. */
    values: GraphDataView<'float32'>;
    /** Per-cell 1-based cumulative round of the last decrease, or 0; retained on resume. */
    settledAt?: GraphDataView<'uint32'>;
    /** Optional per-cell restart dispatch, shared with the consumer's initialization gate. */
    settledAtResetGate?: {
      condition: GPUCommandGraphNodeCondition<Parameters>;
      extraResources: GraphBufferUse[];
    };
    /** Per-cell auxiliary input such as friction or elevation; NaN excludes a cell. */
    auxiliary: GraphDataView<'float32'>;
    /** Settings starting with the shared grid prefix. */
    settings: GraphDataView<'float32'>;
    /** Contributor WGSL defining `getRelaxationCandidate`. */
    declarations: string;
    /** In-tile repetitions per global iteration. Defaults to `2 * RASTER_RELAXATION_TILE_SIZE`. */
    innerIterations?: number;
    /**
     * Enables directional tile sweeps after this many plain tiled iterations. From then on the
     * unrolled iterations cycle through tiled, right, left, down, and up passes. A sweep pass runs
     * one workgroup per tile row (or column) that walks its tiles in order, so a front travels along
     * a whole row or column of tiles in one pass instead of one tile. That removes the
     * one-tile-per-iteration limit on long corridors and spirals, while open terrain (which
     * converges in the plain phase) pays nothing. Undefined disables sweeps.
     */
    sweepAfterIteration?: number;
    /** Iterations that share one gate node. Defaults to {@link ITERATION_GATE_INTERVAL}. */
    gateInterval?: number;
    /**
     * Opts into the additive-edge contract: `declarations` define
     * `fn getRelaxationEdgeCost(neighborAuxiliary: f32, centerAuxiliary: f32, centerRow: u32, direction: u32) -> f32`
     * and `fn getRelaxationLimit() -> f32` instead of `getRelaxationCandidate`. The candidate of a
     * neighbor is then `neighborValue + edgeCost`, ignored when it exceeds the limit. Edge costs do
     * not depend on the evolving values, so each invocation evaluates its eight edge costs once per
     * tile visit instead of once per inner iteration (they can involve global settings reads,
     * `cos`, `cosh` and `sqrt`). The result is bit-identical to the equivalent
     * `getRelaxationCandidate`.
     */
    additiveEdgeCosts?: boolean;
  }
): GPUCommandNode<Parameters>[] {
  const {relaxation} = props;
  const {state} = relaxation;
  if (props.settledAt) {
    validateSinglePackedView(props.settledAt, ['uint32'], `${props.id} settledAt`);
    if (props.settledAt.length !== props.width * props.height) {
      throw new Error(`${props.id} settledAt must contain one value per cell`);
    }
  }
  const tileSize = RASTER_RELAXATION_TILE_SIZE;
  const haloSize = tileSize + 2;
  const tilesX = relaxation.tilesX;
  const innerIterations = props.innerIterations ?? 2 * tileSize;
  const additiveEdgeCosts = props.additiveEdgeCosts ?? false;
  const continued = Boolean(relaxation.continuation);
  // A continued relaxation addresses the stamps through the one binding of the caller's state.
  const getStampWGSL = (index: string) =>
    continued
      ? `status[statusOffset + ${CONTINUATION_STAMP_OFFSET}u + ${index}]`
      : `tileStamps[tileStampsOffset + ${index}]`;
  const declarations = `${getRasterGridWGSL(props)}
const TILE_SIZE: u32 = ${tileSize}u;
const HALO_SIZE: u32 = ${haloSize}u;
const HALO_CELL_COUNT: u32 = ${haloSize * haloSize}u;
const TILES_X: u32 = ${tilesX}u;
const TILES_Y: u32 = ${Math.ceil(props.height / tileSize)}u;
const TILE_COUNT: u32 = ${relaxation.tileCount}u;
const INNER_ITERATIONS: u32 = ${innerIterations}u;
var<workgroup> haloValues: array<f32, ${haloSize * haloSize}>;
var<workgroup> haloAuxiliary: array<f32, ${haloSize * haloSize}>;
var<workgroup> tileActive: u32;
var<workgroup> tileChanged: u32;
var<workgroup> tileChangedAtomic: atomic<u32>;
${continued ? 'var<workgroup> roundPhase: u32;' : ''}
${props.declarations}`;
  const relaxTileFunction = /* wgsl */ `
fn relaxTile(tileIndex: u32, localInvocationIndex: u32) {
  let tileColumn = tileIndex % TILES_X;
  let tileRow = tileIndex / TILES_X;
  // The gate adds each group's executed iterations to status[2]; roundSlot is this round's place in the group.
  let roundSlotValue = roundSlot[roundSlotOffset];
  let iteration = atomicLoad(&status[statusOffset + 2u]) + roundSlotValue;
  if (localInvocationIndex == 0u) {
    var anyActive = 0u;
    for (var rowDelta = -1; rowDelta <= 1; rowDelta++) {
      for (var columnDelta = -1; columnDelta <= 1; columnDelta++) {
        let neighborColumn = i32(tileColumn) + columnDelta;
        let neighborRow = i32(tileRow) + rowDelta;
        if (neighborColumn < 0 || neighborRow < 0 || neighborColumn >= i32(TILES_X) || neighborRow >= i32(TILES_Y)) {
          continue;
        }
        let neighborTile = u32(neighborRow) * TILES_X + u32(neighborColumn);
        if (atomicLoad(&${getStampWGSL('neighborTile')}) >= iteration + 1u) {
          anyActive = 1u;
        }
      }
    }
    tileActive = anyActive;
    atomicStore(&tileChangedAtomic, 0u);
  }
  if (workgroupUniformLoad(&tileActive) == 0u) { return; }

  let originColumn = i32(tileColumn * TILE_SIZE) - 1;
  let originRow = i32(tileRow * TILE_SIZE) - 1;
  for (var haloIndex = localInvocationIndex; haloIndex < HALO_CELL_COUNT; haloIndex += ${ITERATION_GATE_WORKGROUP_SIZE}u) {
    let column = originColumn + i32(haloIndex % HALO_SIZE);
    let row = originRow + i32(haloIndex / HALO_SIZE);
    var haloValue = getInfinity();
    var haloAux = getQuietNaN();
    if (column >= 0 && row >= 0 && column < i32(GRID_WIDTH) && row < i32(GRID_HEIGHT)) {
      let cell = u32(row) * GRID_WIDTH + u32(column);
      haloValue = bitcast<f32>(atomicLoad(&values[valuesOffset + cell]));
      haloAux = auxiliary[auxiliaryOffset + cell];
    }
    haloValues[haloIndex] = haloValue;
    haloAuxiliary[haloIndex] = haloAux;
  }
  workgroupBarrier();

  let localColumn = localInvocationIndex % TILE_SIZE;
  let localRow = localInvocationIndex / TILE_SIZE;
  let column = tileColumn * TILE_SIZE + localColumn;
  let row = tileRow * TILE_SIZE + localRow;
  let haloCenter = (localRow + 1u) * HALO_SIZE + localColumn + 1u;
  let centerAuxiliary = haloAuxiliary[haloCenter];
  let originalValue = haloValues[haloCenter];
  let participates = column < GRID_WIDTH && row < GRID_HEIGHT && !isNaNValue(centerAuxiliary);

  ${
    additiveEdgeCosts
      ? `// Loop-invariant: the edge costs depend only on the auxiliary values, never on the relaxed values.
  var edgeCosts: array<f32, 8>;
  if (participates) {
    for (var direction = 0u; direction < 8u; direction++) {
      let neighborHalo = u32(i32(haloCenter) + getD8RowOffset(direction) * i32(HALO_SIZE) + getD8ColumnOffset(direction));
      let neighborAuxiliary = haloAuxiliary[neighborHalo];
      edgeCosts[direction] = select(getRelaxationEdgeCost(neighborAuxiliary, centerAuxiliary, row, direction), getInfinity(), isNaNValue(neighborAuxiliary));
    }
  }
  let relaxationLimit = getRelaxationLimit();`
      : ''
  }
  for (var inner = 0u; inner < INNER_ITERATIONS; inner++) {
    var best = haloValues[haloCenter];
    if (participates) {
      for (var direction = 0u; direction < 8u; direction++) {
        let neighborHalo = u32(i32(haloCenter) + getD8RowOffset(direction) * i32(HALO_SIZE) + getD8ColumnOffset(direction));
        ${
          additiveEdgeCosts
            ? `let candidate = haloValues[neighborHalo] + edgeCosts[direction];
        if (candidate <= relaxationLimit && candidate < best) { best = candidate; }`
            : `let neighborAuxiliary = haloAuxiliary[neighborHalo];
        if (isNaNValue(neighborAuxiliary)) { continue; }
        let candidate = getRelaxationCandidate(haloValues[neighborHalo], neighborAuxiliary, centerAuxiliary, row, direction);
        if (candidate < best) { best = candidate; }`
        }
      }
    }
    workgroupBarrier();
    if (best < haloValues[haloCenter]) {
      haloValues[haloCenter] = best;
      atomicStore(&tileChangedAtomic, 1u);
    }
    workgroupBarrier();
    if (localInvocationIndex == 0u) {
      tileChanged = atomicExchange(&tileChangedAtomic, 0u);
    }
    if (workgroupUniformLoad(&tileChanged) == 0u) { break; }
  }

  let finalValue = haloValues[haloCenter];
  if (participates && finalValue < originalValue) {
    atomicStore(&values[valuesOffset + row * GRID_WIDTH + column], bitcast<u32>(finalValue));${props.settledAt ? '\n    settledAt[settledAtOffset + row * GRID_WIDTH + column] = iteration + 1u;' : ''}
    atomicStore(&tileChangedAtomic, 1u);
  }
  workgroupBarrier();
  if (localInvocationIndex == 0u && atomicLoad(&tileChangedAtomic) != 0u) {
    atomicMax(&${getStampWGSL('tileIndex')}, iteration + 2u);
    atomicOr(&status[statusOffset], 1u << roundSlotValue);
  }
}`;
  const tiledBody = /* wgsl */ `
  if (workgroupIndex >= TILE_COUNT) { return; }
  relaxTile(workgroupIndex, localInvocationIndex);`;
  const getSweepBody = (vertical: boolean, reverse: boolean) => /* wgsl */ `
  let lineCount = ${vertical ? relaxation.tilesX : Math.ceil(props.height / tileSize)}u;
  let stepCount = ${vertical ? Math.ceil(props.height / tileSize) : relaxation.tilesX}u;
  if (workgroupIndex >= lineCount) { return; }
  for (var step = 0u; step < stepCount; step++) {
    let position = ${reverse ? 'stepCount - 1u - step' : 'step'};
    let tileIndex = ${vertical ? 'position * TILES_X + workgroupIndex' : 'workgroupIndex * TILES_X + position'};
    relaxTile(tileIndex, localInvocationIndex);
    // Publish this tile's cells to the next tile's halo load within the workgroup.
    storageBarrier();
    workgroupBarrier();
  }`;
  // One kernel for every pass: the pass of a round comes from the cumulative iteration count in the
  // GPU state, so a resumed execution continues the schedule instead of restarting it.
  const sweepAfter = props.sweepAfterIteration;
  const continuedBody = /* wgsl */ `
  if (localInvocationIndex == 0u) {
    let iteration = atomicLoad(&status[statusOffset + 2u]) + roundSlot[roundSlotOffset];
    roundPhase = ${
      sweepAfter === undefined
        ? '0u'
        : `select(0u, (iteration - ${sweepAfter}u) % 5u, iteration >= ${sweepAfter}u)`
    };
  }
  // 0 tiled; 1 right, 2 left, 3 down, 4 up.
  let phase = workgroupUniformLoad(&roundPhase);
  if (phase == 0u) {
    if (workgroupIndex >= TILE_COUNT) { return; }
    relaxTile(workgroupIndex, localInvocationIndex);
    return;
  }
  let vertical = phase >= 3u;
  let reverse = (phase & 1u) == 0u;
  let lineCount = select(TILES_Y, TILES_X, vertical);
  let stepCount = select(TILES_X, TILES_Y, vertical);
  if (workgroupIndex >= lineCount) { return; }
  for (var step = 0u; step < stepCount; step++) {
    let position = select(step, stepCount - 1u - step, reverse);
    let tileIndex = select(workgroupIndex * TILES_X + position, position * TILES_X + workgroupIndex, vertical);
    relaxTile(tileIndex, localInvocationIndex);
    // Publish this tile's cells to the next tile's halo load within the workgroup.
    storageBarrier();
    workgroupBarrier();
  }`;
  const nodes: GPUCommandNode<Parameters>[] = [];
  const settledAtBindings: WGSLKernelBinding[] = props.settledAt
    ? [{name: 'settledAt', view: props.settledAt, type: 'u32', access: 'read_write'}]
    : [];
  if (props.settledAt) {
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${props.id}-settled-at-reset`,
        operation: props.operation,
        variant: 'settled-at-reset',
        bindings: [
          ...settledAtBindings,
          ...(continued && !props.settledAtResetGate
            ? [{name: 'status', view: state.status, type: 'u32' as const, access: 'read' as const}]
            : [])
        ],
        invocationCount: props.width * props.height,
        // The reset/arm node has already reset the cumulative count on a new run. Resumed
        // runs retain it, including when a prerequisite or retainConverged skips this stage.
        body: `${continued && !props.settledAtResetGate ? 'if (status[statusOffset + 2u] != 0u) { return; }' : ''}
settledAt[settledAtOffset + index] = 0u;`,
        condition: props.settledAtResetGate?.condition,
        extraResources: props.settledAtResetGate?.extraResources
      })
    );
  }
  const sweepPasses = [
    {variant: 'sweep-right', body: getSweepBody(false, false)},
    {variant: 'sweep-left', body: getSweepBody(false, true)},
    {variant: 'sweep-down', body: getSweepBody(true, false)},
    {variant: 'sweep-up', body: getSweepBody(true, true)}
  ];
  nodes.push(
    ...createGatedLoopNodes<Parameters>(graph, {
      id: `${props.id}-relax`,
      gateId: `${props.id}-relax-gate`,
      operation: props.operation,
      state,
      maximumIterations: props.maximumIterations,
      groupSize: props.gateInterval,
      createRound: ({nodeId, iteration, slotBinding, condition, extraResources}) => {
        // After the plain phase the schedule cycles tiled, right, left, down, up.
        const cycleIndex =
          props.sweepAfterIteration === undefined || iteration < props.sweepAfterIteration
            ? 0
            : (iteration - props.sweepAfterIteration) % (sweepPasses.length + 1);
        const pass = continued
          ? {variant: 'continued-relax', body: continuedBody}
          : cycleIndex === 0
            ? {variant: 'tiled-relax', body: tiledBody}
            : sweepPasses[cycleIndex - 1];
        return createWGSLKernelNode<Parameters>(graph, {
          id: nodeId,
          operation: props.operation,
          variant: pass.variant,
          bindings: [
            {name: 'values', view: props.values, type: 'atomic<u32>', access: 'read_write'},
            {name: 'auxiliary', view: props.auxiliary, type: 'f32', access: 'read'},
            {name: 'settings', view: props.settings, type: 'f32', access: 'read'},
            ...(continued
              ? []
              : [
                  {
                    name: 'tileStamps',
                    view: relaxation.tileStamps,
                    type: 'atomic<u32>' as const,
                    access: 'read_write' as const
                  }
                ]),
            {name: 'status', view: state.status, type: 'atomic<u32>', access: 'read_write'},
            slotBinding,
            ...settledAtBindings
          ],
          invocationCount: state.invocationCount,
          workgroupSize: ITERATION_GATE_WORKGROUP_SIZE,
          guardIndex: false,
          declarations: `${declarations}\n${relaxTileFunction}`,
          body: pass.body,
          condition,
          extraResources
        });
      }
    })
  );
  return nodes;
}
