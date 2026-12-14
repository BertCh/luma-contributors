// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';

import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUScan} from '@luma.gl/graph/gpu-primitives';
import {
  analysisViewsOverlap,
  validateAnalysisIndexView,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createFillNode, createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUCompactOutput} from '../../analysis-core/kernels/gpu-contributor-types';
import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateCompactOutput,
  validateRequirement,
  getGraphOutputViews as getRasterPreflightOutputViews
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createIterationGateSlotTable,
  createIterationGroupGateNode,
  createIterationResetNode,
  createIterationState,
  getIterationCondition
} from '../../analysis-core/kernels/iteration-gate/index';
import {getFieldSamplingWGSL} from '../vector-field-common/vector-field-sampling';
import {PHILOX_WGSL} from '../../analysis-core/kernels/philox-random';
import {
  STREAMLINES_SEED_PURPOSE,
  GPU_STREAMLINES_PARAMETER_LENGTH,
  GPU_STREAMLINES_UINT32_PARAMETER_LENGTH
} from './streamlines-parameters';

const OPERATION = 'GPUStreamlines';
const MAXIMUM_SEED_COUNT = 65535;
const UNDECIDED = 0;
const ACCEPTED = 1;
const REJECTED = 2;

/** Caller-owned outputs of {@link GPUStreamlines}. */
export type GPUStreamlinesOutput = {
  /**
   * Published lines in ascending seed index: `ids` holds the seed index of each line, `count` the
   * number of published lines, and `overflow` is 1 when accepted lines were dropped because line
   * or point capacity was full. Optional `candidateOverflow` is 1 when the iteration budget left
   * undecided seeds. `requiredCount` counts accepted lines before final capacity, a lower bound
   * when candidate loss is set.
   * An existing overflow-only reader must also request candidateOverflow == 0 or
   * status.iterationLimitReached == 0 to establish completeness. requiredCount == count alone
   * only proves that the decided accepted lines fit; it cannot prove all seeds were decided.
   */
  lines: GPUCompactOutput;
  /**
   * Unused offsets repeat positionCount; the position tail remains unspecified.
   * CSR offsets into `positions`, `lines.ids.length + 1` rows: line `i` is
   * `positions[lineOffsets[i] .. lineOffsets[i + 1])`. Every unused offset repeats `positionCount`.
   */
  lineOffsets: GraphDataView<'uint32'>;
  /**
   * Polyline points in the packed frame (local when the packer uses localOrigin), capacity rows, ordered backward end, seed, forward end per line. Rows past
   * `positionCount` are not written.
   */
  positions: GraphDataView<'float32x2'>;
  /** One-row number of published positions, `lineOffsets[count]`. */
  positionCount: GraphDataView<'uint32'>;
  /** Optional one-row status words. */
  status?: GPUStreamlinesStatus;
  /**
   * Optional diagnostic outputs exposing the traced lines before pruning. `positions` has
   * `seedCount * (2L + 1)` rows (slot `s * (2L + 1) + L + k` is step `k`, negative backward; the seed
   * point is NaN for an invalid seed; untraced slots are NaN) and `spans` has `seedCount * 4` rows
   * `[backwardSteps, forwardSteps, keptBackward, keptForward]` (the kept counts are final for
   * accepted lines only).
   */
  candidates?: {
    positions: GraphDataView<'float32x2'>;
    spans: GraphDataView<'uint32'>;
  };
};

/** One-row status words of {@link GPUStreamlines}. */
export type GPUStreamlinesStatus = {
  /**
   * One-row flag: 1 when `maximumIterations` rounds did not decide every seed (undecided seeds are
   * dropped). The same condition sets optional `lines.status.candidateOverflow`; final overflow
   * reports capacity alone.
   */
  iterationLimitReached?: GraphDataView<'uint32'>;
};

/**
 * Properties for {@link GPUStreamlines}.
 *
 * Per-frame (no recompile): the contents of `parameters` (field and grid extents, step length,
 * minimum speed), `uint32Parameters` (seed, minimum points) and `velocities`. Topology: field, grid
 * and seed lattice sizes, `stepsPerDirection`, `maximumIterations`, output capacities.
 */
export type GPUStreamlinesProps = {
  /** Prefix for generated node and transient IDs. Defaults to `'streamlines'`. */
  id?: string;
  /** Packed row-major `(u, v)` field, `fieldWidth * fieldHeight` rows; NaN marks no data. */
  velocities: GraphDataView<'float32x2'>;
  /** Field width in cells. Compile-time. */
  fieldWidth: number;
  /** Field height in cells. Compile-time. */
  fieldHeight: number;
  /** Occupancy grid width in cells. Compile-time. */
  gridWidth: number;
  /** Occupancy grid height in cells. Compile-time. */
  gridHeight: number;
  /** Seed lattice columns over the grid extent. Compile-time. */
  seedColumns: number;
  /** Seed lattice rows over the grid extent. Compile-time; `seedColumns * seedRows <= 65535`. */
  seedRows: number;
  /** Integration steps in each direction `L`. Compile-time. */
  stepsPerDirection: number;
  /** GPU-gated pruning rounds. Compile-time. Defaults to 32. */
  maximumIterations?: number;
  /** Per-frame float32 parameters from `getGPUStreamlinesParameterValues`. */
  parameters: GraphDataView<'float32'>;
  /** Per-frame uint32 parameters from `getGPUStreamlinesUint32ParameterValues`. */
  uint32Parameters: GraphDataView<'uint32'>;
  /** Caller-owned outputs. */
  output: GPUStreamlinesOutput;
};

/**
 * Evenly spaced streamlines (after Jobard and Lefer 1997) resolved by priority instead of
 * processing order, so the result is independent of GPU scheduling.
 *
 * 1. Trace: every seed of a jittered `seedColumns x seedRows` lattice over the grid extent is
 *    traced `L` RK2 midpoint steps backward and forward along the normalised field (`stepLength`
 *    world units per step), stopping at the grid or field edge, NaN data, or a speed that is zero
 *    or below `minimumSpeed`. Seed `s` uses `philox((s, 0, 0, 0), (seed, 2))`: words x and y
 *    jitter it inside its lattice cell and word z gives its priority key
 *    `(z >> 16) << 16 | (0xffff - s)`, unique, with ties favouring the lower seed index.
 *    A supported terminal landing is retained even if its speed is zero or below minimumSpeed;
 *    no next step starts there. This differs from LIC's exclusion of that landing's noise.
 * 2. Prune: the result equals this greedy pass in descending key: a line whose seed cell is
 *    occupied is rejected; each direction is cut before its first point in an occupied cell; the
 *    line is accepted when it keeps `minimumPoints` points, and its kept points occupy their cells.
 *    The occupancy grid cell is the separation distance. On the GPU, each of `maximumIterations` rounds
 *    clears a grid and runs two nodes. Claim: occupancy only grows, so an undecided line can keep
 *    at most the points before its first occupied cell in each direction; a line whose seed cell
 *    is occupied or whose remaining span is shorter than `minimumPoints` is rejected at once, and
 *    every other undecided line `atomicMax`es its key into the cells of its remaining span.
 *    Decide: a line holding the maximum in all of those cells is accepted with exactly that span.
 *    No undecided higher-key line can still occupy its cells, every decided one already has, and
 *    lower-key lines cannot have been accepted into them, so this reproduces the greedy pass. Two
 *    lines accepted in the same round touch disjoint cells, so marking accepted cells with plain
 *    stores is race-free. The highest undecided line is always decided, so every round makes
 *    progress; lines still undecided after `maximumIterations` rounds are dropped and optional
 *    `lines.status.candidateOverflow` and `status.iterationLimitReached` are set.
 * 3. Publish: prefix scans place the accepted lines in ascending seed order as CSR polylines,
 *    bounded by the line and point capacities.
 *
 * Determinism: integer atomics only (`atomicMax` of keys); counter-based jitter and priorities.
 * The pruning is exact given the traced points: grid cells use one subtraction and one
 * multiplication by a host-rounded reciprocal, both correctly rounded.
 *
 * Row direction: with positive cellHeight, row zero is on the smallest-y side of the field extent and
 * rows advance toward larger y; `v` is the velocity toward larger y. Signed cell sizes explicitly
 * reverse the corresponding index direction; sample centers are origin + (index + 0.5) * cell size. No grid affine is read and
 * nothing is checked at construction. A north-up field (row 0 at the top) can be uploaded as is
 * with a top-edge origin and negative cellHeight. Callers choosing positive cellHeight must
 * reverse those rows and use a bottom-edge origin. Following a grid affine is deferred (roadmap 12.4).
 */
export class GPUStreamlines implements GPUCommandNodeProducer {
  /** Prefix for graph node and transient IDs. */
  readonly id: string;
  /** Number of seeds. */
  readonly seedCount: number;
  /** Number of pruning rounds. */
  readonly maximumIterations: number;
  /** Validated properties. */
  readonly props: Readonly<GPUStreamlinesProps>;

  constructor(inputProps: GPUStreamlinesProps) {
    const captured = captureConstructionFields(inputProps, [
      'id',
      'velocities',
      'fieldWidth',
      'fieldHeight',
      'gridWidth',
      'gridHeight',
      'seedColumns',
      'seedRows',
      'stepsPerDirection',
      'maximumIterations',
      'parameters',
      'uint32Parameters',
      'output'
    ]);
    const capturedOutput = captureConstructionFields(captured.output, [
      'lines',
      'positions',
      'lineOffsets',
      'positionCount',
      'status',
      'candidates'
    ]);
    const capturedLines = captureConstructionFields(capturedOutput.lines, ['ids', 'status']);
    const props = Object.freeze({
      ...captured,
      output: Object.freeze({
        ...capturedOutput,
        lines: Object.freeze({
          ...capturedLines,
          status: captureConstructionFields(capturedLines.status, [
            'count',
            'requiredCount',
            'overflow',
            'candidateOverflow'
          ])
        }),
        status:
          capturedOutput.status &&
          captureConstructionFields(capturedOutput.status, ['iterationLimitReached']),
        candidates:
          capturedOutput.candidates &&
          captureConstructionFields(capturedOutput.candidates, ['positions', 'spans'])
      })
    });
    const id = props.id ?? 'streamlines';
    for (const [name, value] of [
      ['fieldWidth', props.fieldWidth],
      ['fieldHeight', props.fieldHeight],
      ['gridWidth', props.gridWidth],
      ['gridHeight', props.gridHeight],
      ['seedColumns', props.seedColumns],
      ['seedRows', props.seedRows]
    ] as const) {
      if (!Number.isInteger(value) || value < 1 || value > 65535) {
        throw new Error(`${id} ${name} must be an integer in [1, 65535]`);
      }
    }
    const seedCount = props.seedColumns * props.seedRows;
    if (seedCount > MAXIMUM_SEED_COUNT) {
      throw new Error(`${id} seedColumns * seedRows must be at most ${MAXIMUM_SEED_COUNT}`);
    }
    if (!Number.isInteger(props.stepsPerDirection) || props.stepsPerDirection < 1) {
      throw new Error(`${id} stepsPerDirection must be a positive integer`);
    }
    const maximumIterations = props.maximumIterations ?? 32;
    if (!Number.isInteger(maximumIterations) || maximumIterations < 1) {
      throw new Error(`${id} maximumIterations must be a positive integer`);
    }
    validateSinglePackedView(props.velocities, ['float32x2'], `${id} velocities`);
    if (props.velocities.length !== props.fieldWidth * props.fieldHeight) {
      throw new Error(`${id} velocities must have fieldWidth * fieldHeight rows`);
    }
    validateSinglePackedView(props.parameters, ['float32'], `${id} parameters`);
    if (props.parameters.length < GPU_STREAMLINES_PARAMETER_LENGTH) {
      throw new Error(
        `${id} parameters must contain ${GPU_STREAMLINES_PARAMETER_LENGTH} float32 rows`
      );
    }
    validateAnalysisIndexView(props.uint32Parameters, `${id} uint32Parameters`);
    if (props.uint32Parameters.length < GPU_STREAMLINES_UINT32_PARAMETER_LENGTH) {
      throw new Error(
        `${id} uint32Parameters must contain ${GPU_STREAMLINES_UINT32_PARAMETER_LENGTH} uint32 rows`
      );
    }
    const {output} = props;
    validateCompactOutput(id, output.lines);
    const candidate = output.lines.status.candidateOverflow;
    validateRequirement(
      id,
      !candidate ||
        ![
          output.lines.ids,
          output.lines.status.count,
          output.lines.status.overflow,
          output.lines.status.requiredCount,
          output.lineOffsets,
          output.positions,
          output.positionCount,
          output.status?.iterationLimitReached,
          output.candidates?.positions,
          output.candidates?.spans
        ].some(view => view && analysisViewsOverlap(view, candidate)),
      'output.lines.status.candidateOverflow must not overlap other outputs'
    );
    if (output.lines.ids.length < 1) {
      throw new Error(`${id} output.lines.ids must hold at least one line`);
    }
    validateAnalysisIndexView(output.lineOffsets, `${id} output.lineOffsets`);
    if (output.lineOffsets.length !== output.lines.ids.length + 1) {
      throw new Error(`${id} output.lineOffsets must have lines.ids.length + 1 rows`);
    }
    validateSinglePackedView(output.positions, ['float32x2'], `${id} output.positions`);
    if (output.positions.length < 1) {
      throw new Error(`${id} output.positions must hold at least one point`);
    }
    for (const [name, view] of [
      ['positionCount', output.positionCount],
      ['status.iterationLimitReached', output.status?.iterationLimitReached]
    ] as const) {
      if (view) {
        validateAnalysisIndexView(view, `${id} output.${name}`);
        if (view.length < 1) {
          throw new Error(`${id} output.${name} must contain one uint32 row`);
        }
      }
    }
    if (output.candidates) {
      validateSinglePackedView(
        output.candidates.positions,
        ['float32x2'],
        `${id} candidates.positions`
      );
      validateAnalysisIndexView(output.candidates.spans, `${id} candidates.spans`);
      if (
        output.candidates.positions.length !== seedCount * (2 * props.stepsPerDirection + 1) ||
        output.candidates.spans.length !== seedCount * 4
      ) {
        throw new Error(
          `${id} candidates must have seedCount * (2L + 1) points and seedCount * 4 spans`
        );
      }
    }
    validateGraphOutputsDisjointFromInputs(
      id,
      [
        output.lines.ids,
        output.lines.status.count,
        output.lines.status.overflow,
        output.lines.status.candidateOverflow,
        output.lines.status.requiredCount,
        output.lineOffsets,
        output.positions,
        output.positionCount,
        output.status?.iterationLimitReached,
        output.candidates?.positions,
        output.candidates?.spans
      ],
      [props.velocities, props.parameters, props.uint32Parameters]
    );
    this.id = id;
    this.seedCount = seedCount;
    this.maximumIterations = maximumIterations;
    this.props = props;
  }

  /** Returns trace, pruning-round, scan, emit and finalize nodes. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const storageProps = this.props;
    validateRasterStorageBindings(
      graph,
      this.id,
      [
        storageProps.velocities,
        storageProps.parameters,
        storageProps.uint32Parameters,
        ...getRasterPreflightOutputViews(storageProps.output),
        ...getRasterPreflightOutputViews(storageProps.output.lines),
        ...Object.values(storageProps.output.candidates ?? {})
      ],
      {
        'candidate positions': storageProps.output.candidates?.positions
          ? 0
          : this.seedCount * (2 * storageProps.stepsPerDirection + 1) * 8,
        'candidate spans': storageProps.output.candidates?.spans ? 0 : this.seedCount * 16,
        'seed scalar planes': this.seedCount * 4,
        'occupancy planes': storageProps.gridWidth * storageProps.gridHeight * 4,
        'iteration state': 8
      }
    );

    const {id, props, seedCount, maximumIterations} = this;
    const {output} = props;
    validateGraphViewsBelongToGraph(id, graph, [
      props.velocities,
      props.parameters,
      props.uint32Parameters,
      output.lines.ids,
      output.lines.status.count,
      output.lines.status.overflow,
      output.lines.status.candidateOverflow,
      output.lines.status.requiredCount,
      output.lineOffsets,
      output.positions,
      output.positionCount,
      output.status?.iterationLimitReached,
      output.candidates?.positions,
      output.candidates?.spans
    ]);
    const length = props.stepsPerDirection;
    const stride = 2 * length + 1;
    const gridCellCount = props.gridWidth * props.gridHeight;
    const lineCapacity = output.lines.ids.length;
    const pointCapacity = output.positions.length;
    const candidates =
      output.candidates?.positions ??
      createTransientView(graph, `${id}-candidates`, 'float32x2', seedCount * stride);
    const spans =
      output.candidates?.spans ??
      createTransientView(graph, `${id}-spans`, 'uint32', seedCount * 4);
    const keys = createTransientView(graph, `${id}-keys`, 'uint32', seedCount);
    const status = createTransientView(graph, `${id}-status`, 'uint32', seedCount);
    const undecidedMaximum = createTransientView(graph, `${id}-undecided`, 'uint32', gridCellCount);
    const accepted = createTransientView(graph, `${id}-accepted`, 'uint32', gridCellCount);
    const pointCounts = createTransientView(graph, `${id}-point-counts`, 'uint32', seedCount);
    const pointOffsets = createTransientView(graph, `${id}-point-offsets`, 'uint32', seedCount);
    const lineFlags = createTransientView(graph, `${id}-line-flags`, 'uint32', seedCount);
    const lineRanks = createTransientView(graph, `${id}-line-ranks`, 'uint32', seedCount);
    // [publishedLineCount, unconvergedFlag]
    const state = createTransientView(graph, `${id}-state`, 'uint32', 2);

    const gridDeclarations = /* wgsl */ `
const GRID_WIDTH: u32 = ${props.gridWidth}u;
const GRID_HEIGHT: u32 = ${props.gridHeight}u;
const STEPS: u32 = ${length}u;
const STRIDE: u32 = ${stride}u;
fn readParameter(slot: u32) -> f32 { return parameters[parametersOffset + slot]; }
fn getGridLocal(position: vec2<f32>) -> vec2<f32> {
  return (position - vec2<f32>(readParameter(4u), readParameter(5u))) *
    vec2<f32>(readParameter(8u), readParameter(9u));
}
fn isInsideGrid(local: vec2<f32>) -> bool {
  return local.x >= 0.0 && local.y >= 0.0 && local.x < f32(GRID_WIDTH) && local.y < f32(GRID_HEIGHT);
}
fn getGridCell(position: vec2<f32>) -> u32 {
  let local = getGridLocal(position);
  let column = min(u32(max(local.x, 0.0)), GRID_WIDTH - 1u);
  let row = min(u32(max(local.y, 0.0)), GRID_HEIGHT - 1u);
  return row * GRID_WIDTH + column;
}
fn readCandidate(slot: u32) -> vec2<f32> {
  return vec2<f32>(candidates[candidatesOffset + 2u * slot], candidates[candidatesOffset + 2u * slot + 1u]);
}`;

    const nodes: GPUCommandNode<Parameters>[] = [];

    // 1. Trace every seed.
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-trace`,
        operation: OPERATION,
        variant: 'trace',
        bindings: [
          {
            name: 'velocities',
            view: props.velocities,
            type: 'f32',
            access: 'read'
          },
          {
            name: 'parameters',
            view: props.parameters,
            type: 'f32',
            access: 'read'
          },
          {
            name: 'words',
            view: props.uint32Parameters,
            type: 'u32',
            access: 'read'
          },
          {
            name: 'candidates',
            view: candidates,
            type: 'f32',
            access: 'read_write'
          },
          {name: 'spans', view: spans, type: 'u32', access: 'read_write'},
          {name: 'keys', view: keys, type: 'u32', access: 'read_write'},
          {name: 'status', view: status, type: 'u32', access: 'read_write'}
        ],
        invocationCount: seedCount,
        declarations: `${PHILOX_WGSL}
${getFieldSamplingWGSL('velocities', props.fieldWidth, props.fieldHeight)}
${gridDeclarations}
const SEED_COLUMNS: u32 = ${props.seedColumns}u;
const SEED_ROWS: u32 = ${props.seedRows}u;
fn writeCandidate(slot: u32, position: vec2<f32>) {
  candidates[candidatesOffset + 2u * slot] = position.x;
  candidates[candidatesOffset + 2u * slot + 1u] = position.y;
}
fn getDirection(position: vec2<f32>, fieldExtent: vec4<f32>, directionSign: f32, minimumSpeed: f32) -> vec3<f32> {
  let sample = sampleField(position, fieldExtent);
  if (sample.z == 0.0) {
    return vec3<f32>(0.0);
  }
  let speed = length(sample.xy);
  if (!(speed > 0.0) || speed < minimumSpeed) {
    return vec3<f32>(0.0);
  }
  return vec3<f32>(directionSign * sample.xy / speed, 1.0);
}`,
        body: /* wgsl */ `
  let fieldExtent = vec4<f32>(readParameter(0u), readParameter(1u), readParameter(2u), readParameter(3u));
  let gridOrigin = vec2<f32>(readParameter(4u), readParameter(5u));
  let seedCell = vec2<f32>(readParameter(6u), readParameter(7u)) *
    vec2<f32>(f32(GRID_WIDTH), f32(GRID_HEIGHT)) / vec2<f32>(f32(SEED_COLUMNS), f32(SEED_ROWS));
  let stepLength = readParameter(10u);
  let minimumSpeed = readParameter(11u);
  let seed = words[wordsOffset];
  let random = philox4x32(vec4<u32>(index, 0u, 0u, 0u), vec2<u32>(seed, ${STREAMLINES_SEED_PURPOSE}u));
  keys[keysOffset + index] = ((random.z >> 16u) << 16u) | (0xffffu - index);
  let lattice = vec2<f32>(f32(index % SEED_COLUMNS), f32(index / SEED_COLUMNS));
  let start = gridOrigin + (lattice + vec2<f32>(philoxUnitFloat(random.x), philoxUnitFloat(random.y))) * seedCell;
  let base = index * STRIDE + STEPS;
  var nanBits = 0x7fc00000u;
  let nanPoint = vec2<f32>(bitcast<f32>(nanBits));
  for (var slot = 0u; slot < STRIDE; slot = slot + 1u) {
    writeCandidate(index * STRIDE + slot, nanPoint);
  }
  spans[spansOffset + 4u * index] = 0u;
  spans[spansOffset + 4u * index + 1u] = 0u;
  spans[spansOffset + 4u * index + 2u] = 0u;
  spans[spansOffset + 4u * index + 3u] = 0u;
  if (getDirection(start, fieldExtent, 1.0, minimumSpeed).z == 0.0 || !isInsideGrid(getGridLocal(start))) {
    status[statusOffset + index] = ${REJECTED}u;
    return;
  }
  status[statusOffset + index] = ${UNDECIDED}u;
  writeCandidate(base, start);
  for (var direction = 0u; direction < 2u; direction = direction + 1u) {
    let directionSign = select(-1.0, 1.0, direction == 1u);
    var position = start;
    var steps = 0u;
    for (var stepIndex = 1u; stepIndex <= STEPS; stepIndex = stepIndex + 1u) {
      let first = getDirection(position, fieldExtent, directionSign, minimumSpeed);
      if (first.z == 0.0) {
        break;
      }
      let middle = getDirection(position + 0.5 * stepLength * first.xy, fieldExtent, directionSign, minimumSpeed);
      if (middle.z == 0.0) {
        break;
      }
      let next = position + stepLength * middle.xy;
      // The landing needs velocity support too, or the line would end outside the field.
      if (sampleField(next, fieldExtent).z == 0.0 || !isInsideGrid(getGridLocal(next))) {
        break;
      }
      position = next;
      steps = stepIndex;
      if (direction == 1u) {
        writeCandidate(base + stepIndex, position);
      } else {
        writeCandidate(base - stepIndex, position);
      }
    }
    spans[spansOffset + 4u * index + direction] = steps;
  }`
      })
    );

    // 2. GPU-gated pruning rounds.
    nodes.push(
      createFillNode<Parameters>(graph, {
        id: `${id}-clear-accepted`,
        operation: OPERATION,
        view: accepted,
        type: 'u32',
        value: '0u'
      })
    );
    // Every round is gated on a GPU-written indirect dispatch: the gate after each group of rounds
    // zeroes it once a round accepted no line (which, since the highest surviving line is always
    // accepted, means no line is undecided), so the remaining rounds cost no GPU work instead of
    // clearing the grid and sweeping every seed for nothing.
    const iteration = createIterationState(graph, `${id}-rounds`, OPERATION, seedCount);
    nodes.push(
      createIterationResetNode<Parameters>(graph, {
        id: `${id}-rounds-reset`,
        operation: OPERATION,
        state: iteration
      })
    );
    // One gate per round: the decide kernel already uses all 8 storage bindings, so it cannot bind
    // a gate slot word, and with a group of one every round records its change in bit 0. The gate
    // is a one-thread kernel next to three seed-wide dispatches per round.
    const gateSlots = createIterationGateSlotTable<Parameters>(graph, {
      id: `${id}-round-gate`,
      operation: OPERATION,
      groupSize: 1
    });
    nodes.push(gateSlots.writeNode);
    // The gated dispatch has one thread per seed, so the grid clear strides over the grid.
    const clearStride = Math.ceil(seedCount / 256) * 256;
    for (let round = 0; round < maximumIterations; round++) {
      const claimGate = getIterationCondition<Parameters>(iteration, `${id}-round-${round}-claim`);
      const decideGate = getIterationCondition<Parameters>(
        iteration,
        `${id}-round-${round}-decide`
      );
      const clearGate = getIterationCondition<Parameters>(iteration, `${id}-round-${round}-clear`);
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-round-${round}-clear`,
          operation: OPERATION,
          variant: 'clear-grid',
          bindings: [
            {
              name: 'undecidedMaximum',
              view: undecidedMaximum,
              type: 'u32',
              access: 'read_write'
            }
          ],
          invocationCount: seedCount,
          guardIndex: false,
          condition: clearGate.condition,
          extraResources: clearGate.extraResources,
          body: `for (var cell = index; cell < ${gridCellCount}u; cell = cell + ${clearStride}u) {
    undecidedMaximum[undecidedMaximumOffset + cell] = 0u;
  }`
        }),
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-round-${round}-claim`,
          operation: OPERATION,
          variant: 'claim',
          condition: claimGate.condition,
          extraResources: claimGate.extraResources,
          bindings: [
            {
              name: 'parameters',
              view: props.parameters,
              type: 'f32',
              access: 'read'
            },
            {
              name: 'words',
              view: props.uint32Parameters,
              type: 'u32',
              access: 'read'
            },
            {
              name: 'candidates',
              view: candidates,
              type: 'f32',
              access: 'read'
            },
            {name: 'spans', view: spans, type: 'u32', access: 'read_write'},
            {name: 'keys', view: keys, type: 'u32', access: 'read'},
            {name: 'status', view: status, type: 'u32', access: 'read_write'},
            {name: 'accepted', view: accepted, type: 'u32', access: 'read'},
            {
              name: 'undecidedMaximum',
              view: undecidedMaximum,
              type: 'atomic<u32>',
              access: 'read_write'
            }
          ],
          invocationCount: seedCount,
          declarations: gridDeclarations,
          body: /* wgsl */ `
  if (status[statusOffset + index] != ${UNDECIDED}u) {
    return;
  }
  // Occupancy only grows, so the line can keep at most the points before its first occupied
  // cell in each direction. Reject now when that cannot reach minimumPoints.
  let base = index * STRIDE + STEPS;
  if (accepted[acceptedOffset + getGridCell(readCandidate(base))] != 0u) {
    status[statusOffset + index] = ${REJECTED}u;
    return;
  }
  let backward = spans[spansOffset + 4u * index];
  let forward = spans[spansOffset + 4u * index + 1u];
  var keptBackward = 0u;
  while (keptBackward < backward &&
      accepted[acceptedOffset + getGridCell(readCandidate(base - keptBackward - 1u))] == 0u) {
    keptBackward = keptBackward + 1u;
  }
  var keptForward = 0u;
  while (keptForward < forward &&
      accepted[acceptedOffset + getGridCell(readCandidate(base + keptForward + 1u))] == 0u) {
    keptForward = keptForward + 1u;
  }
  if (1u + keptBackward + keptForward < words[wordsOffset + 1u]) {
    status[statusOffset + index] = ${REJECTED}u;
    return;
  }
  spans[spansOffset + 4u * index + 2u] = keptBackward;
  spans[spansOffset + 4u * index + 3u] = keptForward;
  let key = keys[keysOffset + index];
  for (var slot = base - keptBackward; slot <= base + keptForward; slot = slot + 1u) {
    atomicMax(&undecidedMaximum[undecidedMaximumOffset + getGridCell(readCandidate(slot))], key);
  }`
        }),
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-round-${round}-decide`,
          operation: OPERATION,
          variant: 'decide',
          condition: decideGate.condition,
          extraResources: decideGate.extraResources,
          bindings: [
            {
              name: 'parameters',
              view: props.parameters,
              type: 'f32',
              access: 'read'
            },
            {
              name: 'candidates',
              view: candidates,
              type: 'f32',
              access: 'read'
            },
            {name: 'spans', view: spans, type: 'u32', access: 'read'},
            {name: 'keys', view: keys, type: 'u32', access: 'read'},
            {name: 'status', view: status, type: 'u32', access: 'read_write'},
            {
              name: 'undecidedMaximum',
              view: undecidedMaximum,
              type: 'u32',
              access: 'read'
            },
            {
              name: 'accepted',
              view: accepted,
              type: 'u32',
              access: 'read_write'
            },
            {
              name: 'iterationStatus',
              view: iteration.status,
              type: 'atomic<u32>',
              access: 'read_write'
            }
          ],
          invocationCount: seedCount,
          declarations: gridDeclarations,
          body: /* wgsl */ `
  if (status[statusOffset + index] != ${UNDECIDED}u) {
    return;
  }
  let key = keys[keysOffset + index];
  let base = index * STRIDE + STEPS;
  let first = base - spans[spansOffset + 4u * index + 2u];
  let last = base + spans[spansOffset + 4u * index + 3u];
  for (var slot = first; slot <= last; slot = slot + 1u) {
    if (undecidedMaximum[undecidedMaximumOffset + getGridCell(readCandidate(slot))] != key) {
      return;
    }
  }
  // Ready: no undecided line with a higher key can still occupy these cells, every decided one
  // already has, and no line decided in this dispatch touches them, so the claimed span is the
  // greedy trim.
  status[statusOffset + index] = ${ACCEPTED}u;
  atomicOr(&iterationStatus[iterationStatusOffset], 1u);
  for (var slot = first; slot <= last; slot = slot + 1u) {
    accepted[acceptedOffset + getGridCell(readCandidate(slot))] = index + 1u;
  }`
        })
      );
      nodes.push(
        createIterationGroupGateNode<Parameters>(graph, {
          id: `${id}-round-gate-${round}`,
          operation: OPERATION,
          state: iteration,
          maximumIterations: maximumIterations,
          groupSize: gateSlots.getSlot(1)
        })
      );
    }

    // 3. Point counts, line flags and the convergence flag.
    nodes.push(
      createFillNode<Parameters>(graph, {
        id: `${id}-clear-state`,
        operation: OPERATION,
        view: state,
        type: 'u32',
        value: '0u'
      }),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-counts`,
        operation: OPERATION,
        variant: 'counts',
        bindings: [
          {name: 'spans', view: spans, type: 'u32', access: 'read'},
          {name: 'status', view: status, type: 'u32', access: 'read'},
          {
            name: 'pointCounts',
            view: pointCounts,
            type: 'u32',
            access: 'read_write'
          },
          {
            name: 'lineFlags',
            view: lineFlags,
            type: 'u32',
            access: 'read_write'
          },
          {name: 'state', view: state, type: 'atomic<u32>', access: 'read_write'}
        ],
        invocationCount: seedCount,
        body: /* wgsl */ `
  let lineStatus = status[statusOffset + index];
  let isAccepted = lineStatus == ${ACCEPTED}u;
  pointCounts[pointCountsOffset + index] = select(
    0u,
    1u + spans[spansOffset + 4u * index + 2u] + spans[spansOffset + 4u * index + 3u],
    isAccepted
  );
  lineFlags[lineFlagsOffset + index] = select(0u, 1u, isAccepted);
  if (lineStatus == ${UNDECIDED}u) {
    // Several seeds can remain undecided in this dispatch. Equal ordinary stores still race.
    atomicOr(&state[stateOffset + 1u], 1u);
  }`
      }),
      ...new GPUScan({
        id: `${id}-point-scan`,
        input: pointCounts,
        output: pointOffsets,
        mode: 'exclusive'
      }).getCommandNodes(graph),
      ...new GPUScan({
        id: `${id}-line-scan`,
        input: lineFlags,
        output: lineRanks,
        mode: 'inclusive'
      }).getCommandNodes(graph)
    );

    // 4. Emit the lines that fit both capacities (a prefix in seed order).
    const fitsDeclaration = /* wgsl */ `
const LINE_CAPACITY: u32 = ${lineCapacity}u;
const POINT_CAPACITY: u32 = ${pointCapacity}u;
fn getFittingRank(index: u32) -> u32 {
  if (lineFlags[lineFlagsOffset + index] == 0u) {
    return 0xffffffffu;
  }
  let rank = lineRanks[lineRanksOffset + index] - 1u;
  let end = pointOffsets[pointOffsetsOffset + index] + pointCounts[pointCountsOffset + index];
  if (rank >= LINE_CAPACITY || end > POINT_CAPACITY) {
    return 0xffffffffu;
  }
  return rank;
}`;
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-emit-points`,
        operation: OPERATION,
        variant: 'emit-points',
        bindings: [
          {name: 'candidates', view: candidates, type: 'f32', access: 'read'},
          {name: 'spans', view: spans, type: 'u32', access: 'read'},
          {name: 'lineFlags', view: lineFlags, type: 'u32', access: 'read'},
          {name: 'lineRanks', view: lineRanks, type: 'u32', access: 'read'},
          {
            name: 'pointCounts',
            view: pointCounts,
            type: 'u32',
            access: 'read'
          },
          {
            name: 'pointOffsets',
            view: pointOffsets,
            type: 'u32',
            access: 'read'
          },
          {
            name: 'points',
            view: output.positions,
            type: 'f32',
            access: 'read_write'
          }
        ],
        invocationCount: seedCount,
        declarations: `const STEPS: u32 = ${length}u;
const STRIDE: u32 = ${stride}u;
${fitsDeclaration}`,
        body: /* wgsl */ `
  if (getFittingRank(index) == 0xffffffffu) {
    return;
  }
  let first = index * STRIDE + STEPS - spans[spansOffset + 4u * index + 2u];
  let offset = pointOffsets[pointOffsetsOffset + index];
  let count = pointCounts[pointCountsOffset + index];
  for (var point = 0u; point < count; point = point + 1u) {
    points[pointsOffset + 2u * (offset + point)] = candidates[candidatesOffset + 2u * (first + point)];
    points[pointsOffset + 2u * (offset + point) + 1u] = candidates[candidatesOffset + 2u * (first + point) + 1u];
  }`
      }),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-emit-lines`,
        operation: OPERATION,
        variant: 'emit-lines',
        bindings: [
          {name: 'lineFlags', view: lineFlags, type: 'u32', access: 'read'},
          {name: 'lineRanks', view: lineRanks, type: 'u32', access: 'read'},
          {
            name: 'pointCounts',
            view: pointCounts,
            type: 'u32',
            access: 'read'
          },
          {
            name: 'pointOffsets',
            view: pointOffsets,
            type: 'u32',
            access: 'read'
          },
          {
            name: 'ids',
            view: output.lines.ids,
            type: 'u32',
            access: 'read_write'
          },
          {
            name: 'pathOffsets',
            view: output.lineOffsets,
            type: 'u32',
            access: 'read_write'
          },
          {
            name: 'state',
            view: state,
            type: 'atomic<u32>',
            access: 'read_write'
          }
        ],
        invocationCount: seedCount,
        declarations: fitsDeclaration,
        body: /* wgsl */ `
  let rank = getFittingRank(index);
  if (rank == 0xffffffffu) {
    return;
  }
  ids[idsOffset + rank] = index;
  pathOffsets[pathOffsetsOffset + rank + 1u] =
    pointOffsets[pointOffsetsOffset + index] + pointCounts[pointCountsOffset + index];
  atomicMax(&state[stateOffset], rank + 1u);`
      })
    );

    // Repeated-terminal CSR padding is parallel and leaves the fingerprinted finalizer unchanged.
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-pad-offsets`,
        operation: OPERATION,
        variant: 'pad-offsets',
        bindings: [
          {name: 'state', view: state, type: 'u32', access: 'read'},
          {name: 'pathOffsets', view: output.lineOffsets, type: 'u32', access: 'read_write'}
        ],
        invocationCount: output.lineOffsets.length,
        body: /* wgsl */ `
  let count = state[stateOffset];
  if (index > count) {
    var terminal = 0u;
    if (count > 0u) { terminal = pathOffsets[pathOffsetsOffset + count]; }
    pathOffsets[pathOffsetsOffset + index] = terminal;
  }`
      })
    );

    // 5. Counts and flags.
    const finalizeBindings = [
      {name: 'lineRanks', view: lineRanks, type: 'u32', access: 'read'},
      {name: 'state', view: state, type: 'u32', access: 'read'},
      {
        name: 'pathOffsets',
        view: output.lineOffsets,
        type: 'u32',
        access: 'read_write'
      },
      {
        name: 'countOut',
        view: output.lines.status.count,
        type: 'u32',
        access: 'read_write'
      },
      {
        name: 'overflowOut',
        view: output.lines.status.overflow,
        type: 'u32',
        access: 'read_write'
      },
      {
        name: 'pointCountOut',
        view: output.positionCount,
        type: 'u32',
        access: 'read_write'
      }
    ] as const;
    const optionalBindings = [
      ...(output.lines.status.requiredCount
        ? [
            {
              name: 'totalOut',
              view: output.lines.status.requiredCount,
              type: 'u32',
              access: 'read_write'
            } as const
          ]
        : []),
      ...(output.status?.iterationLimitReached
        ? [
            {
              name: 'unconvergedOut',
              view: output.status?.iterationLimitReached,
              type: 'u32',
              access: 'read_write'
            } as const
          ]
        : [])
    ];
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-finalize`,
        operation: OPERATION,
        variant: 'finalize',
        bindings: [...finalizeBindings, ...optionalBindings],
        invocationCount: 1,
        body: /* wgsl */ `
  let total = lineRanks[lineRanksOffset + ${seedCount - 1}u];
  let count = state[stateOffset];
  pathOffsets[pathOffsetsOffset] = 0u;
  countOut[countOutOffset] = count;
  overflowOut[overflowOutOffset] = select(0u, 1u, count < total);
  pointCountOut[pointCountOutOffset] = select(0u, pathOffsets[pathOffsetsOffset + count], count > 0u);
  ${output.lines.status.requiredCount ? 'totalOut[totalOutOffset] = total;' : ''}
  ${output.status?.iterationLimitReached ? 'unconvergedOut[unconvergedOutOffset] = state[stateOffset + 1u];' : ''}`
      })
    );
    if (output.lines.status.candidateOverflow)
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-candidate-status`,
          operation: OPERATION,
          invocationCount: 1,
          bindings: [
            {name: 'state', view: state, type: 'u32', access: 'read'},
            {
              name: 'candidateOverflowOut',
              view: output.lines.status.candidateOverflow,
              type: 'u32',
              access: 'read_write'
            }
          ],
          body: 'candidateOverflowOut[candidateOverflowOutOffset] = select(0u, 1u, state[stateOffset + 1u] != 0u);'
        })
      );
    return nodes;
  }
}
