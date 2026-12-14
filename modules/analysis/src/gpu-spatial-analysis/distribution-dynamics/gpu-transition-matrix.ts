// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateAnalysisIndexView} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {captureWritableStatusFields} from '../../analysis-core/kernels/construction-snapshot';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  validateCapacity,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateSinglePackedView,
  validateMaximumCount,
  getGraphOutputViews,
  validateGPUStorageBindingByteLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPUTransitionDiagnostics,
  type GPUTransitionDiagnosticsOutput
} from './gpu-transition-diagnostics';

import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';

const OPERATION = 'GPUTransitionMatrix';
/** The dense K-by-K cell index must fit uint32; actual bindings are checked on the device. */
export const GPU_TRANSITION_MATRIX_MAXIMUM_CLASS_COUNT = 65535;
/** Atomic cell counts, ignored totals and normalized row totals cannot exceed uint32. */
const TRANSITION_MATRIX_MAXIMUM_COUNT = 0xffffffff;
/** Largest cell count (plus one ignored slot) kept in a workgroup-private histogram, in words (8 KiB). */
const MAXIMUM_PRIVATE_CELLS = 2048;
/** Transitions counted per invocation of the privatised kernel, to amortise the tile flush. */
const PRIVATE_ITEMS_PER_INVOCATION = 16;
/** Workgroup size of the cooperative count kernel; also its tile stride. */
const COUNT_WORKGROUP_SIZE = 256;

/** Caller-owned outputs of {@link GPUTransitionMatrix}. */
export type GPUTransitionMatrixOutput = GPUTransitionDiagnosticsOutput & {
  /**
   * Exact transition counts, `conditionCount * classCount * classCount` rows: row
   * `(c * classCount + from) * classCount + to` counts transitions from class `from` at period `t`
   * to class `to` at period `t + periodLag` among rows whose condition class at `t` is `c`.
   */
  counts: GraphDataView<'uint32'>;
  /**
   * Optional row-normalized probabilities, same layout as `counts`: `counts / rowTotal`, and 0 for
   * a row with no transitions.
   */
  probabilities?: GraphDataView<'float32'>;
  /** Optional transitions out of each `(condition, from)` state, `conditionCount * classCount` rows. */
  rowTotals?: GraphDataView<'uint32'>;
  /**
   * Optional single row counting row-period pairs that were not counted: masked rows and any pair
   * whose classes or condition class are out of range (for example NaN or masked classes).
   */
  ignored?: GraphDataView<'uint32'>;
};

/**
 * Properties for {@link GPUTransitionMatrix}.
 *
 * Topology (new graph): the row count, `periodCount`, `periodLag`, `classCount`, `conditionCount`
 * and which optional views exist. Per-frame: the contents of `classes`, `conditionClasses` and `mask`.
 */
export type GPUTransitionMatrixProps = {
  /** Prefix for generated node IDs. Defaults to `'transition-matrix'`. */
  id?: string;
  /**
   * Class per row and period, period-major: period `t` of row `i` is at `t * rowCount + i`.
   * Length `rowCount * periodCount`; the row (location) count is derived from it. Values at or
   * above `classCount` (such as `0xffffffff`) are not counted.
   */
  classes: GraphDataView<'uint32'>;
  /** Number of periods, at least `periodLag + 1`. */
  periodCount: number;
  /** Number of classes `K`, 1 to 65,535 (dense count bindings must fit the device; diagnostics retain 64). */
  classCount: number;
  /** Periods between the two ends of a transition. Defaults to 1. */
  periodLag?: number;
  /**
   * Optional class used to condition the counts, same layout as `classes`: the transition from
   * period `t` is counted in the slice of `conditionClasses[t * rowCount + i]`. Values at or above
   * `conditionCount` are not counted.
   */
  conditionClasses?: GraphDataView<'uint32'>;
  /** Number of condition classes `C`. Defaults to 1 (and must be 1 without `conditionClasses`). */
  conditionCount?: number;
  /** Optional row selection (`rowCount` entries): zero rows are skipped in every period. */
  mask?: GraphDataView<'uint32'>;
  /**
   * Compile-time. A `(condition, from)` state with fewer transitions than this is counted in
   * `output.stateSparsity`. Defaults to 5.
   */
  minimumTransitions?: number;
  /** Caller-owned outputs. */
  output: GPUTransitionMatrixOutput;
};

/** Validates all declared transition output shapes without allocating graph stages. @internal */
export function validateTransitionMatrixOutput(
  id: string,
  output: GPUTransitionMatrixOutput,
  classCount: number,
  conditionCount: number,
  minimumTransitions?: number
): GPUTransitionDiagnostics | undefined {
  const buffers = [
    output.counts,
    output.probabilities,
    output.rowTotals,
    output.ignored,
    output.homogeneity,
    output.steadyStates,
    output.stateSparsity,
    output.status?.converged
  ]
    .filter(view => view !== undefined)
    .map(view => view.buffer);
  if (new Set(buffers).size !== buffers.length) {
    throw new Error(`${id} outputs must use separate buffers`);
  }
  const cellCount = conditionCount * classCount * classCount;
  validateMaximumCount(
    id,
    'conditionCount * classCount * classCount',
    cellCount,
    TRANSITION_MATRIX_MAXIMUM_COUNT
  );
  validateAnalysisIndexView(output.counts, `${id} output.counts`);
  if (output.counts.length < cellCount) {
    throw new Error(`${id} output.counts is too short`);
  }
  if (output.probabilities) {
    validateSinglePackedView(output.probabilities, ['float32'], `${id} output.probabilities`);
    if (output.probabilities.length < cellCount) {
      throw new Error(`${id} output.probabilities is too short`);
    }
  }
  if (output.rowTotals) {
    validateAnalysisIndexView(output.rowTotals, `${id} output.rowTotals`);
    if (output.rowTotals.length < conditionCount * classCount) {
      throw new Error(`${id} output.rowTotals is too short`);
    }
  }
  if (output.ignored) {
    validateAnalysisIndexView(output.ignored, `${id} output.ignored`);
    if (output.ignored.length < 1) {
      throw new Error(`${id} output.ignored must hold one row`);
    }
  }
  return output.homogeneity ||
    output.steadyStates ||
    output.stateSparsity ||
    output.status?.converged
    ? new GPUTransitionDiagnostics({
        id: `${id}-diagnostics`,
        counts: output.counts,
        classCount,
        conditionCount,
        minimumTransitions,
        output: {
          homogeneity: output.homogeneity,
          steadyStates: output.steadyStates,
          stateSparsity: output.stateSparsity,
          status: output.status
        }
      })
    : undefined;
}

/** Device-independent topology checks shared with composed Markov producers. @internal */
export function validateTransitionMatrixSettings(
  id: string,
  props: {
    periodLag?: number;
    periodCount: number;
    classCount: number;
    conditionCount?: number;
  },
  rows: number
): void {
  const periodLag = props.periodLag ?? 1;
  const conditionCount = props.conditionCount ?? 1;
  validateCapacity(id, 'periodLag', periodLag);
  validateCapacity(id, 'periodCount', props.periodCount, periodLag + 1);
  validateCapacity(
    id,
    'classCount',
    props.classCount,
    1,
    GPU_TRANSITION_MATRIX_MAXIMUM_CLASS_COUNT
  );
  validateCapacity(id, 'conditionCount', conditionCount);
  validateMaximumCount(
    id,
    'conditionCount * classCount * classCount',
    conditionCount * props.classCount ** 2,
    TRANSITION_MATRIX_MAXIMUM_COUNT
  );
  validateMaximumCount(
    id,
    'rowCount * (periodCount - periodLag)',
    rows * (props.periodCount - periodLag),
    TRANSITION_MATRIX_MAXIMUM_COUNT
  );
  validateMaximumCount(
    id,
    'classes.length',
    rows * props.periodCount,
    TRANSITION_MATRIX_MAXIMUM_COUNT
  );
}

/**
 * Exact class transition counts across periods (giddy `Markov`): how many locations moved from
 * class `a` at period `t` to class `b` at period `t + periodLag`, summed over all `t`, with
 * row-normalized probabilities.
 *
 * Counts are exact `uint32` integer atomics, independent of dispatch order, so a time slider can
 * recompute them each frame with no drift. With `conditionClasses` the counts are split by the
 * condition's class at the start of each transition, which is the spatial Markov of Rey (2001)
 * (see {@link GPUSpatialMarkov}). Probabilities are the f32 quotient of two exact counts.
 *
 * Transitions are counted for `t = 0 .. periods - periodLag - 1`. The matrix is the maximum
 * likelihood estimate of the Markov transition probabilities, `p_ab = n_ab / n_a`.
 *
 * Optional diagnostics (see {@link GPUTransitionDiagnostics}): `output.homogeneity` (chi-square
 * and likelihood-ratio tests that the conditional matrices equal the pooled one, giddy `Q`, `LR`,
 * `dof_hom`; needs conditions), `output.steadyStates` (ergodic distribution of the pooled chain
 * and of each conditional chain, NaN where not ergodic), `output.stateSparsity` (states with fewer
 * than `minimumTransitions` transitions, default 5) and `output.status.converged`. Probabilities
 * of a state without transitions stay 0, so check `rowTotals` or `stateSparsity` before reading
 * a conditional matrix.
 */
export class GPUTransitionMatrix implements GPUCommandNodeProducer {
  /** Prefix for every node ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props: GPUTransitionMatrixProps;
  /** Resolved condition class count. */
  readonly conditionCount: number;
  /** Resolved period lag. */
  readonly periodLag: number;
  /** Rows (locations) per period, `classes.length / periodCount`. */
  readonly rowCount: number;

  constructor(inputProps: GPUTransitionMatrixProps) {
    const {output: inputOutput, ...construction} = inputProps;
    const {status, ...outputFields} = inputOutput;
    const id = construction.id ?? 'transition-matrix';
    const props = {
      ...construction,
      output: {
        ...outputFields,
        status: status ? captureWritableStatusFields(id, status, ['converged']) : undefined
      }
    };
    this.id = id;
    this.props = props;
    this.periodLag = props.periodLag ?? 1;
    this.conditionCount = props.conditionCount ?? 1;
    const {periodCount, classCount, output} = props;
    validateTransitionMatrixSettings(id, props, props.classes.length / periodCount);
    if (!props.conditionClasses && this.conditionCount !== 1) {
      throw new Error(`${id} conditionCount needs conditionClasses`);
    }
    validateAnalysisIndexView(props.classes, `${id} classes`);
    const rows = props.classes.length / periodCount;
    if (!Number.isInteger(rows) || rows < 1) {
      throw new Error(`${id} classes length must be a multiple of periodCount`);
    }
    this.rowCount = rows;
    if (props.conditionClasses) {
      validateAnalysisIndexView(props.conditionClasses, `${id} conditionClasses`);
      if (props.conditionClasses.length !== rows * periodCount) {
        throw new Error(`${id} conditionClasses length must equal classes length`);
      }
    }
    if (props.mask) {
      validateAnalysisIndexView(props.mask, `${id} mask`);
      if (props.mask.length !== rows) {
        throw new Error(`${id} mask length must equal the row count`);
      }
    }
    this.diagnostics = validateTransitionMatrixOutput(
      id,
      output,
      classCount,
      this.conditionCount,
      props.minimumTransitions
    );
    const outputs = [
      output.counts,
      output.probabilities,
      output.rowTotals,
      output.ignored,
      output.homogeneity,
      output.steadyStates,
      output.stateSparsity,
      output.status?.converged
    ];
    validateGraphOutputsDisjointFromInputs(id, outputs, [
      props.classes,
      props.conditionClasses,
      props.mask
    ]);
  }

  /** Diagnostics producer when any diagnostic output is requested. */
  private readonly diagnostics: GPUTransitionDiagnostics | undefined;

  /** Returns `clear`, `count` and, when requested, `normalize` and diagnostics nodes in order. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, conditionCount, periodLag, rowCount: rows} = this;
    const {classes, conditionClasses, mask, output, periodCount: periods, classCount} = props;
    validateGraphViewsBelongToGraph(id, graph, [
      classes,
      conditionClasses,
      mask,
      output.counts,
      output.probabilities,
      output.rowTotals,
      output.ignored,
      output.homogeneity,
      output.steadyStates,
      output.stateSparsity,
      output.status?.converged
    ]);
    validateGraphChunkBindingRanges(graph, id, {
      classes,
      conditionClasses,
      mask,
      ...Object.fromEntries(
        getGraphOutputViews({...output, status: {converged: output.status?.converged}}).map(
          (view, index) => [`output[${index}]`, view]
        )
      )
    });
    if (output.steadyStates)
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        'diagnostic chainWork',
        (conditionCount > 1 ? conditionCount + 1 : 1) * classCount * classCount * 4,
        'reduce conditionCount or classCount'
      );
    const cellCount = conditionCount * classCount * classCount;
    const stateCount = conditionCount * classCount;
    const constants = `const ROWS: u32 = ${rows}u;
const CLASSES: u32 = ${classCount}u;
const CONDITIONS: u32 = ${conditionCount}u;
const CELLS: u32 = ${cellCount}u;`;
    const transitions = rows * (periods - periodLag);
    // Workgroup-privatised histogram: every workgroup counts a tile of transitions in shared
    // memory and flushes its non-zero cells with one global atomic each, instead of one global
    // atomic per transition on a handful of hot cells. Counts stay exact integers.
    const privatized = cellCount + 1 <= MAXIMUM_PRIVATE_CELLS;
    const countBindings = [
      {name: 'classes', view: classes, type: 'u32' as const, access: 'read' as const},
      ...(conditionClasses
        ? [
            {
              name: 'conditions',
              view: conditionClasses,
              type: 'u32' as const,
              access: 'read' as const
            }
          ]
        : []),
      ...(mask ? [{name: 'mask', view: mask, type: 'u32' as const, access: 'read' as const}] : []),
      {
        name: 'counts',
        view: output.counts,
        type: 'atomic<u32>' as const,
        access: 'read_write' as const
      },
      ...(output.ignored
        ? [
            {
              name: 'ignored',
              view: output.ignored,
              type: 'atomic<u32>' as const,
              access: 'read_write' as const
            }
          ]
        : [])
    ];
    // Why not `GPUGroupAggregation` (count) or `GPUHistogram`: both need a separate key-compute
    // pass, a `CELLS + 1` transient output and a copy-out to `counts` and `ignored`, for the same
    // pass count and the same workgroup-tile path. The key is computed in this kernel instead.
    const createPrivateCountNode = () =>
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-count`,
        operation: OPERATION,
        variant: 'count-private',
        bindings: countBindings,
        invocationCount: Math.ceil(transitions / PRIVATE_ITEMS_PER_INVOCATION),
        workgroupSize: COUNT_WORKGROUP_SIZE,
        guardIndex: false,
        declarations: `${constants}
const TRANSITIONS: u32 = ${transitions}u;
const ITEMS: u32 = ${PRIVATE_ITEMS_PER_INVOCATION}u;
const TILE_SIZE: u32 = ${COUNT_WORKGROUP_SIZE}u;
// Slot CELLS counts the transitions that are not counted.
var<workgroup> tile: array<atomic<u32>, ${cellCount + 1}>;`,
        body: `for (var cell = localInvocationIndex; cell <= CELLS; cell += TILE_SIZE) {
    atomicStore(&tile[cell], 0u);
  }
  workgroupBarrier();
  let tileStart = (index - localInvocationIndex) * ITEMS;
  for (var item = 0u; item < ITEMS; item++) {
    let transition = tileStart + item * TILE_SIZE + localInvocationIndex;
    if (transition < TRANSITIONS) {
      let period = transition / ROWS;
      let row = transition - period * ROWS;
      let fromClass = classes[classesOffset + transition];
      let toClass = classes[classesOffset + transition + ${periodLag}u * ROWS];
      let condition = ${conditionClasses ? 'conditions[conditionsOffset + transition]' : '0u'};
      let selected = ${mask ? 'mask[maskOffset + row] != 0u' : 'true'};
      if (selected && fromClass < CLASSES && toClass < CLASSES && condition < CONDITIONS) {
        atomicAdd(&tile[(condition * CLASSES + fromClass) * CLASSES + toClass], 1u);
      } else {
        atomicAdd(&tile[CELLS], 1u);
      }
    }
  }
  workgroupBarrier();
  for (var cell = localInvocationIndex; cell <= CELLS; cell += TILE_SIZE) {
    let value = atomicLoad(&tile[cell]);
    if (value > 0u) {
      if (cell < CELLS) {
        atomicAdd(&counts[countsOffset + cell], value);
      } else {
        ${output.ignored ? 'atomicAdd(&ignored[ignoredOffset], value);' : ''}
      }
    }
  }`
      });
    const nodes: GPUCommandNode<Parameters>[] = [
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-clear`,
        operation: OPERATION,
        variant: 'clear',
        bindings: [
          {name: 'counts', view: output.counts, type: 'u32', access: 'read_write'},
          ...(output.ignored
            ? [
                {
                  name: 'ignored',
                  view: output.ignored,
                  type: 'u32' as const,
                  access: 'read_write' as const
                }
              ]
            : [])
        ],
        invocationCount: cellCount,
        declarations: constants,
        body: `counts[countsOffset + index] = 0u;
  ${output.ignored ? 'if (index == 0u) { ignored[ignoredOffset] = 0u; }' : ''}`
      }),
      privatized
        ? createPrivateCountNode()
        : createWGSLKernelNode<Parameters>(graph, {
            id: `${id}-count`,
            operation: OPERATION,
            variant: 'count',
            bindings: [
              {name: 'classes', view: classes, type: 'u32', access: 'read'},
              ...(conditionClasses
                ? [
                    {
                      name: 'conditions',
                      view: conditionClasses,
                      type: 'u32' as const,
                      access: 'read' as const
                    }
                  ]
                : []),
              ...(mask
                ? [{name: 'mask', view: mask, type: 'u32' as const, access: 'read' as const}]
                : []),
              {name: 'counts', view: output.counts, type: 'atomic<u32>', access: 'read_write'},
              ...(output.ignored
                ? [
                    {
                      name: 'ignored',
                      view: output.ignored,
                      type: 'atomic<u32>' as const,
                      access: 'read_write' as const
                    }
                  ]
                : [])
            ],
            invocationCount: rows * (periods - periodLag),
            declarations: constants,
            body: `let period = index / ROWS;
  let row = index - period * ROWS;
  let fromClass = classes[classesOffset + index];
  let toClass = classes[classesOffset + index + ${periodLag}u * ROWS];
  let condition = ${conditionClasses ? 'conditions[conditionsOffset + index]' : '0u'};
  let selected = ${mask ? 'mask[maskOffset + row] != 0u' : 'true'};
  if (selected && fromClass < CLASSES && toClass < CLASSES && condition < CONDITIONS) {
    atomicAdd(&counts[countsOffset + (condition * CLASSES + fromClass) * CLASSES + toClass], 1u);
  } else {
    ${output.ignored ? 'atomicAdd(&ignored[ignoredOffset], 1u);' : ''}
  }`
          })
    ];
    if (output.probabilities || output.rowTotals) {
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-normalize`,
          operation: OPERATION,
          variant: 'normalize',
          bindings: [
            {name: 'counts', view: output.counts, type: 'u32', access: 'read'},
            ...(output.probabilities
              ? [
                  {
                    name: 'probabilities',
                    view: output.probabilities,
                    type: 'f32' as const,
                    access: 'read_write' as const
                  }
                ]
              : []),
            ...(output.rowTotals
              ? [
                  {
                    name: 'rowTotals',
                    view: output.rowTotals,
                    type: 'u32' as const,
                    access: 'read_write' as const
                  }
                ]
              : [])
          ],
          invocationCount: stateCount,
          declarations: constants,
          body: `var total = 0u;
  for (var to = 0u; to < CLASSES; to++) {
    total += counts[countsOffset + index * CLASSES + to];
  }
  for (var to = 0u; to < CLASSES; to++) {
    ${
      output.probabilities
        ? `probabilities[probabilitiesOffset + index * CLASSES + to] = select(0.0, f32(counts[countsOffset + index * CLASSES + to]) / f32(total), total > 0u);`
        : ''
    }
  }
  ${output.rowTotals ? 'rowTotals[rowTotalsOffset + index] = total;' : ''}`
        })
      );
    }
    if (this.diagnostics) {
      nodes.push(...this.diagnostics.getCommandNodes(graph));
    }
    return nodes;
  }
}
