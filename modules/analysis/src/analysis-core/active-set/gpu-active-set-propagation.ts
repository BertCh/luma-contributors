// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {validateWritableImportHandles} from '../counter-random-stream/validate-writable-import-handles';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../kernels/construction-snapshot';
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
} from '../kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../kernels/graph-chunk-dispatch';
import {createWGSLKernelNode, getWGSLKernelBinding} from '../kernels/wgsl-kernel-nodes';
import {
  ACTIVE_SET_ITERATION_STATUS_FIELDS as STATUS_FIELDS,
  createGPUActiveSetIterations,
  getActiveSetIterationNodeCount,
  type GPUActiveSetDispatchMode,
  type GPUActiveSetIterationStatus
} from './active-set-iterations';
import {
  EXPAND_PROPAGATION_DECLARATIONS,
  EXPAND_PROPAGATION_WGSL,
  INITIALIZE_PROPAGATION_WGSL
} from './active-set-propagation-kernels';
import {
  MAXIMUM_ACTIVE_SET_PROPAGATION_ITERATIONS,
  MAXIMUM_ACTIVE_SET_ROW_COUNT
} from './active-set-parameters';

const OPERATION = 'active-set-propagation';

export type GPUActiveSetPropagationDispatchMode = GPUActiveSetDispatchMode;

/** Propagation visits each active cell once, so activeCellCount counts distinct cells here. */
export type GPUActiveSetPropagationStatus = GPUActiveSetIterationStatus;

export type GPUActiveSetPropagationOutput = {
  /** Seed = 0, front discovered on round k = k (one-based); blocked or unreached = 0xffffffff. */
  arrivalIterations: GraphDataView<'uint32'>;
  /** Optional frontier size for each budgeted round, including zeros after the frontier empties. */
  activeCounts?: GraphDataView<'uint32'>;
  status: GPUActiveSetPropagationStatus;
};

export type GPUActiveSetPropagationProps = {
  id?: string;
  /** Shape of a row-major index grid with four-connected neighbors. */
  grid: {width: number; height: number};
  /** Nonzero allows a cell to be seeded and propagated into. */
  mask: GraphDataView<'uint32'>;
  /** Initial occupied cells. Nonzero is a seed where mask is also nonzero. */
  seedMask: GraphDataView<'uint32'>;
  maximumIterations: number;
  /** Defaults to active-set. Adaptive uses whole-grid rounds at two-thirds occupancy or higher. */
  dispatchMode?: GPUActiveSetPropagationDispatchMode;
  output: GPUActiveSetPropagationOutput;
};

/**
 * Demonstrates bounded active-set propagation on an index grid. A cell activates as soon as
 * two distinct horizontal or vertical neighbors have activated in previous rounds. Activations
 * persist and a cell contributes in exactly one round, starting with the seeds. The work queue
 * is stable for seeds and unordered thereafter. All dispatch sizes and exit status stay on GPU.
 *
 * `converged` is one when the last frontier is empty. A nonempty frontier at the budget is
 * published as partial arrivals with `iterationLimitReached = 1`, even if it would add no cells.
 * Compile-time: id, grid, maximumIterations, dispatchMode and all view shapes and bindings.
 * Per-frame: contents of mask and seedMask.
 */
export class GPUActiveSetPropagation implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: Readonly<GPUActiveSetPropagationProps>;
  readonly cellCount: number;
  readonly estimatedCommandNodeCount: number;
  private readonly boundViews: Readonly<Record<string, GraphDataView | undefined>>;

  constructor(inputProps: GPUActiveSetPropagationProps) {
    const fields = captureConstructionFields(inputProps, [
      'id',
      'grid',
      'mask',
      'seedMask',
      'maximumIterations',
      'dispatchMode',
      'output'
    ]);
    const id = fields.id ?? OPERATION;
    const identity = {id, contributor: OPERATION};
    const {mask, seedMask, maximumIterations, dispatchMode = 'active-set'} = fields;
    validateRequirement(
      id,
      fields.grid && typeof fields.grid === 'object',
      'grid must provide width and height'
    );
    const grid = captureConstructionFields(fields.grid, ['width', 'height']);
    validateCapacity(id, 'grid.width', grid.width, 1, MAXIMUM_ACTIVE_SET_ROW_COUNT);
    validateCapacity(id, 'grid.height', grid.height, 1, MAXIMUM_ACTIVE_SET_ROW_COUNT);
    const cellCount = grid.width * grid.height;
    validateMaximumCount(id, 'grid cellCount', cellCount, MAXIMUM_ACTIVE_SET_ROW_COUNT);
    validateCapacity(
      id,
      'maximumIterations',
      maximumIterations,
      0,
      MAXIMUM_ACTIVE_SET_PROPAGATION_ITERATIONS
    );
    validateRequirement(
      id,
      dispatchMode === 'active-set' || dispatchMode === 'adaptive' || dispatchMode === 'whole-grid',
      'dispatchMode must be active-set, adaptive, or whole-grid'
    );
    validateRequirement(
      id,
      fields.output && typeof fields.output === 'object',
      'output must provide arrivalIterations and status'
    );
    const outputFields = captureConstructionFields(fields.output, [
      'arrivalIterations',
      'activeCounts',
      'status'
    ]);
    validateRequirement(
      id,
      outputFields.status && typeof outputFields.status === 'object',
      'output.status must provide iteration and work counts'
    );
    const output = Object.freeze({
      ...outputFields,
      status: captureWritableStatusFields(identity, outputFields.status, STATUS_FIELDS)
    });
    const {arrivalIterations, activeCounts, status} = output;
    const inputs = {mask, seedMask};
    for (const [path, view] of Object.entries({
      ...inputs,
      'output.arrivalIterations': arrivalIterations
    })) {
      validateSinglePackedView(view, ['uint32'], identity, path);
      validateViewLength(identity, path, view, cellCount);
    }
    if (activeCounts !== undefined) {
      validateSinglePackedView(activeCounts, ['uint32'], identity, 'output.activeCounts');
      validateViewLength(identity, 'output.activeCounts', activeCounts, maximumIterations);
    }
    const statusViews: Record<string, GraphDataView> = {};
    for (const name of STATUS_FIELDS) {
      const path = `output.status.${name}`;
      const view = status[name];
      validateSinglePackedView(view, ['uint32'], identity, path);
      validateViewLength(identity, path, view, 1);
      statusViews[path] = view;
    }
    const outputViews = {
      'output.arrivalIterations': arrivalIterations,
      'output.activeCounts': activeCounts,
      ...statusViews
    };
    validateGraphOutputsDisjointFromInputs(id, outputViews, inputs);
    validateWritableImportHandles(id, outputViews, inputs);
    validateDisjointWritableViews(id, outputViews, {separateDispatches: true});
    validateDisjointWritableViews(id, statusViews, {strictAlignedBindings: true});
    const boundViews = {
      ...inputs,
      ...outputViews,
      'output.activeCounts': maximumIterations > 0 ? activeCounts : undefined
    };
    for (const [path, view] of Object.entries(boundViews)) {
      if (!view) continue;
      validateRequirement(
        id,
        (view.buffer.usage & Buffer.STORAGE) !== 0,
        `${path} buffer usage must include Buffer.STORAGE`
      );
    }
    const estimatedCommandNodeCount = 1 + getActiveSetIterationNodeCount(maximumIterations);
    validateCommandNodeBudget(id, estimatedCommandNodeCount);
    this.id = id;
    this.props = Object.freeze({...fields, grid, dispatchMode, output});
    this.cellCount = cellCount;
    this.estimatedCommandNodeCount = estimatedCommandNodeCount;
    this.boundViews = Object.freeze(boundViews);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, cellCount, props} = this;
    const {grid, mask, seedMask, output, maximumIterations, dispatchMode} = props;
    validateGraphViewsBelongToGraph(id, graph, [output.activeCounts]);
    validateGraphChunkBindingRanges(graph, id, this.boundViews);
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'frontier scratch',
      4 * cellCount,
      'reduce grid cellCount'
    );
    const seedFlags = createTransientView(graph, `${id}-seed-flags`, 'uint32', cellCount);
    const neighborCounts = createTransientView(graph, `${id}-neighbor-counts`, 'uint32', cellCount);
    return [
      createWGSLKernelNode(graph, {
        id: `${id}-initialize`,
        operation: OPERATION,
        variant: 'initialize-front',
        invocationCount: cellCount,
        bindings: [
          getWGSLKernelBinding('mask', mask),
          getWGSLKernelBinding('seedMask', seedMask),
          getWGSLKernelBinding('seedFlags', seedFlags, 'read_write'),
          getWGSLKernelBinding('arrivalIterations', output.arrivalIterations, 'read_write'),
          getWGSLKernelBinding('neighborCounts', neighborCounts, 'read_write')
        ],
        body: INITIALIZE_PROPAGATION_WGSL
      }),
      ...createGPUActiveSetIterations(graph, {
        id,
        seedMask: seedFlags,
        maximumIterations,
        dispatchMode,
        output,
        expansion: {
          bindings: [
            getWGSLKernelBinding('mask', mask),
            getWGSLKernelBinding('neighborCounts', neighborCounts, 'atomic'),
            getWGSLKernelBinding('arrivalIterations', output.arrivalIterations, 'atomic')
          ],
          declarations: EXPAND_PROPAGATION_DECLARATIONS,
          constants: {GRID_WIDTH: grid.width, GRID_HEIGHT: grid.height},
          // A cell discovered in this dispatch carries nextIteration. Only the preceding
          // arrival round contributes, even if discovery and inspection happen concurrently.
          wholeGridPredicate:
            'atomicLoad(&arrivalIterations[arrivalIterationsOffset + activeRow]) == nextIteration - 1u',
          body: EXPAND_PROPAGATION_WGSL
        }
      })
    ];
  }
}
