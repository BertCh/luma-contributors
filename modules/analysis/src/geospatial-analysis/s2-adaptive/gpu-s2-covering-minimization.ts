// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {
  GPUApproximationStatusPort,
  GPUCardinalityPort,
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort,
  GPUOverflowStatusPort,
  GPUStatusScalar
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {S2CoveringMinimizationOptions} from './cpu-s2-covering-minimization-operation';
import {
  getS2CoveringMinimizationCommandNodeCount,
  getS2CoveringMinimizationCommandNodes
} from './s2-covering-minimization-nodes';
import {
  S2_COVERING_MINIMIZATION_STATUS_FIELDS,
  validateGPUS2CoveringMinimizationOptions
} from './s2-covering-minimization-parameters';

/** Each field is a caller-owned, one-row `uint32` view. */
export type GPUS2CoveringMinimizationStatus = Required<
  GPUCardinalityPort &
    GPUOverflowStatusPort &
    GPUCompletenessStatusPort &
    GPUApproximationStatusPort &
    GPUInvalidStatusPort
> & {
  /** One for nonzero producer status, unequal counts, or a written count above inputCapacity. */
  inputIncomplete: GPUStatusScalar;
};

export type GPUS2CoveringMinimizationOutput = {
  /** Ascending nonoverlapping uint32x2 low/high CellIds, zero-padded to maximumCellCount. */
  cells: GraphDataView<'uint32x2'>;
  /** `complete` certifies a valid, untruncated result. `approximation` marks exterior promotion. */
  status: GPUS2CoveringMinimizationStatus;
};

export type GPUS2CoveringMinimizationProps = S2CoveringMinimizationOptions & {
  input: {
    /** Exactly inputCapacity packed uint32x2 low/high CellIds. Only the written prefix is used. */
    cells: GraphDataView<'uint32x2'>;
    /** One uint32x2 row [written, required] from the S2 cover producer. */
    counts: GraphDataView<'uint32x2'>;
    /** One legacy S2 cover status word. Zero signals success. */
    status: GraphDataView<'uint32'>;
  };
  output: GPUS2CoveringMinimizationOutput;
};

/**
 * GPU-resident counterpart of CPUS2CoveringMinimizationOperation for one supplied S2 cell union.
 * Normalizes the union exactly, then in exterior mode promotes the deepest multi-cell group,
 * breaking ties by ascending parent ID and absorbing any resulting exact sibling quartets before
 * checking the cell budget again. Interior mode only normalizes. No coordinates are read.
 *
 * Reference tier: GPU sort and publication flank one ordered lane over at most 4096 input rows
 * and 30 parent levels. Prefer CPUS2CoveringMinimizationOperation when the input is on the CPU.
 * Compile-time: id, inputCapacity, maximumCellCount, minimumLevel, mode and packed view layouts.
 * Per-frame: input view contents. No readback is needed to decide when coarsening stops.
 */
export class GPUS2CoveringMinimization implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: ReturnType<typeof validateGPUS2CoveringMinimizationOptions> &
    Pick<GPUS2CoveringMinimizationProps, 'input' | 'output'>;

  constructor(props: GPUS2CoveringMinimizationProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'inputCapacity',
      'maximumCellCount',
      'minimumLevel',
      'mode',
      'input',
      'output'
    ]);
    const options = validateGPUS2CoveringMinimizationOptions(captured);
    const {id, inputCapacity, maximumCellCount} = options;
    validateRequirement(
      id,
      captured.input != null && typeof captured.input === 'object',
      'input must contain cells, counts and status'
    );
    validateRequirement(
      id,
      captured.output != null && typeof captured.output === 'object',
      'output must contain cells and status'
    );
    const input = captureConstructionFields(captured.input, ['cells', 'counts', 'status']);
    const output = captureConstructionFields(captured.output, ['cells', 'status']);
    validateRequirement(
      id,
      output.status != null && typeof output.status === 'object',
      'output.status must contain seven scalar views'
    );
    const status = captureWritableStatusFields(
      id,
      output.status,
      S2_COVERING_MINIMIZATION_STATUS_FIELDS
    );
    for (const [name, view, format, length] of [
      ['input.cells', input.cells, 'uint32x2', inputCapacity],
      ['input.counts', input.counts, 'uint32x2', 1],
      ['input.status', input.status, 'uint32', 1],
      ['output.cells', output.cells, 'uint32x2', maximumCellCount]
    ] as const) {
      validateSinglePackedView(view, [format], `${id} ${name}`);
      validateViewLength(id, name, view, length);
    }
    for (const field of S2_COVERING_MINIMIZATION_STATUS_FIELDS) {
      const name = `output.status.${field}`;
      validateSinglePackedView(status[field], ['uint32'], `${id} ${name}`);
      validateViewLength(id, name, status[field], 1);
    }
    const statusViews = Object.fromEntries(
      S2_COVERING_MINIMIZATION_STATUS_FIELDS.map(field => [`output.status.${field}`, status[field]])
    );
    const outputs = {
      'output.cells': maximumCellCount > 0 ? output.cells : undefined,
      ...statusViews
    };
    validateDisjointWritableViews(id, statusViews, {strictAlignedBindings: true});
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    validateGraphOutputsDisjointFromInputs(id, outputs, {
      'input.cells': input.cells,
      'input.counts': input.counts,
      'input.status': input.status
    });
    this.id = id;
    this.estimatedCommandNodeCount = getS2CoveringMinimizationCommandNodeCount(
      inputCapacity,
      maximumCellCount
    );
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.props = Object.freeze({
      ...options,
      input,
      output: Object.freeze({cells: output.cells, status})
    });
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    return getS2CoveringMinimizationCommandNodes(graph, this.props);
  }
}
