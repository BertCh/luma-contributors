// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getColumnComponentsTileCounts} from './column-components-parameters';
import {
  COLUMN_MOMENT_WGSL,
  getColumnMomentStorageWGSL,
  getColumnPairWGSL,
  getReadColumnMomentWGSL
} from './column-components-wgsl';
import {
  createColumnMomentNodes,
  validateColumnComponentView,
  validateColumnMomentInputs
} from './column-moment-nodes';

/** Caller-owned square, symmetric row-major matrices, each of length `columnCount²`. */
export type GPUColumnCorrelationOutput = {
  /** Pearson correlation. NaN when fewer than two observations or either column is constant. */
  correlation: GraphDataView<'float32'>;
  /** Exact count of observations in the intersection of the two columns' valid rows. */
  pairCounts: GraphDataView<'uint32'>;
  /** One for a defined correlation, zero otherwise. */
  validity: GraphDataView<'uint32'>;
};

export type GPUColumnCorrelationProps = {
  /** Prefix for graph nodes and scratch. Defaults to 'column-correlation'. */
  id?: string;
  /** Packed observations, row-major `row * columnCount + column`. */
  values: GraphDataView<'float32'>;
  /** Number of columns, from 1 to 16. */
  columnCount: number;
  /** Optional packed uint32 cell mask, same shape as values. Zero excludes the cell. */
  mask?: GraphDataView<'uint32'>;
  output: GPUColumnCorrelationOutput;
};

/**
 * Pearson correlation with pairwise deletion of masked or nonfinite cells. A nonconstant
 * diagonal with at least two observations is exactly one. Each off-diagonal uses its own
 * intersection and means, so the correlation matrix can be indefinite.
 *
 * Per-frame: view contents. Compile-time: row and column counts and mask presence.
 * Supports up to 1,048,576 rows of packed float32 data. Tiles and pairwise co-moments are
 * reduced in fixed order. Outputs must be disjoint from the inputs and one another.
 * Normalized subnormal samples and subnormal scatter terms can flush to zero on the device.
 */
export class GPUColumnCorrelation implements GPUCommandNodeProducer {
  readonly id: string;
  readonly rowCount: number;
  readonly estimatedCommandNodeCount: number;
  private readonly props: Readonly<GPUColumnCorrelationProps>;
  private readonly tileCounts: readonly number[];

  constructor(props: GPUColumnCorrelationProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'values',
      'columnCount',
      'mask',
      'output'
    ]);
    const id = captured.id ?? 'column-correlation';
    const output =
      captured.output &&
      captureConstructionFields(captured.output, ['correlation', 'pairCounts', 'validity']);
    this.id = id;
    this.props = Object.freeze({...captured, output});
    this.rowCount = validateColumnMomentInputs(id, this.props);
    const square = captured.columnCount ** 2;
    validateColumnComponentView(id, 'output.correlation', output?.correlation, ['float32'], square);
    validateColumnComponentView(id, 'output.pairCounts', output?.pairCounts, ['uint32'], square);
    validateColumnComponentView(id, 'output.validity', output?.validity, ['uint32'], square);
    validateDisjointWritableViews(id, output);
    validateGraphOutputsDisjointFromInputs(id, output, {
      values: captured.values,
      mask: captured.mask
    });
    this.tileCounts = this.rowCount === 0 ? [] : getColumnComponentsTileCounts(this.rowCount);
    this.estimatedCommandNodeCount = 2 * this.tileCounts.length + 1;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, rowCount, tileCounts, props} = this;
    const {values, mask, columnCount, output} = props;
    const operation = 'GPUColumnCorrelation';
    const outputBindings = [
      getWGSLKernelBinding('correlation', output.correlation, 'read_write'),
      getWGSLKernelBinding('pairCounts', output.pairCounts, 'read_write'),
      getWGSLKernelBinding('validity', output.validity, 'read_write')
    ];
    if (rowCount === 0) {
      validateGraphViewsBelongToGraph(id, graph, [values, mask]);
      validateGraphChunkBindingRanges(graph, id, output);
      return [
        createWGSLKernelNode(graph, {
          id: `${id}-correlation`,
          operation,
          invocationCount: output.correlation.length,
          bindings: outputBindings,
          declarations: GET_NAN_WGSL,
          body: /* wgsl */ `
correlation[correlationOffset + index] = getNaN();
pairCounts[pairCountsOffset + index] = 0u;
validity[validityOffset + index] = 0u;`
        })
      ];
    }
    validateGraphChunkBindingRanges(graph, id, {values, mask, ...output});
    const {nodes, moments, pairCount} = createColumnMomentNodes(
      graph,
      id,
      operation,
      props,
      rowCount,
      tileCounts,
      false
    );
    return [
      ...nodes,
      createWGSLKernelNode(graph, {
        id: `${id}-correlation`,
        operation,
        invocationCount: pairCount,
        bindings: [getWGSLKernelBinding('moments', moments), ...outputBindings],
        declarations:
          getColumnPairWGSL(columnCount) +
          COLUMN_MOMENT_WGSL +
          getColumnMomentStorageWGSL(columnCount, false) +
          getReadColumnMomentWGSL('moments') +
          GET_NAN_WGSL +
          /* wgsl */ `
fn writeCorrelation(index: u32, coefficient: f32, count: u32, valid: u32) {
  correlation[correlationOffset + index] = coefficient;
  pairCounts[pairCountsOffset + index] = count;
  validity[validityOffset + index] = valid;
}`,
        body: /* wgsl */ `
let columns = getColumnPair(index);
let moment = readColumnMoment(index);
let valid = moment.count >= 2.0 && moment.scatter.x > 0.0 && moment.scatter.y > 0.0;
var coefficient = getNaN();
if (valid) {
  if (columns.x == columns.y) {
    coefficient = 1.0;
  } else {
    coefficient = clamp(moment.scatter.z / sqrt(moment.scatter.x) / sqrt(moment.scatter.y), -1.0, 1.0);
  }
}
let validWord = select(0u, 1u, valid);
writeCorrelation(columns.x * COLUMN_COUNT + columns.y, coefficient, u32(moment.count), validWord);
if (columns.x != columns.y) {
  writeCorrelation(columns.y * COLUMN_COUNT + columns.x, coefficient, u32(moment.count), validWord);
}`
      })
    ];
  }
}
