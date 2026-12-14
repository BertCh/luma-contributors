// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUGather} from '@luma.gl/graph/gpu-primitives';
import type {
  GPUCardinalityPort,
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort,
  GPUOverflowStatusPort
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createSegmentSumNode} from '../../analysis-core/kernels/sorted-segment-sums';
import {IS_FINITE_BITS_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  validateCellDispatchBindings,
  validateCellDispatchOutputs
} from '../../analysis-core/graph-support/cell-dispatch-validation';
import {getKeyGroupNodes, getKeyPairSortNodes} from '../../analysis-core/kernels/key-pair-grouping';
import {
  A5_AGGREGATION_TABLE_WGSL,
  A5_AGGREGATION_TOTALS_WGSL,
  getA5KeyValidationWGSL
} from './a5-aggregation-kernels';
import {A5_MAXIMUM_RESOLUTION} from './a5-key-layout';

const OPERATION = 'a5-cell-aggregation';
/** Caps each packed key plane at 8 MiB and the scan and sort hierarchy at one million rows. */
export const MAXIMUM_A5_AGGREGATION_ROWS = 1_048_576;
/** Two full-width stable uint32 sorts and one scan, including their staging and merge passes. */
const PRIMITIVE_COMMAND_NODE_ALLOWANCE = 1024;
const REDUCTIONS = [
  ['sum', 'sum'],
  ['minimum', 'min'],
  ['maximum', 'max']
] as const;
const STATUS_FIELDS = ['count', 'requiredCount', 'overflow', 'invalidCount', 'complete'] as const;

export type GPUA5CellAggregationOutput = {
  /** Distinct native keys in ascending uint64 order, with zero in unused slots. */
  cells: GraphDataView<'uint32x2'>;
  /** Exact number of accepted input rows per cell. Unused slots are zero. */
  rowCount: GraphDataView<'uint32'>;
  /** Optional float32 statistics for accepted finite values. Unused slots are zero. */
  sum?: GraphDataView<'float32'>;
  minimum?: GraphDataView<'float32'>;
  maximum?: GraphDataView<'float32'>;
  /**
   * count is clamped to cellCapacity. requiredCount counts all distinct accepted cells.
   * invalidCount counts rows excluded by the mask, key layout or a nonfinite value.
   * overflow marks dropped cells. complete certifies that every accepted cell is present.
   */
  status: Required<
    GPUCardinalityPort & GPUOverflowStatusPort & GPUInvalidStatusPort & GPUCompletenessStatusPort
  >;
};

export type GPUA5CellAggregationProps = {
  id?: string;
  /** Resolution of the input A5 0.8 keys, 0–29. Keys of other resolutions are invalid. */
  resolution: number;
  /** Packed little-endian (low, high) words, such as CPUA5PointToCellOperation's cells. */
  cells: GraphDataView<'uint32x2'>;
  /** Nonzero keeps the corresponding row. */
  mask?: GraphDataView<'uint32'>;
  /** Scalar to reduce; supplying this port excludes rows whose value is nonfinite. */
  values?: GraphDataView<'float32'>;
  /** Distinct-cell capacity. All per-cell output views must have this length. */
  cellCapacity: number;
  output: GPUA5CellAggregationOutput;
};

/**
 * Groups native A5 0.8 keys with stable radix sort, run-start scan, and fixed-order segment
 * reductions. The smallest cellCapacity keys survive overflow with all their accepted rows.
 * Per-frame inputs are the contents of cells, mask and values. Resolution, capacity, row count
 * and port presence are compile-time. A sum can overflow float32 when finite inputs are large.
 */
export class GPUA5CellAggregation implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: Readonly<GPUA5CellAggregationProps>;

  constructor(props: GPUA5CellAggregationProps) {
    const construction = captureConstructionFields(props, [
      'id',
      'resolution',
      'cells',
      'mask',
      'values',
      'cellCapacity',
      'output'
    ]);
    const {id = OPERATION, cells, mask, values, cellCapacity, resolution} = construction;
    validateRequirement(
      id,
      typeof construction.output === 'object' && construction.output !== null,
      'output must contain caller-owned views'
    );
    const outputFields = captureConstructionFields(construction.output, [
      'cells',
      'rowCount',
      'sum',
      'minimum',
      'maximum',
      'status'
    ]);
    validateRequirement(
      id,
      typeof outputFields.status === 'object' && outputFields.status !== null,
      'output.status must contain the five scalar views'
    );
    const status = captureWritableStatusFields(id, outputFields.status, STATUS_FIELDS);
    const output = Object.freeze({...outputFields, status});
    validateCapacity(id, 'resolution', resolution, 0, A5_MAXIMUM_RESOLUTION);
    validateCapacity(id, 'cellCapacity', cellCapacity, 1, MAXIMUM_A5_AGGREGATION_ROWS);
    validateSinglePackedView(cells, ['uint32x2'], `${id} cells`);
    validateCapacity(id, 'cells.length', cells.length, 1, MAXIMUM_A5_AGGREGATION_ROWS);
    if (mask) {
      validateSinglePackedView(mask, ['uint32'], `${id} mask`);
      validateViewLength(id, 'mask', mask, cells.length);
    }
    if (values) {
      validateSinglePackedView(values, ['float32'], `${id} values`);
      validateViewLength(id, 'values', values, cells.length);
    }
    validateSinglePackedView(output.cells, ['uint32x2'], `${id} output.cells`);
    validateSinglePackedView(output.rowCount, ['uint32'], `${id} output.rowCount`);
    validateViewLength(id, 'output.cells', output.cells, cellCapacity);
    validateViewLength(id, 'output.rowCount', output.rowCount, cellCapacity);
    let reductionCount = 0;
    for (const [name] of REDUCTIONS) {
      const view = output[name];
      if (!view) continue;
      validateRequirement(id, Boolean(values), `output.${name} requires values`);
      validateSinglePackedView(view, ['float32'], `${id} output.${name}`);
      validateViewLength(id, `output.${name}`, view, cellCapacity);
      reductionCount++;
    }
    for (const name of STATUS_FIELDS) {
      validateRequirement(id, Boolean(status[name]), `output.status.${name} must be supplied`);
      validateSinglePackedView(status[name], ['uint32'], `${id} output.status.${name}`);
      validateViewLength(id, `output.status.${name}`, status[name], 1);
    }
    const destinations = {
      'output.cells': output.cells,
      'output.rowCount': output.rowCount,
      'output.sum': output.sum,
      'output.minimum': output.minimum,
      'output.maximum': output.maximum,
      ...Object.fromEntries(STATUS_FIELDS.map(name => [`output.status.${name}`, status[name]]))
    };
    validateCellDispatchOutputs(id, destinations, [
      {cells: output.cells, rowCount: output.rowCount},
      status
    ]);
    validateGraphOutputsDisjointFromInputs(id, destinations, {cells, values, mask});
    this.id = id;
    this.props = Object.freeze({...construction, output});
    this.estimatedCommandNodeCount =
      PRIMITIVE_COMMAND_NODE_ALLOWANCE + 4 + Number(reductionCount > 0) + reductionCount;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {cells, mask, values, resolution, cellCapacity, output} = props;
    const {status, cells: cellsOut, rowCount, sum, minimum, maximum} = output;
    const fields = {cells, mask, values, cellsOut, rowCount, sum, minimum, maximum, ...status};
    validateGraphViewsBelongToGraph(id, graph, Object.values(fields));
    validateCapacity(
      id,
      'storage bindings',
      7,
      0,
      graph.device.limits.maxStorageBuffersPerShaderStage
    );
    const inputRows = cells.length;
    validateCellDispatchBindings(graph, id, fields, [
      ['radix sort scratch', 2 ** Math.ceil(Math.log2(inputRows)) * 4],
      ['group boundary scratch', (inputRows + 1) * 4],
      ['output offsets scratch', (cellCapacity + 1) * 4],
      ['status scratch', 8]
    ]);
    const lowKeys = createTransientView(graph, `${id}-low-keys`, 'uint32', inputRows);
    const highKeys = createTransientView(graph, `${id}-high-keys`, 'uint32', inputRows);
    const totals = createTransientView(graph, `${id}-totals`, 'uint32', 2);
    const segmentOffsets = createTransientView(graph, `${id}-offsets`, 'uint32', cellCapacity + 1);
    const split = createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-split`,
      operation: OPERATION,
      variant: 'split-keys',
      invocationCount: inputRows,
      declarations: `${getA5KeyValidationWGSL(resolution)}\n${IS_FINITE_BITS_WGSL}`,
      bindings: [
        {name: 'cells', view: cells, type: 'u32', access: 'read'},
        ...(mask ? [{name: 'rowMask', view: mask, type: 'u32', access: 'read'} as const] : []),
        ...(values ? [{name: 'values', view: values, type: 'f32', access: 'read'} as const] : []),
        {name: 'lowKeys', view: lowKeys, type: 'u32', access: 'read_write'},
        {name: 'highKeys', view: highKeys, type: 'u32', access: 'read_write'}
      ],
      body: `let low = cells[cellsOffset + 2u * index];
  let high = cells[cellsOffset + 2u * index + 1u];
  let keep = isA5Key(low, high)
    ${mask ? '&& rowMask[rowMaskOffset + index] != 0u' : ''}
    ${values ? '&& isFiniteBits(values[valuesOffset + index])' : ''};
  lowKeys[lowKeysOffset + index] = select(0xffffffffu, low, keep);
  highKeys[highKeysOffset + index] = select(0xffffffffu, high, keep);`
    });
    const {nodes: sortNodes, sortedItems} = getKeyPairSortNodes(
      graph,
      id,
      OPERATION,
      inputRows,
      highKeys,
      lowKeys
    );
    const {
      nodes: groupNodes,
      groupIndex,
      groupStarts
    } = getKeyGroupNodes(graph, id, OPERATION, inputRows, highKeys, lowKeys, sortedItems);
    const nodes = [
      split,
      ...sortNodes,
      ...groupNodes,
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-totals`,
        operation: OPERATION,
        variant: 'accepted-totals',
        invocationCount: inputRows,
        bindings: [
          {name: 'sortedItems', view: sortedItems, type: 'u32', access: 'read'},
          {name: 'highKeys', view: highKeys, type: 'u32', access: 'read'},
          {name: 'groupIndex', view: groupIndex, type: 'u32', access: 'read'},
          {name: 'totals', view: totals, type: 'u32', access: 'read_write'}
        ],
        body: A5_AGGREGATION_TOTALS_WGSL
      }),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-table`,
        operation: OPERATION,
        variant: 'cell-table',
        invocationCount: cellCapacity + 1,
        declarations: `const CAPACITY = ${cellCapacity}u;`,
        bindings: [
          {name: 'sortedItems', view: sortedItems, type: 'u32', access: 'read'},
          {name: 'groupStarts', view: groupStarts, type: 'u32', access: 'read'},
          {name: 'totals', view: totals, type: 'u32', access: 'read'},
          {name: 'cells', view: cells, type: 'u32', access: 'read'},
          {name: 'cellsOut', view: cellsOut, type: 'u32', access: 'read_write'},
          {name: 'rowCountOut', view: rowCount, type: 'u32', access: 'read_write'},
          {name: 'segmentOffsets', view: segmentOffsets, type: 'u32', access: 'read_write'}
        ],
        body: A5_AGGREGATION_TABLE_WGSL
      })
    ];
    if (values && (sum || minimum || maximum)) {
      const sortedValues = createTransientView(graph, `${id}-sorted-values`, 'float32', inputRows);
      nodes.push(
        ...new GPUGather({
          id: `${id}-gather`,
          source: values,
          indices: sortedItems,
          output: sortedValues
        }).getCommandNodes(graph)
      );
      for (const [name, reduction] of REDUCTIONS) {
        const destination = output[name];
        if (destination) {
          nodes.push(
            createSegmentSumNode<Parameters>(graph, {
              id: `${id}-${name}`,
              operation: OPERATION,
              segmentCount: cellCapacity,
              input: sortedValues,
              segmentOffsets,
              output: destination,
              reduction
            })
          );
        }
      }
    }
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-status`,
        operation: OPERATION,
        variant: 'status',
        invocationCount: 1,
        bindings: [
          {name: 'totals', view: totals, type: 'u32', access: 'read'},
          ...STATUS_FIELDS.map(
            name => ({name, view: status[name], type: 'u32', access: 'read_write'}) as const
          )
        ],
        body: `let keptRows = totals[totalsOffset];
  let needed = totals[totalsOffset + 1u];
  let fits = needed <= ${cellCapacity}u;
  count[countOffset] = min(needed, ${cellCapacity}u);
  requiredCount[requiredCountOffset] = needed;
  overflow[overflowOffset] = select(1u, 0u, fits);
  invalidCount[invalidCountOffset] = ${inputRows}u - keptRows;
  complete[completeOffset] = select(0u, 1u, fits);`
      })
    );
    return nodes;
  }
}
