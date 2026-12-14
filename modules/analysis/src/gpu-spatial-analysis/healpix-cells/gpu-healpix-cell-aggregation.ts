// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCellDispatchBindings,
  validateCellDispatchOutputs
} from '../../analysis-core/graph-support/cell-dispatch-validation';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUGather, GPUScan} from '@luma.gl/graph/gpu-primitives';
import {createStableLexicographicIndexSortNodes} from '../../analysis-core/kernels/stable-lexicographic-index-sort';
import {createSegmentSumNode} from '../../analysis-core/kernels/sorted-segment-sums';
import {createFillNode, createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  validateCapacity,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateSinglePackedView,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUCardinalityPort, GPUOverflowStatusPort} from '../../analysis-core/contracts/status';
import {HEALPIX_MAXIMUM_ORDER} from './healpix-index-wgsl';
import {resolveHealpixIndexScheme} from './healpix-scheme';
import type {GPUHealpixIndexScheme} from './gpu-healpix-point-to-cell';

const OPERATION = 'GPUHealpixCellAggregation';
/** Two-word keys, offset sentinels and scalar row IDs use uint32 indexing. */
const MAXIMUM_HEALPIX_AGGREGATION_ROWS = 0x7fffffff;

/** Properties for {@link GPUHealpixCellAggregation}. */
export type GPUHealpixCellAggregationProps = {
  /** Prefix for generated node IDs. Defaults to `'healpix-cell-aggregation'`. */
  id?: string;
  /** HEALPix order of the keys, 0 to 29; it sets how many key bits the sort reads. */
  order: number;
  /** Scheme of the keys, as written by `GPUHealpixPointToCell`. Defaults to `'nested'`. */
  scheme?: GPUHealpixIndexScheme;
  /** One 64-bit key per row, little-endian `(low, high)` words (`GPUHealpixPointToCell.output.cells`). */
  cells: GraphDataView<'uint32x2'>;
  /**
   * Optional per-row selection: nonzero keeps the row. Pass `GPUHealpixPointToCell`
   * `output.validity` to leave out rows that received no cell; with the `'nested'` scheme the zero
   * key is a real cell, so rows are otherwise all kept. With `'uniq'`, the impossible zero key
   * is always left out and included in `status.invalidCount`, with or without a mask.
   */
  mask?: GraphDataView<'uint32'>;
  /** Optional values to sum and take extremes of. A non-finite value leaves its row out. */
  values?: GraphDataView<'float32'>;
  /** Number of distinct cells the outputs can hold. */
  cellCapacity: number;
  /** Caller-owned outputs. */
  output: GPUHealpixCellAggregationOutput;
};

/** Caller-owned outputs of {@link GPUHealpixCellAggregation}. */
export type GPUHealpixCellAggregationOutput = {
  /** Distinct cell keys in ascending key order (`cellCapacity` entries); unused entries are zero. */
  cells: GraphDataView<'uint32x2'>;
  /**
   * Input rows per cell after excluding masked-out rows, rows with non-finite values and
   * zero keys in the UNIQ scheme. Unused entries are zero.
   */
  rowCount: GraphDataView<'uint32'>;
  /**
   * Optional per-cell float32 sum of `values` (`cellCapacity` entries).
   * Within each stably sorted cell, 256 lanes sum strided rows and merge in a fixed tree with
   * strides 128, 64, ..., 1.
   */
  sum?: GraphDataView<'float32'>;
  /** Optional per-cell minimum of `values`. */
  minimum?: GraphDataView<'float32'>;
  /** Optional per-cell maximum of `values`. */
  maximum?: GraphDataView<'float32'>;
  /**
   * Status scalars (one uint32 row each): `count` is the number of cells written (clamped to
   * `cellCapacity`), `requiredCount` the number of distinct cells, `overflow` is 1 when cells were
   * dropped, and `invalidCount` the rows left out by the mask, a non-finite value or a zero UNIQ key.
   */
  status: GPUCardinalityPort & GPUOverflowStatusPort & {invalidCount?: GraphDataView<'uint32'>};
};

/**
 * Aggregates points that `GPUHealpixPointToCell` keyed into HEALPix cells: the distinct cells in
 * key order with `rowCount` and optional `sum`, `minimum` and `maximum` of `values` per cell.
 *
 * The rows are stably sorted by `(left out, high word, low word)` with the library's lexicographic
 * radix sort (only the key bits the order needs), run boundaries are marked and numbered with an
 * inclusive scan, and per-cell reductions are the sorted segmented sums of the other aggregation
 * contributors. Equal-cell rows retain source order after sorting. Lane `j` sums cell rows
 * `j, j + 256, ...` in that order. The 256 partial sums merge in a tree with strides
 * 128, 64, ..., 1, so the float32 sum has a fixed addition order. Cells keep their nested
 * (or UNIQ) keys, so ascending key order is also
 * the order of the cells along the HEALPix curve.
 *
 * Why not `GPUCellAggregation`: its tables are keyed by the Quadbin and H3 bit layouts (header and
 * resolution bits around the path), which a HEALPix key does not have. This contributor shares
 * the sort, scan and segment-sum primitives and the `GPUPointToCell` key words instead.
 *
 * Limits: the sums are float32 reductions (about 7 digits). Row counts are exact below 2^32.
 */
export class GPUHealpixCellAggregation implements GPUCommandNodeProducer {
  /** Prefix for every node ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props: GPUHealpixCellAggregationProps;

  constructor(props: GPUHealpixCellAggregationProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'order',
      'scheme',
      'cells',
      'mask',
      'values',
      'cellCapacity',
      'output'
    ]);
    const id = captured.id ?? 'healpix-cell-aggregation';
    for (const [legacy, current] of [
      ['counts', 'rowCount'],
      ['sums', 'sum'],
      ['minimums', 'minimum'],
      ['maximums', 'maximum']
    ] as const) {
      validateRequirement(
        id,
        !(legacy in captured.output),
        `output.${legacy} was renamed to output.${current}`
      );
    }
    const capturedOutput = captureConstructionFields(captured.output, [
      'cells',
      'rowCount',
      'sum',
      'minimum',
      'maximum',
      'status'
    ]);
    const status =
      capturedOutput.status &&
      captureWritableStatusFields(id, capturedOutput.status, [
        'count',
        'requiredCount',
        'overflow',
        'invalidCount'
      ]);
    for (const name of ['count', 'overflow'] as const) {
      validateRequirement(id, Boolean(status?.[name]), `output.status.${name} is required`);
    }
    props = Object.freeze({
      ...captured,
      output: Object.freeze({
        ...capturedOutput,
        status
      })
    });
    this.id = id;
    this.props = props;
    const {output} = props;
    validateCapacity(id, 'order', props.order, 0, HEALPIX_MAXIMUM_ORDER);
    validateCapacity(id, 'cellCapacity', props.cellCapacity, 1, MAXIMUM_HEALPIX_AGGREGATION_ROWS);
    resolveHealpixIndexScheme(id, props.scheme);
    validateSinglePackedView(props.cells, ['uint32x2'], `${id} cells`);
    const rows = props.cells.length;
    validateCapacity(id, 'cells.length', rows, 1, MAXIMUM_HEALPIX_AGGREGATION_ROWS);
    for (const [name, view] of [
      ['mask', props.mask],
      ['values', props.values]
    ] as const) {
      if (view) {
        validateSinglePackedView(view, [name === 'mask' ? 'uint32' : 'float32'], `${id} ${name}`);
        validateRequirement(id, view.length === rows, `${name} length must equal the row count`);
      }
    }
    validateSinglePackedView(output.cells, ['uint32x2'], `${id} output.cells`);
    validateSinglePackedView(output.rowCount, ['uint32'], `${id} output.rowCount`);
    validateRequirement(
      id,
      output.cells.length === props.cellCapacity && output.rowCount.length === props.cellCapacity,
      'output.cells and output.rowCount must have cellCapacity rows'
    );
    for (const name of ['sum', 'minimum', 'maximum'] as const) {
      const view = output[name];
      if (view) {
        validateRequirement(id, Boolean(props.values), `output.${name} needs values`);
        validateSinglePackedView(view, ['float32'], `${id} output.${name}`);
        validateRequirement(
          id,
          view.length === props.cellCapacity,
          `output.${name} must have cellCapacity rows`
        );
      }
    }
    for (const [name, view] of Object.entries(output.status)) {
      if (view) {
        validateSinglePackedView(view, ['uint32'], `${id} output.status.${name}`);
        validateRequirement(
          id,
          view.length === 1,
          `output.status.${name} must hold exactly one row`
        );
      }
    }
    validateCellDispatchOutputs(
      id,
      {
        cells: output.cells,
        rowCount: output.rowCount,
        sum: output.sum,
        minimum: output.minimum,
        maximum: output.maximum,
        ...output.status
      },
      [{cells: output.cells, rowCount: output.rowCount}, {...output.status}]
    );
    validateGraphOutputsDisjointFromInputs(
      id,
      [
        output.cells,
        output.rowCount,
        output.sum,
        output.minimum,
        output.maximum,
        ...Object.values(output.status)
      ],
      [props.cells, props.mask, props.values]
    );
  }

  /** Returns the key split, sort, run numbering, table and reduction nodes. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {output} = props;
    validateCellDispatchBindings(
      graph,
      id,
      {
        cells: props.cells,
        values: props.values,
        mask: props.mask,
        outputCells: output.cells,
        rowCount: output.rowCount,
        sum: output.sum,
        minimum: output.minimum,
        maximum: output.maximum,
        ...output.status
      },
      [
        ['row sort scratch', 2 ** Math.ceil(Math.log2(Math.max(props.cells.length, 1))) * 4],
        ['run offsets scratch', (props.cellCapacity + 1) * 4],
        ['status scratch', 8]
      ]
    );
    validateGraphViewsBelongToGraph(id, graph, [
      props.cells,
      props.mask,
      props.values,
      output.cells,
      output.rowCount,
      output.sum,
      output.minimum,
      output.maximum,
      ...Object.values(output.status)
    ]);
    const rows = props.cells.length;
    const capacity = props.cellCapacity;
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'output.cells',
      capacity * 8,
      'reduce cellCapacity'
    );
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'cells',
      rows * 8,
      'aggregate the rows in several calls'
    );
    const keyBits = 2 * props.order + 4 + (props.scheme === 'uniq' ? 1 : 0);
    const highBits = Math.max(1, Math.min(32, keyBits - 32));
    const view = <Format extends 'uint32' | 'float32'>(
      name: string,
      format: Format,
      length: number
    ) => createTransientView(graph, `${id}-${name}`, format, length);
    const lowKeys = view('low-keys', 'uint32', rows);
    const highKeys = view('high-keys', 'uint32', rows);
    const leftOut = view('left-out', 'uint32', rows);
    const rowIds = view('row-ids', 'uint32', rows);
    const starts = view('run-starts-flag', 'uint32', rows);
    const inclusive = view('run-rank', 'uint32', rows);
    const runStart = view('run-start', 'uint32', capacity + 1);
    const totals = view('totals', 'uint32', 2);
    const offsets = view('offsets', 'uint32', capacity + 1);
    const sorted = createStableLexicographicIndexSortNodes<Parameters>(graph, {
      id: `${id}-sort`,
      operation: OPERATION,
      indices: rowIds,
      keys: [
        {view: leftOut, keyBits: 1},
        ...(keyBits > 32 ? [{view: highKeys, keyBits: highBits}] : []),
        {view: lowKeys, keyBits: Math.min(32, keyBits)}
      ]
    });
    const declarations = `const ROWS: u32 = ${rows}u;
const CAPACITY: u32 = ${capacity}u;`;
    const nodes: GPUCommandNode<Parameters>[] = [
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-split`,
        operation: OPERATION,
        variant: 'split-keys',
        bindings: [
          {name: 'cells', view: props.cells, type: 'u32', access: 'read'},
          ...(props.mask
            ? [{name: 'rowMask', view: props.mask, type: 'u32', access: 'read'} as const]
            : []),
          ...(props.values
            ? [{name: 'values', view: props.values, type: 'f32', access: 'read'} as const]
            : []),
          {name: 'lowKeys', view: lowKeys, type: 'u32', access: 'read_write'},
          {name: 'highKeys', view: highKeys, type: 'u32', access: 'read_write'},
          {name: 'leftOut', view: leftOut, type: 'u32', access: 'read_write'},
          {name: 'rowIds', view: rowIds, type: 'u32', access: 'read_write'}
        ],
        invocationCount: rows,
        declarations,
        body: `var keep = true;
  ${props.mask ? 'keep = rowMask[rowMaskOffset + index] != 0u;' : ''}
  ${props.scheme === 'uniq' ? 'keep = keep && (cells[cellsOffset + 2u * index] != 0u || cells[cellsOffset + 2u * index + 1u] != 0u);' : ''}
  ${props.values ? 'keep = keep && (bitcast<u32>(values[valuesOffset + index]) & 0x7fffffffu) < 0x7f800000u;' : ''}
  lowKeys[lowKeysOffset + index] = cells[cellsOffset + 2u * index];
  highKeys[highKeysOffset + index] = cells[cellsOffset + 2u * index + 1u];
  leftOut[leftOutOffset + index] = select(1u, 0u, keep);
  rowIds[rowIdsOffset + index] = index;`
      }),
      ...sorted.nodes,
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-run-starts`,
        operation: OPERATION,
        variant: 'run-starts',
        bindings: [
          {name: 'sortedIndices', view: sorted.sortedIndices, type: 'u32', access: 'read'},
          {name: 'lowKeys', view: lowKeys, type: 'u32', access: 'read'},
          {name: 'highKeys', view: highKeys, type: 'u32', access: 'read'},
          {name: 'leftOut', view: leftOut, type: 'u32', access: 'read'},
          {name: 'starts', view: starts, type: 'u32', access: 'read_write'}
        ],
        invocationCount: rows,
        declarations,
        body: `let row = sortedIndices[sortedIndicesOffset + index];
  var isStart = leftOut[leftOutOffset + row] == 0u;
  if (isStart && index > 0u) {
    let previous = sortedIndices[sortedIndicesOffset + index - 1u];
    isStart = leftOut[leftOutOffset + previous] != 0u ||
      lowKeys[lowKeysOffset + previous] != lowKeys[lowKeysOffset + row] ||
      highKeys[highKeysOffset + previous] != highKeys[highKeysOffset + row];
  }
  starts[startsOffset + index] = select(0u, 1u, isStart);`
      }),
      ...new GPUScan({
        id: `${id}-scan`,
        input: starts,
        output: inclusive,
        mode: 'inclusive'
      }).getCommandNodes(graph),
      createFillNode<Parameters>(graph, {
        id: `${id}-clear-totals`,
        operation: OPERATION,
        view: totals,
        type: 'u32',
        value: '0u'
      }),
      // The last kept sorted row publishes the kept row count and the number of distinct cells;
      // every run start records its sorted position (the start of cell `rank - 1`).
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-run-table`,
        operation: OPERATION,
        variant: 'run-table',
        bindings: [
          {name: 'sortedIndices', view: sorted.sortedIndices, type: 'u32', access: 'read'},
          {name: 'leftOut', view: leftOut, type: 'u32', access: 'read'},
          {name: 'starts', view: starts, type: 'u32', access: 'read'},
          {name: 'inclusive', view: inclusive, type: 'u32', access: 'read'},
          {name: 'runStart', view: runStart, type: 'u32', access: 'read_write'},
          {name: 'totals', view: totals, type: 'u32', access: 'read_write'}
        ],
        invocationCount: rows,
        declarations,
        body: `let rank = inclusive[inclusiveOffset + index];
  if (starts[startsOffset + index] != 0u && rank - 1u <= CAPACITY) {
    runStart[runStartOffset + rank - 1u] = index;
  }
  let isKept = leftOut[leftOutOffset + sortedIndices[sortedIndicesOffset + index]] == 0u;
  var isLastKept = isKept;
  if (isKept && index + 1u < ROWS) {
    isLastKept = leftOut[leftOutOffset + sortedIndices[sortedIndicesOffset + index + 1u]] != 0u;
  }
  if (isLastKept) {
    totals[totalsOffset] = index + 1u;
    totals[totalsOffset + 1u] = rank;
  }`
      }),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-table`,
        operation: OPERATION,
        variant: 'cell-table',
        bindings: [
          {name: 'sortedIndices', view: sorted.sortedIndices, type: 'u32', access: 'read'},
          {name: 'lowKeys', view: lowKeys, type: 'u32', access: 'read'},
          {name: 'highKeys', view: highKeys, type: 'u32', access: 'read'},
          {name: 'runStart', view: runStart, type: 'u32', access: 'read'},
          {name: 'totals', view: totals, type: 'u32', access: 'read'},
          {name: 'offsets', view: offsets, type: 'u32', access: 'read_write'},
          {name: 'cellsOut', view: output.cells, type: 'u32', access: 'read_write'},
          {name: 'rowCount', view: output.rowCount, type: 'u32', access: 'read_write'}
        ],
        // One more than the capacity: the last offset closes the final cell.
        invocationCount: capacity + 1,
        declarations,
        body: `let keptRows = totals[totalsOffset];
  let cellTotal = totals[totalsOffset + 1u];
  let isCell = index < cellTotal;
  let begin = select(keptRows, runStart[runStartOffset + index], isCell);
  offsets[offsetsOffset + index] = begin;
  if (index < CAPACITY) {
    var key = vec2u(0u);
    var end = keptRows;
    if (isCell) {
      let row = sortedIndices[sortedIndicesOffset + begin];
      key = vec2u(lowKeys[lowKeysOffset + row], highKeys[highKeysOffset + row]);
      end = select(keptRows, runStart[runStartOffset + index + 1u], index + 1u < cellTotal);
    }
    cellsOut[cellsOutOffset + 2u * index] = key.x;
    cellsOut[cellsOutOffset + 2u * index + 1u] = key.y;
    rowCount[rowCountOffset + index] = select(0u, end - begin, isCell);
  }`
      })
    ];
    if (props.values) {
      const gathered = view('sorted-values', 'float32', rows);
      nodes.push(
        // `sortedIndices` is a permutation of the rows, so no index is out of range.
        ...new GPUGather({
          id: `${id}-gather-values`,
          source: props.values,
          indices: sorted.sortedIndices,
          output: gathered
        }).getCommandNodes(graph)
      );
      for (const [name, reduction] of [
        ['sum', 'sum'],
        ['minimum', 'min'],
        ['maximum', 'max']
      ] as const) {
        const target = output[name];
        if (target) {
          nodes.push(
            createSegmentSumNode<Parameters>(graph, {
              id: `${id}-${name}`,
              operation: OPERATION,
              segmentCount: capacity,
              input: gathered,
              segmentOffsets: offsets,
              output: target,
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
        bindings: [
          {name: 'totals', view: totals, type: 'u32', access: 'read'},
          ...(output.status.count
            ? [
                {
                  name: 'count',
                  view: output.status.count,
                  type: 'u32',
                  access: 'read_write'
                } as const
              ]
            : []),
          ...(output.status.requiredCount
            ? [
                {
                  name: 'requiredCount',
                  view: output.status.requiredCount,
                  type: 'u32',
                  access: 'read_write'
                } as const
              ]
            : []),
          ...(output.status.overflow
            ? [
                {
                  name: 'overflow',
                  view: output.status.overflow,
                  type: 'u32',
                  access: 'read_write'
                } as const
              ]
            : []),
          ...(output.status.invalidCount
            ? [
                {
                  name: 'invalidCount',
                  view: output.status.invalidCount,
                  type: 'u32',
                  access: 'read_write'
                } as const
              ]
            : [])
        ],
        invocationCount: 1,
        declarations,
        body: `let cellTotal = totals[totalsOffset + 1u];
  ${output.status.count ? 'count[countOffset] = min(cellTotal, CAPACITY);' : ''}
  ${output.status.requiredCount ? 'requiredCount[requiredCountOffset] = cellTotal;' : ''}
  ${output.status.overflow ? 'overflow[overflowOffset] = select(0u, 1u, cellTotal > CAPACITY);' : ''}
  ${output.status.invalidCount ? 'invalidCount[invalidCountOffset] = ROWS - totals[totalsOffset];' : ''}`
      })
    );
    return nodes;
  }
}
