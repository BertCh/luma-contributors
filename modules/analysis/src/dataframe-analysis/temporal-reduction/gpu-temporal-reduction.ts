// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SORTED_TIME_RANGE_MAXIMUM_ROW_COUNT} from './sorted-range-bounds';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView,
  GPUGraphVectorView as GraphVectorView
} from '@luma.gl/graph/api';
import {GPUVisibilityWorkflow} from '@luma.gl/graph/gpu-scene';
import type {GPUCompactOutput} from '../../analysis-core/kernels/gpu-contributor-types';
import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  createWGSLActiveCountDispatch,
  createWGSLKernelNode,
  createPublishNode,
  type WGSLActiveCountDispatch,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  getStorageBindingElementLimit,
  validateCapacity,
  validateMaximumCount,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateCompactOutput,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {TIME_WORDS_WGSL} from '../time-window-filter/time-words';
import {TEMPORAL_REDUCTION_WORD_DIVISION_WGSL} from './temporal-reduction-word-division';
import {createTemporalReductionRangeNode} from './temporal-reduction-sorted-range';
import {
  GPU_TEMPORAL_REDUCTION_PARAMETER_LENGTH,
  GPU_TEMPORAL_REDUCTION_WORD_PARAMETER_LENGTH
} from './temporal-reduction-parameters';
import {
  DECODE_ORDERED_KEY_WGSL,
  GET_NAN_WGSL,
  GET_ORDERED_KEY_WGSL,
  IS_NAN_BITS_WGSL
} from '../../analysis-core/kernels/wgsl-common';

import {
  validateGraphChunkBindingRanges,
  validateDisjointWritableViews
} from '../../analysis-core/kernels/graph-chunk-dispatch';

const OPERATION = 'GPUTemporalReduction';
/** Largest slot count reduced in workgroup-private tables (5 words per slot). */
const PRIVATIZED_SLOT_LIMIT = 256;
const NO_SLOT = '0xffffffffu';
/** Workgroup size of the row kernels that an indirect range dispatch gates. */
const SORTED_WORKGROUP_SIZE = 256;
/** Largest slot count; `0xffffffff` is the internal "no slot" sentinel. */
const MAXIMUM_SLOT_COUNT = 0xfffffffe;
/** Row indices and exact slot counters use uint32; 0xffffffff remains an unused row sentinel. */
const MAXIMUM_ROW_COUNT = SORTED_TIME_RANGE_MAXIMUM_ROW_COUNT;
/**
 * Largest bucket count in float32 mode. Below 2^20 the 2.5 ULP error of an f32 division moves the
 * quotient by well under one bucket and `fround(b * width)` is strictly increasing in `b`.
 */
const MAXIMUM_FLOAT_BUCKET_COUNT = 2 ** 20;

/** Caller-owned dense columns of {@link GPUTemporalReduction}, indexed `cell * bucketCount + bucket`. */
export type GPUTemporalReductionOutput = {
  /** Accepted rows per slot, excluding NaN values. Zero for an empty slot. */
  validCount: GraphDataView<'uint32'>;
  /** Minimum value per slot; NaN for an empty slot. */
  minimum: GraphDataView<'float32'>;
  /** Maximum value per slot; NaN for an empty slot. */
  maximum: GraphDataView<'float32'>;
  /** Value at the earliest timestamp per slot (lowest row on ties); NaN for an empty slot. */
  first: GraphDataView<'float32'>;
  /** Value at the latest timestamp per slot (lowest row on ties); NaN for an empty slot. */
  last: GraphDataView<'float32'>;
  /**
   * Compact list of occupied slot IDs in ascending order, `ids[i] = cell * bucketCount + bucket`.
   * `count` is clamped to `ids.length`; `overflow` is 1 when more slots are occupied than fit.
   */
  occupiedSlots: GPUCompactOutput;
};

/**
 * Properties for {@link GPUTemporalReduction}.
 *
 * Per-frame (no recompile): the contents of `parameters` (bucket origin and width) and of every
 * input buffer. Topology (needs a new graph): `cellCount`, `bucketCount`, view lengths, whether
 * `mask` is present, the time format, and `occupiedSlots.ids.length`.
 */
export type GPUTemporalReductionProps = {
  /** Prefix for generated node and transient IDs. Defaults to `'temporal-reduction'`. */
  id?: string;
  /** Packed `uint32` cell index per row. `0xffffffff` and values `>= cellCount` skip the row. */
  cellIds: GraphDataView<'uint32'>;
  /**
   * Row times: packed float32 relative times, or exact Int64 words (`uint32x2` `(low, high)` rows,
   * for example from `getInt64TimeWords`). The format selects the mode and the `parameters` layout.
   */
  timestamps: GraphDataView<'float32'> | GraphDataView<'uint32x2'>;
  /** Packed float32 value per row. Rows with a NaN value are skipped. */
  values: GraphDataView<'float32'>;
  /** Optional packed `uint32` row mask; zero skips the row. */
  mask?: GraphDataView<'uint32'>;
  /**
   * Per-frame bucketing parameters. Float32 times: float32 view of at least 2 elements written with
   * `getGPUTemporalReductionParameterValues`. Word times: uint32 view of at least 4 elements
   * written with `getGPUTemporalReductionWordParameterValues`.
   */
  parameters: GraphDataView<'float32'> | GraphDataView<'uint32'>;
  /** Number of cells, compile-time. Row cell IDs must be below it. */
  cellCount: number;
  /** Number of coarse time buckets per cell, compile-time. */
  bucketCount: number;
  /** Caller-owned dense outputs, each at least `cellCount * bucketCount` rows. */
  output: GPUTemporalReductionOutput;
  /**
   * Compile-time, default false. Declares that `timestamps` is non-decreasing in row order and has
   * no NaN. The rows that fall in `[origin, origin + bucketCount * width)` are then one contiguous
   * range found by two binary searches in a small kernel, and the classify, extreme and tie kernels
   * are dispatched indirectly over just that range (the first row comes from a GPU word), so a
   * scrub costs O(range) instead of O(rows). Results are bit-identical to the unsorted path on
   * sorted input. Costs one extra `uint32` scratch column of `rows` entries. The order is not
   * checked; unsorted input silently reduces the wrong rows.
   */
  sorted?: boolean;
};

/**
 * Reduces timestamped rows into per-(cell, coarse time bucket) minimum, maximum, first, last, and
 * count, so a scrubbing view draws one feature per occupied slot instead of one per row.
 *
 * Bucket `b` of a row is `floor((time - origin) / width)`; rows outside `[0, bucketCount)` are
 * dropped, not clamped, so a window that covers part of the data does not pile rows into its edge
 * buckets. Skipped rows (cell `0xffffffff` or `>= cellCount`, zero mask, NaN value or time, bad
 * bucket) contribute nothing.
 *
 * Determinism: every output is exact and independent of GPU thread order. Min and max use
 * `atomicMin` and `atomicMax` on an order-preserving u32 encoding of the f32 value (`-0` sorts
 * below `+0`). First and last use two atomic passes: the earliest or latest time key per slot,
 * then the lowest row index among rows with that key, followed by a gather. In float32 mode the
 * time key is the f32 order key (`+0` and `-0` are the same time); in word mode it is the exact
 * 64-bit offset inside the bucket (two u32 keys, high word first, so the bucket width may be any
 * unsigned 64-bit integer), so equality of times is exact. No float atomics are used.
 * Float32 bucket assignment is adapter independent: with `d = fround(t - origin)`, the bucket is
 * the unique integer `b` with `fround(b * width) <= d < fround((b + 1) * width)`. The kernel
 * estimates `floor(d / width)` (WGSL division may be off by 2.5 ULP) and applies one correction
 * step down and one up using those correctly rounded products, which the CPU oracle mirrors with
 * `Math.fround`. Float mode is limited to 2^20 buckets, where the estimate is within one bucket of
 * the answer and the products are strictly increasing, so the bucket is unique; estimates beyond
 * `[-1, bucketCount + 1]` are dropped. Word mode uses exact integer division.
 *
 * The compact list of occupied slots comes from `GPUVisibilityWorkflow`, so it is ascending and
 * stable. Inputs must be single packed views (chunked vectors are not supported).
 * The logical cellCount * bucketCount limit is 4294967294 slots. On the uint32x2 time route,
 * each slot needs eight bytes in one time-key binding, further limiting a call to
 * floor(maxStorageBufferBindingSize / 8) slots (16777216 with a 128 MiB binding limit).
 *
 * With `sorted: true` the per-row work is limited to the contiguous range of rows whose time falls
 * in `[origin, origin + bucketCount * width)`: a row belongs to it exactly when its bucket
 * assignment above is in range, which for sorted times is a prefix test (`d < 0`, or an exact
 * signed comparison with the origin in word mode) and a suffix test (`d >= fround(bucketCount *
 * width)`, or an exact word quotient `>= bucketCount`).
 */
export class GPUTemporalReduction implements GPUCommandNodeProducer {
  /** Prefix for every node and transient ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props: Readonly<GPUTemporalReductionProps>;
  /** `cellCount * bucketCount`. */
  readonly slotCount: number;

  constructor(props: GPUTemporalReductionProps) {
    props = captureConstructionFields(props, [
      'id',
      'cellIds',
      'timestamps',
      'values',
      'mask',
      'parameters',
      'cellCount',
      'bucketCount',
      'output',
      'sorted'
    ]);
    const declaredOutput = captureConstructionFields(props.output, [
      'validCount',
      'minimum',
      'maximum',
      'first',
      'last',
      'occupiedSlots'
    ]);
    const compact = captureConstructionFields(declaredOutput.occupiedSlots, ['ids', 'status']);
    props = Object.freeze({
      ...props,
      output: Object.freeze({
        ...declaredOutput,
        occupiedSlots: Object.freeze({
          ...compact,
          status: captureConstructionFields(compact.status, [
            'count',
            'overflow',
            'candidateOverflow',
            'requiredCount'
          ])
        })
      })
    });
    this.id = props.id ?? 'temporal-reduction';
    this.props = props;
    const id = this.id;
    const {cellCount, bucketCount, output} = props;
    validateCapacity(id, 'cellCount', cellCount);
    validateCapacity(id, 'bucketCount', bucketCount);
    this.slotCount = cellCount * bucketCount;
    if (this.slotCount > MAXIMUM_SLOT_COUNT) {
      throw new Error(`${id} cellCount * bucketCount must not exceed ${MAXIMUM_SLOT_COUNT}`);
    }
    const rows = props.values.length;
    validateCapacity(id, 'values length', rows, 1, MAXIMUM_ROW_COUNT);
    const isWordMode = props.timestamps.format === 'uint32x2';
    validateSinglePackedView(props.cellIds, ['uint32'], `${id} cellIds`);
    validateSinglePackedView(
      props.timestamps,
      [isWordMode ? 'uint32x2' : 'float32'],
      `${id} timestamps`
    );
    validateSinglePackedView(props.values, ['float32'], `${id} values`);
    if (props.mask) {
      validateSinglePackedView(props.mask, ['uint32'], `${id} mask`);
    }
    for (const [name, view] of [
      ['cellIds', props.cellIds],
      ['timestamps', props.timestamps],
      ['mask', props.mask]
    ] as const) {
      if (view && view.length !== rows) {
        throw new Error(`${id} ${name} length must equal values length`);
      }
    }
    if (isWordMode) {
      validateSinglePackedView(props.parameters, ['uint32'], `${id} parameters`);
      if (props.parameters.length < GPU_TEMPORAL_REDUCTION_WORD_PARAMETER_LENGTH) {
        throw new Error(
          `${id} parameters must hold ${GPU_TEMPORAL_REDUCTION_WORD_PARAMETER_LENGTH} uint32 values`
        );
      }
    } else {
      validateSinglePackedView(props.parameters, ['float32'], `${id} parameters`);
      if (props.parameters.length < GPU_TEMPORAL_REDUCTION_PARAMETER_LENGTH) {
        throw new Error(
          `${id} parameters must hold ${GPU_TEMPORAL_REDUCTION_PARAMETER_LENGTH} float32 values`
        );
      }
      if (bucketCount > MAXIMUM_FLOAT_BUCKET_COUNT) {
        throw new Error(
          `${id} float32 times support at most ${MAXIMUM_FLOAT_BUCKET_COUNT} buckets`
        );
      }
    }
    validateSinglePackedView(output.validCount, ['uint32'], `${id} output.validCount`);
    for (const name of ['minimum', 'maximum', 'first', 'last'] as const) {
      validateSinglePackedView(output[name], ['float32'], `${id} output.${name}`);
    }
    for (const name of ['validCount', 'minimum', 'maximum', 'first', 'last'] as const) {
      if (output[name].length < this.slotCount) {
        throw new Error(`${id} output.${name} must hold cellCount * bucketCount rows`);
      }
    }
    validateCompactOutput(id, output.occupiedSlots);
    {
      const writableOutputs: Readonly<Record<string, GraphDataView | GraphVectorView | undefined>> =
        {
          validCount: output.validCount,
          minimum: output.minimum,
          maximum: output.maximum,
          first: output.first,
          last: output.last,
          ids: output.occupiedSlots.ids,
          count: output.occupiedSlots.status.count,
          overflow: output.occupiedSlots.status.overflow,
          candidateOverflow: output.occupiedSlots.status.candidateOverflow,
          requiredCount: output.occupiedSlots.status.requiredCount
        };
      const publicationPasses: readonly (readonly (
        | GraphDataView
        | GraphVectorView
        | undefined
      )[])[] = [
        [output.validCount, output.first, output.last],
        [output.validCount, output.minimum, output.maximum],
        [
          output.occupiedSlots.status.count,
          output.occupiedSlots.status.overflow,
          output.occupiedSlots.status.candidateOverflow,
          output.occupiedSlots.status.requiredCount,
          ...(output.occupiedSlots.ids.length < this.slotCount ? [output.occupiedSlots.ids] : [])
        ]
      ];
      validateDisjointWritableViews(id, writableOutputs, {separateDispatches: true});
      for (const fields of publicationPasses) {
        validateDisjointWritableViews(
          id,
          Object.fromEntries(
            fields.map((view, index) => [
              Object.entries(writableOutputs).find(([, candidate]) => candidate === view)?.[0] ??
                String(index),
              view
            ])
          )
        );
      }
    }
    validateGraphOutputsDisjointFromInputs(
      id,
      [
        output.validCount,
        output.minimum,
        output.maximum,
        output.first,
        output.last,
        output.occupiedSlots.ids,
        output.occupiedSlots.status.count,
        output.occupiedSlots.status.overflow,
        output.occupiedSlots.status.candidateOverflow,
        output.occupiedSlots.status.requiredCount
      ],
      [props.cellIds, props.timestamps, props.values, props.mask, props.parameters]
    );
  }

  /** Returns init, classify, extreme, row-tie, finish, compaction, and publish nodes in order. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {props, id, slotCount} = this;
    const {output, cellCount, bucketCount} = props;
    validateGraphChunkBindingRanges(graph, id, {
      cellIds: props.cellIds,
      timestamps: props.timestamps,
      values: props.values,
      mask: props.mask,
      parameters: props.parameters,
      validCount: output.validCount,
      minimum: output.minimum,
      maximum: output.maximum,
      first: output.first,
      last: output.last,
      occupiedIds: output.occupiedSlots.ids,
      count: output.occupiedSlots.status.count,
      overflow: output.occupiedSlots.status.overflow,
      candidateOverflow: output.occupiedSlots.status.candidateOverflow,
      requiredCount: output.occupiedSlots.status.requiredCount
    });
    const rows = props.values.length;
    const isWordMode = props.timestamps.format === 'uint32x2';
    // Per-row bindings: the timestamps and, in word mode, the two-word row time keys of the same
    // size (8 bytes a row, about 16.7 million rows on a default device).
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'timestamps',
      rows * props.timestamps.rowByteLength,
      'reduce values.length or process the rows in several calls'
    );
    if (!isWordMode) {
      // Word mode checks its eight-byte slot columns below; the four-byte columns need this one.
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        'slot columns',
        slotCount * 4,
        'reduce cellCount * bucketCount'
      );
    }
    if (isWordMode) {
      // The in-bucket time keys are two words per slot, so the key columns bind `8 * slotCount` bytes.
      const maximumWordSlotCount = getStorageBindingElementLimit(graph.device, 8);
      if (slotCount > maximumWordSlotCount) {
        throw new Error(
          `${id} cellCount * bucketCount must be at most ${maximumWordSlotCount} with uint32x2 times`
        );
      }
    }
    const scratchWords = Math.max(
      1,
      rows + (props.sorted ? 2 : 0),
      rows * (isWordMode ? 2 : 1),
      slotCount * (isWordMode ? 2 : 1)
    );
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'temporal scratch',
      scratchWords * 4,
      'reduce rows or slot count'
    );
    validateMaximumCount(
      id,
      'temporal scratch byteLength',
      scratchWords * 4,
      graph.device.limits.maxBufferSize
    );
    const u32 = (name: string, length: number) =>
      createTransientView(graph, `${id}-${name}`, 'uint32', length);
    const sorted = props.sorted === true;
    // Sorted mode keeps the range header `[firstRow, rowCount]` in the first two words of
    // `rowSlots`, which saves a storage binding in kernels that already bind eight. The per-row
    // entries then start at word 2 and hold range-relative rows.
    const rowSlotsBase = sorted ? '2u + ' : '';
    const rowSlots = u32('row-slots', rows + (sorted ? 2 : 0));
    // Word mode keeps a 64-bit offset inside the bucket as two keys: the high word at [0, count)
    // and the low word at [count, 2 * count), in the same buffer so no kernel gains a binding.
    const keyWords = isWordMode ? 2 : 1;
    const rowTimeKeys = u32('row-time-keys', keyWords * rows);
    const rowValueKeys = sorted ? u32('row-value-keys', rows) : undefined;
    const minKeys = u32('min-keys', slotCount);
    const maxKeys = u32('max-keys', slotCount);
    const firstTimeKeys = u32('first-time-keys', keyWords * slotCount);
    const lastTimeKeys = u32('last-time-keys', keyWords * slotCount);
    const firstRows = u32('first-rows', slotCount);
    const lastRows = u32('last-rows', slotCount);
    const occupied = u32('occupied', slotCount);
    const {validCount: counts} = output;
    const valueKeyExpression = rowValueKeys
      ? 'rowValueKeys[rowValueKeysOffset + index]'
      : 'getOrderedKey(values[valuesOffset + index])';
    const read = (name: string, view: GraphDataView, type: 'u32' | 'f32'): WGSLKernelBinding => ({
      name,
      view,
      type,
      access: 'read'
    });
    const write = (
      name: string,
      view: GraphDataView,
      type: 'u32' | 'f32' | 'atomic<u32>' = 'u32'
    ): WGSLKernelBinding => ({name, view, type, access: 'read_write'});
    const nodes: GPUCommandNode<Parameters>[] = [];
    // Gates the per-row kernels on the GPU-resident range: ceil(rowCount / 256) workgroups of the
    // static bounded layout. All gated kernels use the 256-wide workgroup of the dispatch.
    let rowDispatch: WGSLActiveCountDispatch<Parameters> | undefined;
    if (sorted) {
      nodes.push(
        createTemporalReductionRangeNode<Parameters>(graph, {
          id: `${id}-range-search`,
          timestamps: props.timestamps,
          parameters: props.parameters,
          rowSlots,
          bucketCount
        })
      );
      rowDispatch = createWGSLActiveCountDispatch(graph, {
        id: `${id}-range-dispatch`,
        operation: OPERATION,
        count: rowSlots,
        countRow: 1,
        maximumItemCount: rows,
        workgroupSize: SORTED_WORKGROUP_SIZE
      });
      nodes.push(rowDispatch.updateNode);
    }

    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-init`,
        operation: OPERATION,
        variant: 'init',
        bindings: [
          write('counts', counts),
          write('minKeys', minKeys),
          write('maxKeys', maxKeys),
          write('firstTimeKeys', firstTimeKeys),
          write('lastTimeKeys', lastTimeKeys),
          write('firstRows', firstRows),
          write('lastRows', lastRows)
        ],
        invocationCount: slotCount,
        body: `counts[countsOffset + index] = 0u;
  minKeys[minKeysOffset + index] = 0xffffffffu;
  maxKeys[maxKeysOffset + index] = 0u;
  firstTimeKeys[firstTimeKeysOffset + index] = 0xffffffffu;
  lastTimeKeys[lastTimeKeysOffset + index] = 0u;${
    isWordMode
      ? `
  firstTimeKeys[firstTimeKeysOffset + ${slotCount}u + index] = 0xffffffffu;
  lastTimeKeys[lastTimeKeysOffset + ${slotCount}u + index] = 0u;`
      : ''
  }
  firstRows[firstRowsOffset + index] = 0xffffffffu;
  lastRows[lastRowsOffset + index] = 0xffffffffu;`
      })
    );

    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-classify`,
        operation: OPERATION,
        variant: isWordMode ? 'classify-words' : 'classify',
        bindings: [
          read('cellIds', props.cellIds, 'u32'),
          read('timestamps', props.timestamps, isWordMode ? 'u32' : 'f32'),
          read('values', props.values, 'f32'),
          ...(props.mask ? [read('rowMask', props.mask, 'u32')] : []),
          read('params', props.parameters, isWordMode ? 'u32' : 'f32'),
          write('rowSlots', rowSlots),
          write('rowTimeKeys', rowTimeKeys),
          ...(rowValueKeys ? [write('rowValueKeys', rowValueKeys)] : [])
        ],
        invocationCount: rows,
        ...(sorted
          ? {workgroupSize: SORTED_WORKGROUP_SIZE, condition: rowDispatch!.condition}
          : {}),
        declarations: `const CELL_COUNT: u32 = ${cellCount}u;
const BUCKET_COUNT: u32 = ${bucketCount}u;
${ORDERED_KEY_WGSL}
${isWordMode ? `${TIME_WORDS_WGSL}\n${TEMPORAL_REDUCTION_WORD_DIVISION_WGSL}` : ''}`,
        body: `${
          sorted
            ? `let rangeFirstRow = rowSlots[rowSlotsOffset];
  let rangeRowCount = rowSlots[rowSlotsOffset + 1u];
  rowSlots[rowSlotsOffset + 2u + index] = ${NO_SLOT};
  if (index >= rangeRowCount) {
    return;
  }
  let row = rangeFirstRow + index;`
            : `rowSlots[rowSlotsOffset + index] = ${NO_SLOT};
  let row = index;`
        }
  let cell = cellIds[cellIdsOffset + row];
  let value = values[valuesOffset + row];
  if (cell >= CELL_COUNT || isNanBits(value)) {
    return;
  }
  ${props.mask ? 'if (rowMask[rowMaskOffset + row] == 0u) {\n    return;\n  }' : ''}
  var bucket: u32;
  var timeKey: u32;
  var timeKeyLow = 0u;
  ${isWordMode ? WORD_BUCKET_BODY : FLOAT_BUCKET_BODY}
  rowSlots[rowSlotsOffset + ${rowSlotsBase}index] = cell * BUCKET_COUNT + bucket;
  rowTimeKeys[rowTimeKeysOffset + index] = timeKey;${
    isWordMode ? `\n  rowTimeKeys[rowTimeKeysOffset + ${rows}u + index] = timeKeyLow;` : ''
  }${rowValueKeys ? '\n  rowValueKeys[rowValueKeysOffset + index] = getOrderedKey(value);' : ''}`
      })
    );

    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-extremes`,
        operation: OPERATION,
        variant: 'extremes',
        bindings: [
          read('rowSlots', rowSlots, 'u32'),
          read('rowTimeKeys', rowTimeKeys, 'u32'),
          rowValueKeys
            ? read('rowValueKeys', rowValueKeys, 'u32')
            : read('values', props.values, 'f32'),
          write('counts', counts, 'atomic<u32>'),
          write('minKeys', minKeys, 'atomic<u32>'),
          write('maxKeys', maxKeys, 'atomic<u32>'),
          write('firstTimeKeys', firstTimeKeys, 'atomic<u32>'),
          write('lastTimeKeys', lastTimeKeys, 'atomic<u32>')
        ],
        invocationCount: rows,
        ...(sorted ? {condition: rowDispatch!.condition} : {}),
        // With few slots every row contends on the same handful of counters, so each workgroup
        // reduces into workgroup-private tables and flushes once per occupied slot. Integer add,
        // min and max are associative, so the result is unchanged.
        ...(slotCount <= PRIVATIZED_SLOT_LIMIT
          ? {
              guardIndex: false,
              declarations: `${ORDERED_KEY_WGSL}
const SLOT_COUNT: u32 = ${slotCount}u;
var<workgroup> localCounts: array<atomic<u32>, ${slotCount}>;
var<workgroup> localMinimums: array<atomic<u32>, ${slotCount}>;
var<workgroup> localMaximums: array<atomic<u32>, ${slotCount}>;
var<workgroup> localFirstTimes: array<atomic<u32>, ${slotCount}>;
var<workgroup> localLastTimes: array<atomic<u32>, ${slotCount}>;`,
              // No early return: every invocation of a workgroup must reach the barriers.
              body: `for (var slot = localInvocationIndex; slot < SLOT_COUNT; slot += 256u) {
    atomicStore(&localCounts[slot], 0u);
    atomicStore(&localMinimums[slot], 0xffffffffu);
    atomicStore(&localMaximums[slot], 0u);
    atomicStore(&localFirstTimes[slot], 0xffffffffu);
    atomicStore(&localLastTimes[slot], 0u);
  }
  workgroupBarrier();
  if (index < INVOCATION_COUNT) {
    let slot = rowSlots[rowSlotsOffset + ${rowSlotsBase}index];
    if (slot != ${NO_SLOT}) {
      let valueKey = ${valueKeyExpression};
      let timeKey = rowTimeKeys[rowTimeKeysOffset + index];
      atomicAdd(&localCounts[slot], 1u);
      atomicMin(&localMinimums[slot], valueKey);
      atomicMax(&localMaximums[slot], valueKey);
      atomicMin(&localFirstTimes[slot], timeKey);
      atomicMax(&localLastTimes[slot], timeKey);
    }
  }
  workgroupBarrier();
  for (var slot = localInvocationIndex; slot < SLOT_COUNT; slot += 256u) {
    let count = atomicLoad(&localCounts[slot]);
    if (count != 0u) {
      atomicAdd(&counts[countsOffset + slot], count);
      atomicMin(&minKeys[minKeysOffset + slot], atomicLoad(&localMinimums[slot]));
      atomicMax(&maxKeys[maxKeysOffset + slot], atomicLoad(&localMaximums[slot]));
      atomicMin(&firstTimeKeys[firstTimeKeysOffset + slot], atomicLoad(&localFirstTimes[slot]));
      atomicMax(&lastTimeKeys[lastTimeKeysOffset + slot], atomicLoad(&localLastTimes[slot]));
    }
  }`
            }
          : {
              declarations: ORDERED_KEY_WGSL,
              ...(sorted ? {workgroupSize: SORTED_WORKGROUP_SIZE} : {}),
              body: `let slot = rowSlots[rowSlotsOffset + ${rowSlotsBase}index];
  if (slot == ${NO_SLOT}) {
    return;
  }
  let valueKey = ${valueKeyExpression};
  let timeKey = rowTimeKeys[rowTimeKeysOffset + index];
  atomicAdd(&counts[countsOffset + slot], 1u);
  atomicMin(&minKeys[minKeysOffset + slot], valueKey);
  atomicMax(&maxKeys[maxKeysOffset + slot], valueKey);
  atomicMin(&firstTimeKeys[firstTimeKeysOffset + slot], timeKey);
  atomicMax(&lastTimeKeys[lastTimeKeysOffset + slot], timeKey);`
            })
      })
    );

    if (isWordMode) {
      // The extremes kernel ordered the high words of the in-bucket offsets. Among the rows whose
      // high word is the slot's first (last), the lowest (highest) low word completes the exact
      // 64-bit first (last) offset.
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-time-low-words`,
          operation: OPERATION,
          variant: 'time-low-words',
          bindings: [
            read('rowSlots', rowSlots, 'u32'),
            read('rowTimeKeys', rowTimeKeys, 'u32'),
            write('firstTimeKeys', firstTimeKeys, 'atomic<u32>'),
            write('lastTimeKeys', lastTimeKeys, 'atomic<u32>')
          ],
          invocationCount: rows,
          ...(sorted
            ? {workgroupSize: SORTED_WORKGROUP_SIZE, condition: rowDispatch!.condition}
            : {}),
          body: `let slot = rowSlots[rowSlotsOffset + ${rowSlotsBase}index];
  if (slot == ${NO_SLOT}) {
    return;
  }
  let timeKeyHigh = rowTimeKeys[rowTimeKeysOffset + index];
  let timeKeyLow = rowTimeKeys[rowTimeKeysOffset + ${rows}u + index];
  if (timeKeyHigh == atomicLoad(&firstTimeKeys[firstTimeKeysOffset + slot])) {
    atomicMin(&firstTimeKeys[firstTimeKeysOffset + ${slotCount}u + slot], timeKeyLow);
  }
  if (timeKeyHigh == atomicLoad(&lastTimeKeys[lastTimeKeysOffset + slot])) {
    atomicMax(&lastTimeKeys[lastTimeKeysOffset + ${slotCount}u + slot], timeKeyLow);
  }`
        })
      );
    }

    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-tie-rows`,
        operation: OPERATION,
        variant: 'tie-rows',
        bindings: [
          read('rowSlots', rowSlots, 'u32'),
          read('rowTimeKeys', rowTimeKeys, 'u32'),
          read('firstTimeKeys', firstTimeKeys, 'u32'),
          read('lastTimeKeys', lastTimeKeys, 'u32'),
          write('firstRows', firstRows, 'atomic<u32>'),
          write('lastRows', lastRows, 'atomic<u32>')
        ],
        invocationCount: rows,
        ...(sorted
          ? {workgroupSize: SORTED_WORKGROUP_SIZE, condition: rowDispatch!.condition}
          : {}),
        body: `let slot = rowSlots[rowSlotsOffset + ${rowSlotsBase}index];
  if (slot == ${NO_SLOT}) {
    return;
  }
  let timeKey = rowTimeKeys[rowTimeKeysOffset + index];
  ${sorted ? 'let row = rowSlots[rowSlotsOffset] + index;' : 'let row = index;'}
  ${
    isWordMode
      ? `let timeKeyLow = rowTimeKeys[rowTimeKeysOffset + ${rows}u + index];
  if (timeKey == firstTimeKeys[firstTimeKeysOffset + slot] &&
      timeKeyLow == firstTimeKeys[firstTimeKeysOffset + ${slotCount}u + slot]) {
    atomicMin(&firstRows[firstRowsOffset + slot], row);
  }
  if (timeKey == lastTimeKeys[lastTimeKeysOffset + slot] &&
      timeKeyLow == lastTimeKeys[lastTimeKeysOffset + ${slotCount}u + slot]) {
    atomicMin(&lastRows[lastRowsOffset + slot], row);
  }`
      : `if (timeKey == firstTimeKeys[firstTimeKeysOffset + slot]) {
    atomicMin(&firstRows[firstRowsOffset + slot], row);
  }
  if (timeKey == lastTimeKeys[lastTimeKeysOffset + slot]) {
    atomicMin(&lastRows[lastRowsOffset + slot], row);
  }`
  }`
      })
    );

    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-finish-values`,
        operation: OPERATION,
        variant: 'finish-values',
        // Keep retained counts compatible with packed writable first/last fields.
        bindings: [
          read('values', props.values, 'f32'),
          read('firstRows', firstRows, 'u32'),
          read('lastRows', lastRows, 'u32'),
          write('counts', counts, 'u32'),
          write('firstOut', output.first, 'f32'),
          write('lastOut', output.last, 'f32'),
          write('occupied', occupied)
        ],
        invocationCount: slotCount,
        declarations: ORDERED_KEY_WGSL,
        // Empty slots retain the missing row sentinel, which must never index values.
        body: `let count = counts[countsOffset + index];
  if (count == 0u) {
    occupied[occupiedOffset + index] = 0u;
    firstOut[firstOutOffset + index] = getNaN();
    lastOut[lastOutOffset + index] = getNaN();
    return;
  }
  occupied[occupiedOffset + index] = 1u;
  firstOut[firstOutOffset + index] = values[valuesOffset + firstRows[firstRowsOffset + index]];
  lastOut[lastOutOffset + index] = values[valuesOffset + lastRows[lastRowsOffset + index]];`
      })
    );

    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-finish-extrema`,
        operation: OPERATION,
        variant: 'finish-extrema',
        bindings: [
          read('minKeys', minKeys, 'u32'),
          read('maxKeys', maxKeys, 'u32'),
          write('counts', counts, 'u32'),
          write('minOut', output.minimum, 'f32'),
          write('maxOut', output.maximum, 'f32')
        ],
        invocationCount: slotCount,
        declarations: ORDERED_KEY_WGSL,
        body: `let isOccupied = counts[countsOffset + index] != 0u;
  let nan = getNaN();
  minOut[minOutOffset + index] = select(nan, decodeOrderedKey(minKeys[minKeysOffset + index]), isOccupied);
  maxOut[maxOutOffset + index] = select(nan, decodeOrderedKey(maxKeys[maxKeysOffset + index]), isOccupied);`
      })
    );

    // Compact straight into the caller's IDs when they can hold every slot; otherwise compact into
    // full-size scratch and let the publish kernel copy the bounded prefix.
    const direct = output.occupiedSlots.ids.length >= slotCount;
    const total = u32('total', 1);
    const compactIds = direct ? output.occupiedSlots.ids : u32('compact-ids', slotCount);
    nodes.push(
      ...new GPUVisibilityWorkflow({
        id: `${id}-compact`,
        predicates: [{kind: 'selection', mask: occupied}],
        output: compactIds,
        count: total
      }).getCommandNodes(graph)
    );
    nodes.push(
      createPublishNode<Parameters>(graph, {
        id: `${id}-publish`,
        operation: OPERATION,
        requiredCount: total,
        compactIds: direct ? undefined : compactIds,
        output: output.occupiedSlots
      })
    );
    return nodes;
  }
}

/** Order-preserving u32 encoding of f32 and NaN test by bits, shared by several kernels. */
const ORDERED_KEY_WGSL = /* wgsl */ `
// WGSL rejects NaN constants, so build one from a runtime bit pattern.
${GET_NAN_WGSL}

${IS_NAN_BITS_WGSL}

${GET_ORDERED_KEY_WGSL}

${DECODE_ORDERED_KEY_WGSL}
`;

const FLOAT_BUCKET_BODY = /* wgsl */ `let time = timestamps[timestampsOffset + row];
  let origin = params[paramsOffset];
  let width = params[paramsOffset + 1u];
  if (isNanBits(time) || isNanBits(origin) || isNanBits(width)) {
    return;
  }
  if (!(width > 0.0) || (bitcast<u32>(width) & 0x7fffffffu) == 0x7f800000u) {
    return;
  }
  let difference = time - origin;
  // A reciprocal of widths near 1e38 is subnormal and Metal may flush it to zero.
  // Shift exponents in integer bits: arithmetic scaling could be canceled by fast-math.
  var quotientNumerator = difference;
  var quotientDenominator = width;
  let widthBits = bitcast<u32>(width);
  let widthExponent = (widthBits >> 23u) & 255u;
  if (widthExponent >= 253u) {
    let differenceBits = bitcast<u32>(difference);
    let differenceMagnitude = differenceBits & 0x7fffffffu;
    if (differenceMagnitude >= 0x7f800000u) { return; }
    if ((differenceBits & 0x80000000u) != 0u && differenceMagnitude != 0u) { return; }
    let exponentShift = widthExponent - 127u;
    let differenceExponent = (differenceBits >> 23u) & 255u;
    quotientDenominator = bitcast<f32>((widthBits & 0x007fffffu) | 0x3f800000u);
    quotientNumerator = 0.0;
    if (differenceExponent > exponentShift) {
      quotientNumerator = bitcast<f32>((differenceBits & 0x807fffffu) | ((differenceExponent - exponentShift) << 23u));
    }
  }
  var bucketFloat = floor(quotientNumerator / quotientDenominator);
  if (isNanBits(bucketFloat) || bucketFloat < -1.0 || bucketFloat > f32(BUCKET_COUNT) + 1.0) {
    return;
  }
  // Correct the estimate with correctly rounded products: one step down, then one step up.
  if (difference < bucketFloat * width) {
    bucketFloat = bucketFloat - 1.0;
  } else if (difference >= (bucketFloat + 1.0) * width) {
    bucketFloat = bucketFloat + 1.0;
  }
  if (bucketFloat < 0.0 || bucketFloat >= f32(BUCKET_COUNT)) {
    return;
  }
  bucket = u32(bucketFloat);
  timeKey = getOrderedKey(select(time, 0.0, time == 0.0));`;

const WORD_BUCKET_BODY = /* wgsl */ `let origin = vec2<u32>(params[paramsOffset], params[paramsOffset + 1u]);
  let width = vec2<u32>(params[paramsOffset + 2u], params[paramsOffset + 3u]);
  if (width.x == 0u && width.y == 0u) {
    return;
  }
  let time = vec2<u32>(timestamps[timestampsOffset + 2u * row], timestamps[timestampsOffset + 2u * row + 1u]);
  // Exact signed order first: the sign of a wrapped difference is wrong when |time - origin| >=
  // 2^63. Past the check, time - origin is a non-negative value below 2^64 (unsigned words).
  if (timeWordsCompare(time, origin) < 0i) {
    return;
  }
  let difference = timeWordsSubtract(time, origin);
  // Exact 64-bit by 64-bit division; the remainder is the 64-bit offset inside the bucket.
  let division = divideTimeDifference(difference, width);
  if (division.overflow || division.quotient >= BUCKET_COUNT) {
    return;
  }
  bucket = division.quotient;
  timeKey = division.remainder.y;
  timeKeyLow = division.remainder.x;`;
