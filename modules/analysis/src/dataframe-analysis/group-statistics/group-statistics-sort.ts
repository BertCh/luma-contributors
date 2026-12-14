// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView,
  type GPUGraphVectorView as GraphVectorView
} from '@luma.gl/graph/api';
import {GPUScan, GPUUint32Gather} from '@luma.gl/graph/gpu-primitives';
import {createStableLexicographicIndexSortNodes} from '../../analysis-core/kernels/stable-lexicographic-index-sort';
import type {
  GPUCardinalityPort,
  GPUOverflowStatusPort
} from '../../analysis-core/kernels/gpu-contributor-types';
import {createPublishNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {createGroupStatisticsKernelNode} from './group-statistics-kernel';
import {getGraphViewChunks} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GROUP_NONE, readBinding, writeBinding} from './group-statistics-common';

/**
 * Sorted-group layout shared by every column reduction.
 *
 * Valid rows (mask set, key not all-ones) are stable-sorted by key; each group is a contiguous
 * range `[offsets[g], offsets[g + 1])` of the sorted order, for `g < min(groupTotal, capacity)`.
 *
 * @internal
 */
export type GroupStructure = {
  rowCount: number;
  capacity: number;
  twoWords: boolean;
  /** Source row of each sorted position (stable, so ties keep ascending row order). */
  permutation: GraphDataView<'uint32'>;
  /**
   * Low key word per source row. Invalid rows hold `0xffffffff`, or `keyCount` in dense mode so
   * the low word fits in {@link lowKeyBits}.
   */
  keyLow: GraphDataView<'uint32'>;
  /** Significant bits of {@link keyLow}: 32, or enough for `keyCount` in dense mode. */
  lowKeyBits: number;
  /** High key word per source row (64-bit keys only). */
  keyHigh?: GraphDataView<'uint32'>;
  /** Row indices `0..rowCount-1`. */
  rowIds: GraphDataView<'uint32'>;
  /** `capacity + 1` sorted-order group start offsets (valid for `g <= groupCount`). */
  offsets: GraphDataView<'uint32'>;
  /** One-row unclamped group total. */
  groupTotal: GraphDataView<'uint32'>;
  /** Group index of each sorted position, or {@link GROUP_NONE}. */
  positionGroups: GraphDataView<'uint32'>;
  /** Group index of each source row, or {@link GROUP_NONE}. */
  rowGroups: GraphDataView<'uint32'>;
};

/**
 * Appends a stable LSD sort by `(high, low)` key words that starts from an existing row order.
 *
 * When `initialRows` is omitted the identity order is used. Because every pass is stable, rows
 * that share a key keep the order of `initialRows` (for value-sorted columns: ascending value,
 * then ascending row). Returns the final row permutation.
 *
 * @internal
 */
export function getKeyOrderNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    keyLow: GraphDataView<'uint32'>;
    keyHigh?: GraphDataView<'uint32'>;
    rowIds: GraphDataView<'uint32'>;
    initialRows?: GraphDataView<'uint32'>;
    /** Significant bits of `keyLow`. Fewer bits mean fewer radix passes. Default 32. */
    lowKeyBits?: number;
  }
): {
  nodes: GPUCommandNode<Parameters>[];
  permutation: GraphDataView<'uint32'>;
  /** `keyLow` in sorted order when there is no `keyHigh` and no `initialRows`. */
  sortedKeyLow?: GraphDataView<'uint32'>;
  /** `keyHigh` in sorted order when sorting two-word keys. */
  sortedKeyHigh?: GraphDataView<'uint32'>;
} {
  const {id, keyLow, keyHigh, rowIds} = props;
  const sorted = createStableLexicographicIndexSortNodes(graph, {
    id,
    operation: 'GPUGroupStatistics',
    indices: props.initialRows ?? rowIds,
    indicesAreIdentity: !props.initialRows,
    keys: [...(keyHigh ? [{view: keyHigh}] : []), {view: keyLow, keyBits: props.lowKeyBits ?? 32}]
  });
  const sortedKeyLow = keyHigh || props.initialRows ? undefined : sorted.sortedPrimaryKeys;
  return {
    nodes: [...sorted.nodes],
    permutation: sorted.sortedIndices,
    sortedKeyLow,
    sortedKeyHigh: keyHigh ? sorted.sortedPrimaryKeys : undefined
  };
}

/**
 * Builds the key words, the stable key sort, group boundaries and offsets, per-row group indices,
 * and writes `output.keys`, `output.rowCount` and the clamped count / overflow / total.
 *
 * @internal
 */
export function getGroupStructureNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    operation: string;
    keys: GraphDataView<'uint32' | 'uint32x2'> | GraphVectorView<'uint32' | 'uint32x2'>;
    mask?: GraphDataView<'uint32'> | GraphVectorView<'uint32'>;
    /** Dense mode: `uint32` keys in `[0, keyCount)` index the groups directly. */
    keyCount?: number;
    output: {
      keys: GraphDataView<'uint32' | 'uint32x2'>;
      rowCount: GraphDataView<'uint32'>;
      status: GPUCardinalityPort & GPUOverflowStatusPort;
    };
  }
): {nodes: GPUCommandNode<Parameters>[]; structure: GroupStructure} {
  const {id, operation, output} = props;
  const rowCount = props.keys.length;
  const capacity = output.rowCount.length;
  const twoWords = props.keys.format === 'uint32x2';
  const keyCount = props.keyCount;
  const dense = keyCount !== undefined;
  // Dense keys are below `keyCount`, so invalid rows can sort last with the key `keyCount` and
  // every key sort covers only the significant bits instead of all 32.
  const invalidLowKey = dense ? keyCount : 0xffffffff;
  const lowKeyBits = dense ? Math.max(1, 32 - Math.clz32(keyCount)) : 32;
  const u32 = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', length);
  const nodes: GPUCommandNode<Parameters>[] = [];

  // 1. Key words and row ids. Invalid rows get the largest key (all ones, or `keyCount` in dense
  // mode) so they sort last.
  const keyLow = u32('key-low', rowCount);
  const keyHigh = twoWords ? u32('key-high', rowCount) : undefined;
  const rowIds = u32('row-ids', rowCount);
  let rowOffset = 0;
  const keyChunks = getGraphViewChunks(props.keys);
  const maskChunks = props.mask ? getGraphViewChunks(props.mask) : undefined;
  for (const [chunkIndex, keys] of keyChunks.entries()) {
    const mask = maskChunks?.[chunkIndex];
    if (keys.length === 0) continue;
    nodes.push(
      createGroupStatisticsKernelNode<Parameters>(graph, {
        id: keyChunks.length === 1 ? `${id}-prepare` : `${id}-prepare-${chunkIndex}`,
        operation,
        variant: 'prepare',
        bindings: [
          readBinding('keys', keys),
          ...(mask ? [readBinding('mask', mask)] : []),
          writeBinding('keyLow', keyLow),
          ...(keyHigh ? [writeBinding('keyHigh', keyHigh)] : []),
          writeBinding('rowIds', rowIds)
        ],
        invocationCount: keys.length,
        rowOffset,
        body: `let sourceRow = index + GROUP_ROW_OFFSET;
  ${
    twoWords
      ? `var low = keys[keysOffset + 2u * index];
  var high = keys[keysOffset + 2u * index + 1u];
  var isValid = !(low == 0xffffffffu && high == 0xffffffffu);`
      : `var low = keys[keysOffset + index];
  var isValid = low != 0xffffffffu;`
  }
  ${mask ? 'if (mask[maskOffset + index] == 0u) {\n    isValid = false;\n  }' : ''}
  ${dense ? `if (low >= ${keyCount}u) {\n    isValid = false;\n  }` : ''}
  if (!isValid) {
    low = ${invalidLowKey}u;
    ${twoWords ? 'high = 0xffffffffu;' : ''}
  }
  keyLow[keyLowOffset + sourceRow] = low;
  ${twoWords ? 'keyHigh[keyHighOffset + sourceRow] = high;' : ''}
  rowIds[rowIdsOffset + sourceRow] = sourceRow;`
      })
    );

    rowOffset += keys.length;
  }

  // 2. Stable sort by key.
  const order = getKeyOrderNodes<Parameters>(graph, {
    id: `${id}-order`,
    keyLow,
    keyHigh,
    rowIds,
    lowKeyBits
  });
  nodes.push(...order.nodes);
  const permutation = order.permutation;
  let sortedLow = order.sortedKeyLow;
  if (!sortedLow) {
    sortedLow = u32('sorted-low', rowCount);
    nodes.push(
      ...new GPUUint32Gather({
        id: `${id}-gather-sorted-low`,
        source: keyLow,
        indices: permutation,
        output: sortedLow
      }).getCommandNodes(graph)
    );
  }
  const sortedHigh = order.sortedKeyHigh;
  const sortedBindings = () => [
    readBinding('sortedLow', sortedLow),
    ...(sortedHigh ? [readBinding('sortedHigh', sortedHigh)] : [])
  ];
  const keyAt = (row: string) =>
    twoWords
      ? `vec2u(sortedHigh[sortedHighOffset + ${row}], sortedLow[sortedLowOffset + ${row}])`
      : `vec2u(0u, sortedLow[sortedLowOffset + ${row}])`;
  const keyDeclarations = `const TWO_WORDS: bool = ${twoWords};
fn isInvalidKey(key: vec2u) -> bool {
  return key.y == ${invalidLowKey}u && (!TWO_WORDS || key.x == 0xffffffffu);
}`;

  // 3. Group heads and the number of valid rows (a prefix of the sorted order).
  const heads = u32('heads', rowCount);
  const validCount = u32('valid-count', 1);
  nodes.push(
    createGroupStatisticsKernelNode<Parameters>(graph, {
      id: `${id}-heads`,
      operation,
      variant: 'heads',
      bindings: [
        ...sortedBindings(),
        writeBinding('heads', heads),
        writeBinding('validCount', validCount)
      ],
      invocationCount: rowCount,
      declarations: `const ROW_COUNT: u32 = ${rowCount}u;
${keyDeclarations}`,
      body: `let key = ${keyAt('index')};
  let isValid = !isInvalidKey(key);
  var isHead = isValid;
  if (isValid && index > 0u) {
    isHead = any(key != ${keyAt('index - 1u')});
  }
  heads[headsOffset + index] = select(0u, 1u, isHead);
  let isLastValid = isValid && (index + 1u == ROW_COUNT || isInvalidKey(${keyAt('index + 1u')}));
  if (isLastValid) {
    validCount[validCountOffset] = index + 1u;
  } else if (index == 0u && !isValid) {
    validCount[validCountOffset] = 0u;
  }`
    })
  );

  const offsets = u32('offsets', capacity + 1);
  const groupTotal = u32('group-total', 1);
  const positionGroups = u32('position-groups', rowCount);
  if (dense) {
    // 4-5 (dense). The group of a position is its key; offsets are binary-searched lower bounds,
    // so keys without rows get empty ranges.
    nodes.push(
      createGroupStatisticsKernelNode<Parameters>(graph, {
        id: `${id}-dense-offsets`,
        operation,
        variant: 'dense-offsets',
        bindings: [
          ...sortedBindings(),
          readBinding('validCount', validCount),
          writeBinding('offsets', offsets),
          writeBinding('groupTotal', groupTotal)
        ],
        invocationCount: capacity + 1,
        body: `var low = 0u;
  var high = validCount[validCountOffset];
  while (low < high) {
    let middle = (low + high) / 2u;
    if (sortedLow[sortedLowOffset + middle] < index) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  offsets[offsetsOffset + index] = low;
  if (index == 0u) {
    groupTotal[groupTotalOffset] = ${capacity}u;
  }`
      }),
      createGroupStatisticsKernelNode<Parameters>(graph, {
        id: `${id}-dense-position-groups`,
        operation,
        variant: 'dense-position-groups',
        bindings: [
          ...sortedBindings(),
          readBinding('validCount', validCount),
          writeBinding('positionGroups', positionGroups)
        ],
        invocationCount: rowCount,
        body: `positionGroups[positionGroupsOffset + index] =
    select(0xffffffffu, sortedLow[sortedLowOffset + index], index < validCount[validCountOffset]);`
      })
    );
  } else {
    // 4. Exclusive scan of heads gives each head its group index.
    const groupIndices = u32('group-indices', rowCount);
    nodes.push(
      ...new GPUScan({
        id: `${id}-scan`,
        input: heads,
        output: groupIndices,
        mode: 'exclusive'
      }).getCommandNodes(graph)
    );

    // 5. Offsets of the first `capacity + 1` groups, the unclamped total, and per-position groups.
    nodes.push(
      createGroupStatisticsKernelNode<Parameters>(graph, {
        id: `${id}-offsets`,
        operation,
        variant: 'offsets',
        bindings: [
          readBinding('heads', heads),
          readBinding('groupIndices', groupIndices),
          readBinding('validCount', validCount),
          writeBinding('offsets', offsets),
          writeBinding('groupTotal', groupTotal),
          writeBinding('positionGroups', positionGroups)
        ],
        invocationCount: rowCount,
        declarations: `const ROW_COUNT: u32 = ${rowCount}u;
const CAPACITY: u32 = ${capacity}u;`,
        body: `let isHead = heads[headsOffset + index] != 0u;
  let group = groupIndices[groupIndicesOffset + index] + select(0u, 1u, isHead) - 1u;
  let isValid = index < validCount[validCountOffset];
  positionGroups[positionGroupsOffset + index] = select(0xffffffffu, group, isValid && group < CAPACITY);
  if (isHead && group <= CAPACITY) {
    offsets[offsetsOffset + group] = index;
  }
  if (index == 0u) {
    let last = ROW_COUNT - 1u;
    let total = groupIndices[groupIndicesOffset + last] + heads[headsOffset + last];
    groupTotal[groupTotalOffset] = total;
    if (total <= CAPACITY) {
      offsets[offsetsOffset + total] = validCount[validCountOffset];
    }
  }`
      })
    );
  }

  // 6. Group index per source row (every row appears once in the permutation).
  const rowGroups = u32('row-groups', rowCount);
  nodes.push(
    createGroupStatisticsKernelNode<Parameters>(graph, {
      id: `${id}-row-groups`,
      operation,
      variant: 'row-groups',
      bindings: [
        readBinding('permutation', permutation),
        readBinding('positionGroups', positionGroups),
        writeBinding('rowGroups', rowGroups)
      ],
      invocationCount: rowCount,
      body: `rowGroups[rowGroupsOffset + permutation[permutationOffset + index]] =
    positionGroups[positionGroupsOffset + index];`
    })
  );

  // 7. Output keys and counts, one invocation per output row.
  if (dense) {
    nodes.push(
      createGroupStatisticsKernelNode<Parameters>(graph, {
        id: `${id}-groups`,
        operation,
        variant: 'dense-groups',
        bindings: [
          readBinding('offsets', offsets),
          writeBinding('keysOut', output.keys),
          writeBinding('countsOut', output.rowCount)
        ],
        invocationCount: capacity,
        body: `keysOut[keysOutOffset + index] = index;
  countsOut[countsOutOffset + index] = offsets[offsetsOffset + index + 1u] - offsets[offsetsOffset + index];`
      })
    );
  } else {
    nodes.push(
      createGroupStatisticsKernelNode<Parameters>(graph, {
        id: `${id}-groups`,
        operation,
        variant: 'groups',
        bindings: [
          readBinding('offsets', offsets),
          readBinding('groupTotal', groupTotal),
          ...sortedBindings(),
          writeBinding('keysOut', output.keys),
          writeBinding('countsOut', output.rowCount)
        ],
        invocationCount: capacity,
        declarations: `const CAPACITY: u32 = ${capacity}u;
const GROUP_NONE: u32 = ${GROUP_NONE}u;`,
        body: `if (index >= min(groupTotal[groupTotalOffset], CAPACITY)) {
    ${twoWords ? 'keysOut[keysOutOffset + 2u * index] = 0xffffffffu;\n    keysOut[keysOutOffset + 2u * index + 1u] = 0xffffffffu;' : 'keysOut[keysOutOffset + index] = 0xffffffffu;'}
    countsOut[countsOutOffset + index] = 0u;
    return;
  }
  let begin = offsets[offsetsOffset + index];
  let key = ${keyAt('begin')};
  ${
    twoWords
      ? 'keysOut[keysOutOffset + 2u * index] = key.y;\n  keysOut[keysOutOffset + 2u * index + 1u] = key.x;'
      : 'keysOut[keysOutOffset + index] = key.y;'
  }
  countsOut[countsOutOffset + index] = offsets[offsetsOffset + index + 1u] - begin;`
      })
    );
  }

  // 8. Clamped count, overflow and total.
  nodes.push(
    createPublishNode<Parameters>(graph, {
      id: `${id}-publish`,
      operation,
      requiredCount: groupTotal,
      output: {
        ids: output.rowCount,
        status: output.status
      }
    })
  );

  return {
    nodes,
    structure: {
      rowCount,
      capacity,
      twoWords,
      permutation,
      keyLow,
      lowKeyBits,
      keyHigh,
      rowIds,
      offsets,
      groupTotal,
      positionGroups,
      rowGroups
    }
  };
}
