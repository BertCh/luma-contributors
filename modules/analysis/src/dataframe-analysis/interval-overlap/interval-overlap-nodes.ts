// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {createSaturatedCountScanNodes} from '../../analysis-core/kernels/scan-total';
import {createStableLexicographicIndexSortNodes} from '../../analysis-core/kernels/stable-lexicographic-index-sort';
import {
  createFillNode,
  createWGSLActiveCountDispatch,
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {TIME_WORDS_WGSL} from '../time-window-filter/time-words';
import type {
  GPUIntervalOverlapJoinOutput,
  GPUIntervalOverlapJoinProps
} from './gpu-interval-overlap-join';
import {
  INTERVAL_OVERLAP_JOIN_OPERATION,
  INTERVAL_OVERLAP_JOIN_PAIR_WORKGROUP_SIZE,
  INTERVAL_OVERLAP_ROW_CLASS
} from './interval-overlap-parameters';

const OPERATION = INTERVAL_OVERLAP_JOIN_OPERATION;
type Uint32View = GraphDataView<'uint32'>;
type TimeView = GraphDataView<'uint32x2'>;
type JoinInputs = Omit<GPUIntervalOverlapJoinProps, 'id' | 'output' | 'temporalContext'>;

type IntervalSide = {
  name: 'left' | 'right';
  starts: TimeView;
  ends: TimeView;
  mask?: Uint32View;
  sourceIds?: Uint32View;
  ownerOffset: number;
};

type IntervalIndex = {keys: Uint32View; rows: Uint32View; rowCount: number};
type SortColumns = {lowKeys: Uint32View; highKeys: Uint32View; rows: Uint32View};

const TIME_ENDPOINTS_WGSL = /* wgsl */ `
fn readStart(row: u32) -> vec2<u32> {
  let word = intervalStartsOffset + 2u * row;
  return vec2<u32>(intervalStarts[word], intervalStarts[word + 1u]);
}

fn readEnd(row: u32) -> vec2<u32> {
  let word = intervalEndsOffset + 2u * row;
  return vec2<u32>(intervalEnds[word], intervalEnds[word + 1u]);
}

// As in GPUAsOfJoin, bias the high word for unsigned sorting and searching. The key is
// (high, low) inside searches, while packed storage remains (low, high).
fn getTimeOrderKey(words: vec2<u32>) -> vec2<u32> {
  return vec2<u32>(words.y ^ 0x80000000u, words.x);
}
`;

/** Declares all scratch and commands in dependency order. @internal */
export function getIntervalOverlapJoinNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  inputs: JoinInputs,
  output: GPUIntervalOverlapJoinOutput
): readonly GPUCommandNode<Parameters>[] {
  const left: IntervalSide = {
    name: 'left',
    starts: inputs.leftStarts,
    ends: inputs.leftEnds,
    mask: inputs.leftMask,
    sourceIds: inputs.leftSourceIds,
    ownerOffset: 0
  };
  const right: IntervalSide = {
    name: 'right',
    starts: inputs.rightStarts,
    ends: inputs.rightEnds,
    mask: inputs.rightMask,
    sourceIds: inputs.rightSourceIds,
    ownerOffset: left.starts.length
  };
  const sides = [left, right];
  const nodes: GPUCommandNode<Parameters>[] = [];
  const scratchId = `${id}-internal`;
  const rowCount = left.starts.length + right.starts.length;
  const hasBothSides = left.starts.length > 0 && right.starts.length > 0;
  const scratch = (name: string, length: number) =>
    createContributorTransientView(graph, `${scratchId}-${name}`, 'uint32', length);
  const rowClasses = rowCount > 0 ? scratch('row-classes', rowCount) : undefined;
  const indexes = sides.map(side => {
    const sideCount = side.starts.length;
    if (sideCount === 0 || !rowClasses) return undefined;
    const columns = hasBothSides
      ? {
          lowKeys: scratch(`${side.name}-low-keys`, sideCount),
          highKeys: scratch(`${side.name}-high-keys`, sideCount),
          rows: scratch(`${side.name}-original-rows`, sideCount)
        }
      : undefined;
    nodes.push(createClassifyNode(graph, id, side, rowClasses, columns));
    if (!columns) return undefined;

    const sorted = createStableLexicographicIndexSortNodes(graph, {
      id: `${scratchId}-${side.name}-sort`,
      operation: OPERATION,
      indices: columns.rows,
      indicesAreIdentity: true,
      keys: [{view: columns.highKeys}, {view: columns.lowKeys}]
    });
    const keys = scratch(`${side.name}-sorted-time-keys`, sideCount * 2);
    nodes.push(
      ...sorted.nodes,
      createWGSLKernelNode(graph, {
        id: `${id}-${side.name}-pack-keys`,
        operation: OPERATION,
        invocationCount: sideCount,
        bindings: [
          bind('sortedRows', sorted.sortedIndices),
          bind('sortedHighKeys', sorted.sortedPrimaryKeys),
          bind('originalLowKeys', columns.lowKeys),
          bind('sortedKeys', keys, 'read_write')
        ],
        body: /* wgsl */ `
  let sourceRow = sortedRows[sortedRowsOffset + index];
  let word = sortedKeysOffset + 2u * index;
  sortedKeys[word] = originalLowKeys[originalLowKeysOffset + sourceRow];
  sortedKeys[word + 1u] = sortedHighKeys[sortedHighKeysOffset + index];`
      })
    );
    return {keys, rows: sorted.sortedIndices, rowCount: sideCount};
  });

  const diagnostics = [
    {name: 'masked', code: INTERVAL_OVERLAP_ROW_CLASS.masked, output: output.status.maskedCount},
    {name: 'empty', code: INTERVAL_OVERLAP_ROW_CLASS.empty, output: output.status.emptyCount},
    {name: 'invalid', code: INTERVAL_OVERLAP_ROW_CLASS.reversed, output: output.status.invalidCount}
  ];
  if (rowClasses) {
    const flags = diagnostics.map(diagnostic => scratch(`${diagnostic.name}-flags`, rowCount));
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-diagnostic-flags`,
        operation: OPERATION,
        invocationCount: rowCount,
        bindings: [
          bind('rowClasses', rowClasses),
          ...diagnostics.map(({name}, index) => bind(`${name}Flags`, flags[index], 'read_write'))
        ],
        body: /* wgsl */ `
  let rowClass = rowClasses[rowClassesOffset + index];
  ${diagnostics
    .map(
      ({name, code}) =>
        `${name}Flags[${name}FlagsOffset + index] = select(0u, 1u, rowClass == ${code}u);`
    )
    .join('\n  ')}`
      })
    );
    for (const [index, diagnostic] of diagnostics.entries()) {
      nodes.push(
        ...new GPUReduction({
          id: `${scratchId}-${diagnostic.name}-count`,
          input: flags[index],
          output: diagnostic.output,
          operation: 'sum'
        }).getCommandNodes(graph)
      );
    }
  } else {
    for (const diagnostic of diagnostics) {
      nodes.push(
        createFillNode(graph, {
          id: `${id}-clear-${diagnostic.name}-count`,
          operation: OPERATION,
          view: diagnostic.output,
          type: 'u32',
          value: '0u'
        })
      );
    }
  }

  const [leftIndex, rightIndex] = indexes;
  if (!leftIndex || !rightIndex || !rowClasses) {
    nodes.push(createCardinalityNode(graph, id, output));
    return nodes;
  }

  const counts = scratch('owner-counts', rowCount);
  const firstRows = scratch('first-opposite-rows', rowCount);
  const offsets = scratch('owner-offsets', rowCount);
  const total = scratch('pair-total', 1);
  nodes.push(
    createRangeNode(graph, id, left, rightIndex, rowClasses, firstRows, counts),
    createRangeNode(graph, id, right, leftIndex, rowClasses, firstRows, counts),
    ...createSaturatedCountScanNodes(graph, {
      id: `${scratchId}-count-scan`,
      operation: OPERATION,
      counts,
      offsets,
      total,
      rowCount
    }),
    createCardinalityNode(graph, id, output, total)
  );
  const capacity = output.leftRows.length;
  if (capacity > 0) {
    const dispatch = createWGSLActiveCountDispatch(graph, {
      id: `${scratchId}-pair-dispatch`,
      operation: OPERATION,
      count: output.status.count,
      maximumItemCount: capacity,
      workgroupSize: INTERVAL_OVERLAP_JOIN_PAIR_WORKGROUP_SIZE
    });
    nodes.push(
      dispatch.updateNode,
      createWGSLKernelNode(graph, {
        id: `${id}-pairs`,
        operation: OPERATION,
        invocationCount: capacity,
        workgroupSize: INTERVAL_OVERLAP_JOIN_PAIR_WORKGROUP_SIZE,
        condition: dispatch.condition,
        bindings: [
          // Count and pair destinations may share an aligned, disjoint part of one writable buffer.
          bind('countOut', output.status.count, 'read_write'),
          bind('ownerOffsets', offsets),
          bind('firstRows', firstRows),
          bind('sortedLeftRows', leftIndex.rows),
          bind('sortedRightRows', rightIndex.rows),
          bind('leftRows', output.leftRows, 'read_write'),
          bind('rightRows', output.rightRows, 'read_write')
        ],
        constants: {LEFT_ROW_COUNT: left.starts.length, ROW_COUNT: rowCount},
        declarations: /* wgsl */ `
override LEFT_ROW_COUNT: u32;
override ROW_COUNT: u32;
${getBinarySearchWGSL('ownerOffsets')}`,
        body: /* wgsl */ `
  if (index >= countOut[countOutOffset]) { return; }
  // First offset greater than this slot: skip owners whose zero-size ranges repeat an offset.
  let owner = upperBoundOwnerOffsets(0u, ROW_COUNT, index) - 1u;
  let opposite = firstRows[firstRowsOffset + owner] + (index - ownerOffsets[ownerOffsetsOffset + owner]);
  if (owner < LEFT_ROW_COUNT) {
    leftRows[leftRowsOffset + index] = owner;
    rightRows[rightRowsOffset + index] = sortedRightRows[sortedRightRowsOffset + opposite];
  } else {
    leftRows[leftRowsOffset + index] = sortedLeftRows[sortedLeftRowsOffset + opposite];
    rightRows[rightRowsOffset + index] = owner - LEFT_ROW_COUNT;
  }`
      })
    );
    for (const [side, rows, ids] of [
      [left, output.leftRows, output.leftIds],
      [right, output.rightRows, output.rightIds]
    ] as const) {
      if (!side.sourceIds || !ids) continue;
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-${side.name}-ids`,
          operation: OPERATION,
          invocationCount: capacity,
          workgroupSize: INTERVAL_OVERLAP_JOIN_PAIR_WORKGROUP_SIZE,
          condition: dispatch.condition,
          bindings: [
            // Match storage access if the caller packs outputs into one buffer.
            bind('countOut', output.status.count, 'read_write'),
            bind('pairRows', rows, 'read_write'),
            bind('sourceIds', side.sourceIds),
            bind('pairIds', ids, 'read_write')
          ],
          body: /* wgsl */ `
  if (index >= countOut[countOutOffset]) { return; }
  let sourceRow = pairRows[pairRowsOffset + index];
  pairIds[pairIdsOffset + index] = sourceIds[sourceIdsOffset + sourceRow];`
        })
      );
    }
  }
  return nodes;
}

function createClassifyNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  side: IntervalSide,
  rowClasses: Uint32View,
  columns?: SortColumns
): GPUCommandNode<Parameters> {
  const {usable, masked, empty, reversed} = INTERVAL_OVERLAP_ROW_CLASS;
  return createWGSLKernelNode(graph, {
    id: `${id}-${side.name}-classify`,
    operation: OPERATION,
    invocationCount: side.starts.length,
    bindings: [
      bind('intervalStarts', side.starts),
      bind('intervalEnds', side.ends),
      ...(side.mask ? [bind('intervalMask', side.mask)] : []),
      bind('rowClasses', rowClasses, 'read_write'),
      ...(columns
        ? [
            bind('lowKeys', columns.lowKeys, 'read_write'),
            bind('highKeys', columns.highKeys, 'read_write'),
            bind('originalRows', columns.rows, 'read_write')
          ]
        : [])
    ],
    constants: {OWNER_OFFSET: side.ownerOffset},
    declarations: `override OWNER_OFFSET: u32;\n${TIME_WORDS_WGSL}\n${TIME_ENDPOINTS_WGSL}`,
    body: /* wgsl */ `
  var rowClass = ${masked}u;
  // The greatest key maps to INT64_MAX. No usable interval can start there, and
  // the strict end bound excludes this key even when the owner's end is INT64_MAX.
  var orderKey = vec2<u32>(0xffffffffu);
  if (${side.mask ? 'intervalMask[intervalMaskOffset + index] != 0u' : 'true'}) {
    let inclusiveStart = readStart(index);
    let order = timeWordsCompare(inclusiveStart, readEnd(index));
    rowClass = ${usable}u;
    if (order == 0i) {
      rowClass = ${empty}u;
    } else if (order > 0i) {
      rowClass = ${reversed}u;
    } else {
      orderKey = getTimeOrderKey(inclusiveStart);
    }
  }
  rowClasses[rowClassesOffset + OWNER_OFFSET + index] = rowClass;
  ${
    columns
      ? /* wgsl */ `
  lowKeys[lowKeysOffset + index] = orderKey.y;
  highKeys[highKeysOffset + index] = orderKey.x;
  originalRows[originalRowsOffset + index] = index;`
      : ''
  }`
  });
}

function createRangeNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  side: IntervalSide,
  opposite: IntervalIndex,
  rowClasses: Uint32View,
  firstRows: Uint32View,
  counts: Uint32View
): GPUCommandNode<Parameters> {
  const startBound = side.name === 'left' ? 'lowerBoundOppositeKeys' : 'upperBoundOppositeKeys';
  return createWGSLKernelNode(graph, {
    id: `${id}-${side.name}-ranges`,
    operation: OPERATION,
    invocationCount: side.starts.length,
    bindings: [
      bind('intervalStarts', side.starts),
      bind('intervalEnds', side.ends),
      bind('rowClasses', rowClasses),
      bind('oppositeKeys', opposite.keys),
      bind('firstRows', firstRows, 'read_write'),
      bind('ownerCounts', counts, 'read_write')
    ],
    constants: {OWNER_OFFSET: side.ownerOffset, OPPOSITE_ROW_COUNT: opposite.rowCount},
    declarations: /* wgsl */ `
override OWNER_OFFSET: u32;
override OPPOSITE_ROW_COUNT: u32;
${TIME_ENDPOINTS_WGSL}
${getBinarySearchWGSL('oppositeKeys', 'u64')}`,
    body: /* wgsl */ `
  let owner = OWNER_OFFSET + index;
  var firstSortedRow = 0u;
  var rangeLength = 0u;
  if (rowClasses[rowClassesOffset + owner] == ${INTERVAL_OVERLAP_ROW_CLASS.usable}u) {
    let startKey = getTimeOrderKey(readStart(index));
    let endKey = getTimeOrderKey(readEnd(index));
    firstSortedRow = ${startBound}(0u, OPPOSITE_ROW_COUNT, startKey);
    let pastLast = lowerBoundOppositeKeys(firstSortedRow, OPPOSITE_ROW_COUNT, endKey);
    rangeLength = pastLast - firstSortedRow;
  }
  firstRows[firstRowsOffset + owner] = firstSortedRow;
  ownerCounts[ownerCountsOffset + owner] = rangeLength;`
  });
}

function createCardinalityNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  output: GPUIntervalOverlapJoinOutput,
  total?: Uint32View
): GPUCommandNode<Parameters> {
  const {count, requiredCount, overflow, complete} = output.status;
  return createWGSLKernelNode(graph, {
    id: `${id}-cardinality`,
    operation: OPERATION,
    invocationCount: 1,
    bindings: [
      ...(total ? [bind('pairTotal', total)] : []),
      bind('countOut', count, 'read_write'),
      bind('requiredCountOut', requiredCount, 'read_write'),
      bind('overflowOut', overflow, 'read_write'),
      bind('completeOut', complete, 'read_write')
    ],
    constants: {PAIR_CAPACITY: output.leftRows.length},
    declarations: 'override PAIR_CAPACITY: u32;',
    body: /* wgsl */ `
  let required = ${total ? 'pairTotal[pairTotalOffset]' : '0u'};
  countOut[countOutOffset] = min(required, PAIR_CAPACITY);
  requiredCountOut[requiredCountOutOffset] = required;
  overflowOut[overflowOutOffset] = select(0u, 1u, required > PAIR_CAPACITY);
  completeOut[completeOutOffset] = select(0u, 1u, required <= PAIR_CAPACITY);`
  });
}

function bind(
  name: string,
  view: Uint32View | TimeView,
  access: WGSLKernelBinding['access'] = 'read'
): WGSLKernelBinding {
  return {name, view, type: 'u32', access};
}
