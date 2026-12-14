// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {GPUGather, GPUReduction, GPUScan} from '@luma.gl/graph/gpu-primitives';
import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {createStableLexicographicIndexSortNodes} from '../../analysis-core/kernels/stable-lexicographic-index-sort';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPUCellTopology} from '../cell-topology/gpu-cell-topology';
import type {resolveCellWeightsParameters} from './cell-weights-parameters';
import type {GPUCellWeightsProps} from './gpu-cell-weights';

/** Builds the disk, exact cell-ID index, bounded row join and final CSR publication. */
export function createCellWeightsNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  operation: string,
  {cells, output}: GPUCellWeightsProps,
  {
    radius,
    diskStride,
    includeSelf,
    normalization,
    duplicatePolicy
  }: ReturnType<typeof resolveCellWeightsParameters>
): readonly GPUCommandNode<Parameters>[] {
  const rowCount = cells.length;
  const internal = `${id}-internal`;
  const diskCells = createTransientView(
    graph,
    `${internal}-disk-cells`,
    'uint32x2',
    rowCount * diskStride
  );
  const diskCounts = createTransientView(graph, `${internal}-disk-counts`, 'uint32', rowCount);
  const lowWords = createTransientView(graph, `${internal}-low-words`, 'uint32', rowCount);
  const highWords = createTransientView(graph, `${internal}-high-words`, 'uint32', rowCount);
  const sourceRows = createTransientView(graph, `${internal}-source-rows`, 'uint32', rowCount);
  const sortedCells = createTransientView(graph, `${internal}-sorted-cells`, 'uint32x2', rowCount);
  const matchedRows = createTransientView(
    graph,
    `${internal}-matched-rows`,
    'uint32',
    rowCount * diskStride
  );
  const counts = createTransientView(graph, `${internal}-counts`, 'uint32', rowCount);
  const invalidRows = createTransientView(graph, `${internal}-invalid-rows`, 'uint32', rowCount);
  const starts = createTransientView(graph, `${internal}-starts`, 'uint32', rowCount);
  const {offsets, neighbors, weights, costs, status} = output;
  const slotCapacity = neighbors.length;

  const topologyNodes = new GPUCellTopology({
    id: `${internal}-topology`,
    family: 'h3',
    operation: {type: 'disk', k: radius},
    cells,
    output: {cells: diskCells, counts: diskCounts}
  }).getCommandNodes(graph);
  const indexSort = createStableLexicographicIndexSortNodes(graph, {
    id: `${internal}-index`,
    operation,
    indices: sourceRows,
    indicesAreIdentity: true,
    keys: [{view: highWords}, {view: lowWords}]
  });
  const rowDeclaration = `const ROW_COUNT: u32 = ${rowCount}u;`;
  const strideDeclaration = `const DISK_STRIDE: u32 = ${diskStride}u;`;
  return [
    ...topologyNodes,
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-split-keys`,
      operation,
      invocationCount: rowCount,
      bindings: [
        {name: 'cells', view: cells, type: 'u32', access: 'read'},
        {name: 'lowWords', view: lowWords, type: 'u32', access: 'read_write'},
        {name: 'highWords', view: highWords, type: 'u32', access: 'read_write'},
        {name: 'sourceRows', view: sourceRows, type: 'u32', access: 'read_write'}
      ],
      body: `let word = cellsOffset + 2u * index;
  lowWords[lowWordsOffset + index] = cells[word];
  highWords[highWordsOffset + index] = cells[word + 1u];
  sourceRows[sourceRowsOffset + index] = index;`
    }),
    ...indexSort.nodes,
    ...new GPUGather({
      id: `${id}-gather-keys`,
      source: cells,
      indices: indexSort.sortedIndices,
      output: sortedCells
    }).getCommandNodes(graph),
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-match-rows`,
      operation,
      invocationCount: rowCount,
      bindings: [
        {name: 'diskCells', view: diskCells, type: 'u32', access: 'read'},
        {name: 'diskCounts', view: diskCounts, type: 'u32', access: 'read'},
        {name: 'sortedCells', view: sortedCells, type: 'u32', access: 'read'},
        {name: 'sortedIndices', view: indexSort.sortedIndices, type: 'u32', access: 'read'},
        {name: 'matchedRows', view: matchedRows, type: 'u32', access: 'read_write'},
        {name: 'counts', view: counts, type: 'u32', access: 'read_write'},
        {name: 'invalidRows', view: invalidRows, type: 'u32', access: 'read_write'}
      ],
      declarations: `
${rowDeclaration}
${strideDeclaration}
const MISSING_ROW: u32 = 0xffffffffu;
const INCLUDE_SELF: bool = ${includeSelf};
const EXCLUDE_DUPLICATES: bool = ${duplicatePolicy === 'exclude'};
${getBinarySearchWGSL('sortedCells', 'u64')}

fn getSortedCell(sortedRow: u32) -> vec2u {
  let word = sortedCellsOffset + 2u * sortedRow;
  return vec2u(sortedCells[word + 1u], sortedCells[word]);
}

fn getDiskCell(slot: u32) -> vec2u {
  let word = diskCellsOffset + 2u * slot;
  return vec2u(diskCells[word + 1u], diskCells[word]);
}

fn lookupCell(key: vec2u) -> u32 {
  let first = lowerBoundSortedCells(0u, ROW_COUNT, key);
  if (first == ROW_COUNT || any(getSortedCell(first) != key)) {
    return MISSING_ROW;
  }
  // The index sort is stable: equal cell IDs have ascending original row numbers.
  if (EXCLUDE_DUPLICATES && first + 1u < ROW_COUNT && all(getSortedCell(first + 1u) == key)) {
    return MISSING_ROW;
  }
  return sortedIndices[sortedIndicesOffset + first];
}`,
      body: `
  let diskStart = index * DISK_STRIDE;
  let diskCount = diskCounts[diskCountsOffset + index];
  counts[countsOffset + index] = 0u;
  invalidRows[invalidRowsOffset + index] = 1u;
  // Slot zero of a nonempty disk is the unique distance-zero source cell.
  if (diskCount == 0u || lookupCell(getDiskCell(diskStart)) != index) {
    return;
  }
  invalidRows[invalidRowsOffset + index] = 0u;
  var orderedRows: array<u32, DISK_STRIDE>;
  var degree = 0u;
  for (var slot = 0u; slot < DISK_STRIDE && slot < diskCount; slot++) {
    if (slot == 0u && !INCLUDE_SELF) {
      continue;
    }
    let neighbor = lookupCell(getDiskCell(diskStart + slot));
    if (neighbor == MISSING_ROW) {
      continue;
    }
    // The disk is a set of IDs and each ID has at most one accepted row. Insert into the
    // bounded local array by original row number, regardless of disk distance/key order.
    var insertion = degree;
    while (insertion > 0u && orderedRows[insertion - 1u] > neighbor) {
      orderedRows[insertion] = orderedRows[insertion - 1u];
      insertion--;
    }
    orderedRows[insertion] = neighbor;
    degree++;
  }
  for (var slot = 0u; slot < DISK_STRIDE && slot < degree; slot++) {
    matchedRows[matchedRowsOffset + diskStart + slot] = orderedRows[slot];
  }
  counts[countsOffset + index] = degree;`
    }),
    // All degrees are bounded by diskStride, whose total allocation fits well within uint32.
    ...new GPUScan({
      id: `${internal}-scan`,
      input: counts,
      output: starts,
      mode: 'exclusive'
    }).getCommandNodes(graph),
    ...new GPUReduction({
      id: `${internal}-invalid-count`,
      operation: 'sum',
      input: invalidRows,
      output: status.invalidCount
    }).getCommandNodes(graph),
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-publish-offsets`,
      operation,
      invocationCount: rowCount + 1,
      bindings: [
        {name: 'counts', view: counts, type: 'u32', access: 'read'},
        {name: 'starts', view: starts, type: 'u32', access: 'read'},
        {name: 'invalidCount', view: status.invalidCount, type: 'u32', access: 'read'},
        {name: 'offsets', view: offsets, type: 'u32', access: 'read_write'},
        {name: 'count', view: status.count, type: 'u32', access: 'read_write'},
        {name: 'requiredCount', view: status.requiredCount, type: 'u32', access: 'read_write'},
        {name: 'overflow', view: status.overflow, type: 'u32', access: 'read_write'},
        {name: 'complete', view: status.complete, type: 'u32', access: 'read_write'}
      ],
      declarations: `${rowDeclaration}\nconst SLOT_CAPACITY: u32 = ${slotCapacity}u;`,
      body: `if (index < ROW_COUNT) {
    offsets[offsetsOffset + index] = min(starts[startsOffset + index], SLOT_CAPACITY);
    return;
  }
  let last = ROW_COUNT - 1u;
  let required = starts[startsOffset + last] + counts[countsOffset + last];
  let retained = min(required, SLOT_CAPACITY);
  let hasOverflow = required > SLOT_CAPACITY;
  offsets[offsetsOffset + ROW_COUNT] = retained;
  count[countOffset] = retained;
  requiredCount[requiredCountOffset] = required;
  overflow[overflowOffset] = select(0u, 1u, hasOverflow);
  complete[completeOffset] = select(0u, 1u, !hasOverflow && invalidCount[invalidCountOffset] == 0u);`
    }),
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-emit`,
      operation,
      invocationCount: rowCount,
      bindings: [
        {name: 'offsets', view: offsets, type: 'u32', access: 'read'},
        {name: 'matchedRows', view: matchedRows, type: 'u32', access: 'read'},
        {name: 'neighbors', view: neighbors, type: 'u32', access: 'read_write'},
        {name: 'weights', view: weights, type: 'f32', access: 'read_write'},
        {name: 'costs', view: costs, type: 'f32', access: 'read_write'}
      ],
      declarations: strideDeclaration,
      body: `let first = offsets[offsetsOffset + index];
  let degree = offsets[offsetsOffset + index + 1u] - first;
  if (degree == 0u) {
    return;
  }
  let weight = ${normalization === 'row' ? '1.0 / f32(degree)' : '1.0'};
  for (var slot = 0u; slot < DISK_STRIDE && slot < degree; slot++) {
    let destination = first + slot;
    neighbors[neighborsOffset + destination] = matchedRows[matchedRowsOffset + index * DISK_STRIDE + slot];
    weights[weightsOffset + destination] = weight;
    costs[costsOffset + destination] = 1.0;
  }`
    })
  ];
}
