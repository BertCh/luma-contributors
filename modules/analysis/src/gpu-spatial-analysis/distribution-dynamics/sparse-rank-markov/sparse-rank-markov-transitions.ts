// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPURunLengthEncode, GPUSort} from '@luma.gl/graph/gpu-primitives';
import {getBinarySearchWGSL} from '../../../analysis-core/kernels/binary-search-wgsl';
import {createWGSLKernelNode} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUSparseRankMarkovOutput} from './gpu-sparse-rank-markov';

/** Group exact adjacent-period transitions and publish a capacity-bounded CSR prefix. @internal */
export function createSparseRankMarkovTransitionNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  classes: GraphDataView<'uint32'>,
  rowCount: number,
  stateCount: number,
  output: GPUSparseRankMarkovOutput
): GPUCommandNode<Parameters>[] {
  const transitionCount = classes.length - rowCount;
  const entryCapacity = output.columnIndices.length;
  // State IDs fit below 65,535. The sentinel is strictly larger than any valid key and fits u32.
  const missingKey = stateCount * stateCount;
  const keys = createTransientView(graph, `${id}-pair-keys`, 'uint32', transitionCount);
  const indices = createTransientView(graph, `${id}-pair-indices`, 'uint32', transitionCount);
  const sortedKeys = createTransientView(
    graph,
    `${id}-sorted-pair-keys`,
    'uint32',
    transitionCount
  );
  const sortedIndices = createTransientView(
    graph,
    `${id}-sorted-pair-indices`,
    'uint32',
    transitionCount
  );
  const runKeys = createTransientView(graph, `${id}-pair-run-keys`, 'uint32', transitionCount);
  const runLengths = createTransientView(
    graph,
    `${id}-pair-run-lengths`,
    'uint32',
    transitionCount
  );
  const runCount = createTransientView(graph, `${id}-pair-run-count`, 'uint32', 1);
  const {status} = output;
  const operation = 'GPUSparseRankMarkov';
  const nodes = [
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-make-pair-keys`,
      operation,
      variant: 'pair-keys',
      invocationCount: transitionCount,
      bindings: [
        {name: 'classes', view: classes, type: 'u32', access: 'read'},
        {name: 'keys', view: keys, type: 'u32', access: 'read_write'},
        {name: 'indices', view: indices, type: 'u32', access: 'read_write'}
      ],
      body: `let sourceState = classes[classesOffset + index];
let destinationState = classes[classesOffset + index + ${rowCount}u];
var key = ${missingKey}u;
if (sourceState < ${stateCount}u && destinationState < ${stateCount}u) {
  key = sourceState * ${stateCount}u + destinationState;
}
keys[keysOffset + index] = key;
indices[indicesOffset + index] = index;`
    }),
    ...new GPUSort({
      id: `${id}-pair-sort`,
      keys,
      values: indices,
      outputKeys: sortedKeys,
      outputValues: sortedIndices,
      keyBits: Math.ceil(Math.log2(missingKey + 1))
    }).getCommandNodes(graph),
    ...new GPURunLengthEncode({
      id: `${id}-pair-runs`,
      input: sortedKeys,
      values: runKeys,
      lengths: runLengths,
      count: runCount
    }).getCommandNodes(graph),
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-publish-pair-status`,
      operation,
      variant: 'pair-status',
      invocationCount: 1,
      bindings: [
        {name: 'runKeys', view: runKeys, type: 'u32', access: 'read'},
        {name: 'runCount', view: runCount, type: 'u32', access: 'read'},
        {name: 'writtenCount', view: status.count, type: 'u32', access: 'read_write'},
        {name: 'requiredCount', view: status.requiredCount, type: 'u32', access: 'read_write'},
        {name: 'overflow', view: status.overflow, type: 'u32', access: 'read_write'},
        ...(output.ignored
          ? [
              {name: 'runLengths', view: runLengths, type: 'u32' as const, access: 'read' as const},
              {
                name: 'ignored',
                view: output.ignored,
                type: 'u32' as const,
                access: 'read_write' as const
              }
            ]
          : [])
      ],
      body: `let totalRuns = runCount[runCountOffset];
var distinctCount = totalRuns;
${output.ignored ? 'var ignoredPairs = 0u;' : ''}
if (totalRuns != 0u && runKeys[runKeysOffset + totalRuns - 1u] == ${missingKey}u) {
  distinctCount -= 1u;
  ${output.ignored ? 'ignoredPairs = runLengths[runLengthsOffset + distinctCount];' : ''}
}
writtenCount[writtenCountOffset] = min(distinctCount, ${entryCapacity}u);
requiredCount[requiredCountOffset] = distinctCount;
overflow[overflowOffset] = u32(distinctCount > ${entryCapacity}u);
${output.ignored ? 'ignored[ignoredOffset] = ignoredPairs;' : ''}`
    }),
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-publish-row-offsets`,
      operation,
      variant: 'row-offsets',
      invocationCount: stateCount + 1,
      bindings: [
        {name: 'runKeys', view: runKeys, type: 'u32', access: 'read'},
        {name: 'writtenCount', view: status.count, type: 'u32', access: 'read'},
        {name: 'rowOffsets', view: output.rowOffsets, type: 'u32', access: 'read_write'}
      ],
      declarations: getBinarySearchWGSL('runKeys'),
      // The insertion position among the stored runs is both the row start and the clamped
      // number of earlier entries. At index == stateCount the query is the missing key itself.
      body: `let liveCount = writtenCount[writtenCountOffset];
rowOffsets[rowOffsetsOffset + index] = lowerBoundRunKeys(0u, liveCount, index * ${stateCount}u);`
    })
  ];
  if (entryCapacity > 0) {
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-publish-pair-entries`,
        operation,
        variant: 'pair-entries',
        invocationCount: Math.min(entryCapacity, transitionCount),
        bindings: [
          {name: 'runKeys', view: runKeys, type: 'u32', access: 'read'},
          {name: 'runLengths', view: runLengths, type: 'u32', access: 'read'},
          {name: 'writtenCount', view: status.count, type: 'u32', access: 'read'},
          {name: 'columnIndices', view: output.columnIndices, type: 'u32', access: 'read_write'},
          {name: 'counts', view: output.counts, type: 'u32', access: 'read_write'}
        ],
        body: `if (index < writtenCount[writtenCountOffset]) {
  columnIndices[columnIndicesOffset + index] = runKeys[runKeysOffset + index] % ${stateCount}u;
  counts[countsOffset + index] = runLengths[runLengthsOffset + index];
}`
      })
    );
  }
  return nodes;
}
