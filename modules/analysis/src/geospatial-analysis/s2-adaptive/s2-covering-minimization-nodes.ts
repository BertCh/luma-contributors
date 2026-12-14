// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateGPUStorageBindingByteLength,
  validateGraphViewsBelongToGraph,
  validateMaximumCount
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createStableLexicographicIndexSortNodes} from '../../analysis-core/kernels/stable-lexicographic-index-sort';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUS2CoveringMinimizationProps} from './gpu-s2-covering-minimization';
import {
  MINIMIZE_S2_COVERING_WGSL,
  S2_COVERING_MINIMIZATION_RESULT_WGSL,
  S2_COVERING_MINIMIZATION_RESULT_WORD_COUNT,
  S2_COVERING_MINIMIZATION_WGSL
} from './s2-covering-minimization-kernels';
import {
  MAXIMUM_GPU_S2_COVERING_MINIMIZATION_INPUT_CAPACITY,
  S2_COVERING_MINIMIZATION_STATUS_FIELDS,
  type validateGPUS2CoveringMinimizationOptions
} from './s2-covering-minimization-parameters';

const OPERATION = 'GPUS2CoveringMinimization';
const CELL_BYTE_LENGTH = 2 * Uint32Array.BYTES_PER_ELEMENT;

/** @internal Upper bound for two published bitonic sorts plus a gather and the local kernels. */
export function getS2CoveringMinimizationCommandNodeCount(
  inputCapacity: number,
  maximumCellCount: number
): number {
  const sortDepth = Math.ceil(Math.log2(inputCapacity));
  // Each published sort emits at most initialization, log2(n)*(log2(n)+1)/2 stages, and gather.
  const sortNodeAllowance = 2 + (sortDepth * (sortDepth + 1)) / 2;
  return 2 * sortNodeAllowance + 4 + Number(maximumCellCount > 0);
}

/** @internal Declares ordered graph work. All intermediates are graph-owned. */
export function getS2CoveringMinimizationCommandNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: ReturnType<typeof validateGPUS2CoveringMinimizationOptions> &
    Pick<GPUS2CoveringMinimizationProps, 'input' | 'output'>
): GPUCommandNode<Parameters>[] {
  const {id, inputCapacity, maximumCellCount, minimumLevel, mode, input, output} = props;
  validateGraphViewsBelongToGraph(id, graph, [output.cells]);
  validateGraphChunkBindingRanges(graph, id, {
    'input.cells': input.cells,
    'input.counts': input.counts,
    'input.status': input.status,
    'output.cells': maximumCellCount > 0 ? output.cells : undefined,
    ...Object.fromEntries(
      S2_COVERING_MINIMIZATION_STATUS_FIELDS.map(field => [
        `output.status.${field}`,
        output.status[field]
      ])
    )
  });
  validateMaximumCount(
    id,
    'storage bindings',
    1 + S2_COVERING_MINIMIZATION_STATUS_FIELDS.length,
    graph.device.limits.maxStorageBuffersPerShaderStage
  );
  // Rounded bitonic index buffers are at most the byte size of the two-word cell workspace.
  const scratchByteLength = Math.max(
    inputCapacity * CELL_BYTE_LENGTH,
    S2_COVERING_MINIMIZATION_RESULT_WORD_COUNT * Uint32Array.BYTES_PER_ELEMENT
  );
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'minimization scratch',
    scratchByteLength,
    `reduce inputCapacity (at most ${MAXIMUM_GPU_S2_COVERING_MINIMIZATION_INPUT_CAPACITY})`
  );

  const lowWords = createTransientView(graph, `${id}-low-words`, 'uint32', inputCapacity);
  const highWords = createTransientView(graph, `${id}-high-words`, 'uint32', inputCapacity);
  const originalRows = createTransientView(graph, `${id}-original-rows`, 'uint32', inputCapacity);
  const workingCells = createTransientView(graph, `${id}-working-cells`, 'uint32x2', inputCapacity);
  const resultWords = createTransientView(
    graph,
    `${id}-result-words`,
    'uint32',
    S2_COVERING_MINIMIZATION_RESULT_WORD_COUNT
  );
  const prepare = createWGSLKernelNode(graph, {
    id: `${id}-prepare`,
    operation: OPERATION,
    variant: 'prepare-sort-keys',
    invocationCount: inputCapacity,
    bindings: [
      getWGSLKernelBinding('inputCells', input.cells, 'read'),
      getWGSLKernelBinding('inputCounts', input.counts, 'read'),
      getWGSLKernelBinding('lowWords', lowWords, 'read_write'),
      getWGSLKernelBinding('highWords', highWords, 'read_write'),
      getWGSLKernelBinding('originalRows', originalRows, 'read_write')
    ],
    // Maximal padding keys sort after the live prefix. Stability keeps a live invalid all-ones
    // ID ahead of identical padding so it still contributes to invalidCount.
    body: /* wgsl */ `
  var lowWord = 0xffffffffu;
  var highWord = 0xffffffffu;
  if (index < inputCounts[inputCountsOffset]) {
    let word = inputCellsOffset + index * 2u;
    lowWord = inputCells[word];
    highWord = inputCells[word + 1u];
  }
  lowWords[lowWordsOffset + index] = lowWord;
  highWords[highWordsOffset + index] = highWord;
  originalRows[originalRowsOffset + index] = index;`
  });
  const sorted = createStableLexicographicIndexSortNodes(graph, {
    id: `${id}-order`,
    operation: OPERATION,
    indices: originalRows,
    indicesAreIdentity: true,
    keys: [{view: highWords}, {view: lowWords}],
    algorithm: 'bitonic'
  });
  const minimize = createWGSLKernelNode(graph, {
    id: `${id}-minimize`,
    operation: OPERATION,
    variant: 'ordered-minimization',
    // Ordered scans of at most 30 S2 parent levels preserve the CPU budget cutoff.
    // contract-allow: single-invocation reference tier, MAXIMUM_GPU_S2_COVERING_MINIMIZATION_INPUT_CAPACITY = 4096.
    invocationCount: 1,
    bindings: [
      getWGSLKernelBinding('inputCells', input.cells, 'read'),
      getWGSLKernelBinding('inputCounts', input.counts, 'read'),
      getWGSLKernelBinding('inputStatus', input.status, 'read'),
      getWGSLKernelBinding('sortedRows', sorted.sortedIndices, 'read'),
      getWGSLKernelBinding('workingCells', workingCells, 'read_write'),
      getWGSLKernelBinding('resultWords', resultWords, 'read_write')
    ],
    declarations: S2_COVERING_MINIMIZATION_WGSL,
    constants: {
      INPUT_CAPACITY: inputCapacity,
      MAXIMUM_CELL_COUNT: maximumCellCount,
      MINIMUM_LEVEL: minimumLevel,
      EXTERIOR_MODE: Number(mode === 'exterior')
    },
    body: MINIMIZE_S2_COVERING_WGSL
  });
  const publishStatus = createWGSLKernelNode(graph, {
    id: `${id}-publish-status`,
    operation: OPERATION,
    variant: 'publish-status',
    invocationCount: 1,
    bindings: [
      getWGSLKernelBinding('resultWords', resultWords, 'read'),
      ...S2_COVERING_MINIMIZATION_STATUS_FIELDS.map(field =>
        getWGSLKernelBinding(`${field}Out`, output.status[field], 'read_write')
      )
    ],
    declarations: `${S2_COVERING_MINIMIZATION_RESULT_WGSL}\noverride MAXIMUM_CELL_COUNT: u32;`,
    constants: {MAXIMUM_CELL_COUNT: maximumCellCount},
    body: /* wgsl */ `
  let required = resultWords[resultWordsOffset + REQUIRED_COUNT_WORD];
  let inputIncomplete = resultWords[resultWordsOffset + INPUT_INCOMPLETE_WORD];
  let invalidCount = resultWords[resultWordsOffset + INVALID_COUNT_WORD];
  let overflow = required > MAXIMUM_CELL_COUNT;
  countOut[countOutOffset] = min(required, MAXIMUM_CELL_COUNT);
  requiredCountOut[requiredCountOutOffset] = required;
  overflowOut[overflowOutOffset] = u32(overflow);
  completeOut[completeOutOffset] = u32(!overflow && inputIncomplete == 0u && invalidCount == 0u);
  approximationOut[approximationOutOffset] = resultWords[resultWordsOffset + APPROXIMATION_WORD];
  inputIncompleteOut[inputIncompleteOutOffset] = inputIncomplete;
  invalidCountOut[invalidCountOutOffset] = invalidCount;`
  });
  const nodes = [prepare, ...sorted.nodes, minimize, publishStatus];
  if (maximumCellCount > 0) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-publish-cells`,
        operation: OPERATION,
        variant: 'publish-cells',
        invocationCount: maximumCellCount,
        bindings: [
          getWGSLKernelBinding('resultWords', resultWords, 'read'),
          getWGSLKernelBinding('workingCells', workingCells, 'read'),
          getWGSLKernelBinding('outputCells', output.cells, 'read_write')
        ],
        declarations: S2_COVERING_MINIMIZATION_RESULT_WGSL,
        body: /* wgsl */ `
  let count = resultWords[resultWordsOffset + REQUIRED_COUNT_WORD];
  let outputWord = outputCellsOffset + index * 2u;
  var words = vec2u(0u);
  if (index < count) {
    let sourceWord = workingCellsOffset + index * 2u;
    words = vec2u(workingCells[sourceWord], workingCells[sourceWord + 1u]);
  }
  outputCells[outputWord] = words.x;
  outputCells[outputWord + 1u] = words.y;`
      })
    );
  }
  return nodes;
}
