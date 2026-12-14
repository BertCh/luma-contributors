// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {sliceGraphChunkGroupView} from '../../../analysis-core/kernels/graph-chunk-groups';
import {
  validateGPUStorageBindingByteLength,
  validateMaximumCount
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {getSegmentSumDispatchShape} from '../../../analysis-core/kernels/sorted-segment-sums';
import {IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUSplatScene} from '../../operations/splat-scene';
import type {
  GPUSplatBlockedTransportMorphOutput,
  GPUSplatTransportBlock,
  GPUSplatTransportBlockDiagnostics
} from './gpu-splat-blocked-transport-morph';
import {
  MORPH_BLOCK_MASS_WGSL,
  MORPH_BLOCK_STATE_STRIDE,
  MORPH_GLOBAL_DESTINATION_COUNT,
  MORPH_GLOBAL_POPULATION_WORDS,
  MORPH_GLOBAL_SOURCE_COUNT
} from './splat-blocked-transport-morph-kernels';
import {
  MORPH_LAYOUT_WGSL,
  MORPH_PARAMETERS_WGSL,
  MORPH_REDUCTION_WGSL,
  MORPH_ROW_WORDS,
  MORPH_STATE,
  MORPH_STATE_WORDS
} from '../splat-transport-morph-kernels';
import {
  createSplatTransportRowNode,
  createSplatTransportSolve,
  validateSplatTransportDeviceLimits,
  type SplatTransportPairOutput
} from '../splat-transport-morph-nodes';
import {GPU_SPLAT_TRANSPORT_MORPH_MAXIMUM_ROWS} from '../splat-transport-morph-parameters';

export type SplatTransportBlockLayout = GPUSplatTransportBlock & {
  sourceRowBase: number;
  destinationRowBase: number;
  pairRowBase: number;
  pairCount: number;
};

const bind = getWGSLKernelBinding;
const stateWord = (name: keyof typeof MORPH_STATE, base: string) =>
  `state[${base} + ${MORPH_STATE[name]}u]`;

export function usesDenseSplatTransportBlock(
  blocks: readonly SplatTransportBlockLayout[]
): boolean {
  return (
    blocks.length === 1 &&
    blocks[0].pairCount > 0 &&
    blocks[0].sourceCount <= GPU_SPLAT_TRANSPORT_MORPH_MAXIMUM_ROWS &&
    blocks[0].destinationCount <= GPU_SPLAT_TRANSPORT_MORPH_MAXIMUM_ROWS
  );
}

export function createSplatBlockedTransportMorphNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  source: GPUSplatScene,
  destination: GPUSplatScene,
  parameters: GraphDataView<'float32'>,
  maximumIterations: number,
  output: GPUSplatBlockedTransportMorphOutput,
  blocks: readonly SplatTransportBlockLayout[]
): GPUCommandNode<Parameters>[] {
  const stateWordCount = blocks.length * MORPH_BLOCK_STATE_STRIDE;
  const legacySingleBlock = usesDenseSplatTransportBlock(blocks);
  const tiled = !legacySingleBlock;
  for (const [name, words] of [
    ['block state table', stateWordCount],
    ['global eligible counts', MORPH_GLOBAL_POPULATION_WORDS]
  ] as const) {
    const byteLength = words * Uint32Array.BYTES_PER_ELEMENT;
    validateGPUStorageBindingByteLength(graph.device, id, name, byteLength, 'reduce blocks.length');
    validateMaximumCount(
      id,
      `${name} buffer byteLength`,
      byteLength,
      graph.device.limits.maxBufferSize
    );
  }
  for (const block of blocks) {
    const hasMask = Boolean(block.sourceCount > 0 ? source.mask : destination.mask);
    validateSplatTransportDeviceLimits(
      graph,
      id,
      block.sourceCount,
      block.destinationCount,
      tiled,
      hasMask
    );
  }

  const states = createTransientView(graph, `${id}-block-states`, 'uint32', stateWordCount);
  const globalPopulation = createTransientView(
    graph,
    `${id}-global-population`,
    'uint32',
    MORPH_GLOBAL_POPULATION_WORDS
  );
  const nodes: GPUCommandNode<Parameters>[] = [];
  const publications: GPUCommandNode<Parameters>[] = [];
  for (const [blockIndex, block] of blocks.entries()) {
    const blockId = `${id}-block-${blockIndex}`;
    const state = sliceGraphChunkGroupView(
      graph,
      states,
      blockIndex * MORPH_BLOCK_STATE_STRIDE,
      MORPH_STATE_WORDS
    );
    const {sourceRowBase, sourceCount, destinationRowBase, destinationCount} = block;
    if (block.pairCount === 0) {
      const hasSource = sourceCount > 0;
      const scene = hasSource
        ? sliceScene(graph, source, sourceRowBase, sourceCount)
        : sliceScene(graph, destination, destinationRowBase, destinationCount);
      const barycentricPositions = hasSource
        ? sliceGraphChunkGroupView(graph, output.barycentricPositions, sourceRowBase, sourceCount)
        : undefined;
      nodes.push(...createOneSidedBlockNodes(graph, blockId, scene, state, barycentricPositions));
      continue;
    }

    const solve = createSplatTransportSolve(
      graph,
      blockId,
      sliceScene(graph, source, sourceRowBase, sourceCount),
      sliceScene(graph, destination, destinationRowBase, destinationCount),
      parameters,
      maximumIterations,
      slicePairOutput(graph, output, block),
      {state, globalPopulation, sourceRowBase, destinationRowBase, tiled}
    );
    nodes.push(...solve.nodes);
    publications.push(...solve.publication);
  }

  const [, workgroupSize] = getSegmentSumDispatchShape(1);
  const stateRead = bind('state', states);
  const populationRead = bind('globalPopulation', globalPopulation);
  const stateBase = `stateOffset + index * ${MORPH_BLOCK_STATE_STRIDE}u`;
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-count-global-populations`,
      operation: id,
      invocationCount: workgroupSize,
      workgroupSize,
      // Every lane must reach the reduction barriers, including lanes with no block to load.
      guardIndex: false,
      bindings: [stateRead, bind('globalPopulation', globalPopulation, 'read_write')],
      constants: {BLOCK_COUNT: blocks.length},
      declarations: 'override BLOCK_COUNT: u32;' + MORPH_REDUCTION_WGSL,
      body: /* wgsl */ `
        var sourceCount = 0.0;
        var destinationCount = 0.0;
        if (index < BLOCK_COUNT) {
          sourceCount = f32(${stateWord('sourceCount', stateBase)});
          destinationCount = f32(${stateWord('destinationCount', stateBase)});
        }
        let sourceTotal = morphSum(sourceCount, localInvocationIndex);
        let destinationTotal = morphSum(destinationCount, localInvocationIndex);
        if (localInvocationIndex == 0u) {
          globalPopulation[globalPopulationOffset + ${MORPH_GLOBAL_SOURCE_COUNT}u] = u32(sourceTotal);
          globalPopulation[globalPopulationOffset + ${MORPH_GLOBAL_DESTINATION_COUNT}u] = u32(destinationTotal);
        }
      `
    }),
    ...publications
  );

  const diagnosticExpressions = {
    sourceMass: 'sourceShare',
    destinationMass: 'destinationShare',
    matchedMass: 'select(0.0, min(sourceShare, destinationShare), hasPlan)',
    sourceUnmatchedMass:
      'select(sourceShare, morphUnmatchedShare(sourceCount, sourceTotal, destinationCount, destinationTotal), hasPlan)',
    destinationUnmatchedMass:
      'select(destinationShare, morphUnmatchedShare(destinationCount, destinationTotal, sourceCount, sourceTotal), hasPlan)',
    maximumMarginalError: legacySingleBlock
      ? `bitcast<f32>(${stateWord('error', stateBase)})`
      : `select(bitcast<f32>(${stateWord('error', stateBase)}), 0.0, emptyCoupling)`,
    iterationCount: stateWord('iterationCount', stateBase),
    converged: 'select(0u, 1u, converged)',
    iterationLimitReached: 'select(0u, 1u, hasPlan && !converged)',
    invalidCount: stateWord('invalidCount', stateBase),
    unresolvedCount: stateWord('unresolvedCount', stateBase),
    complete: `select(0u, 1u, converged && ${stateWord('invalidCount', stateBase)} == 0u && ${stateWord('unresolvedCount', stateBase)} == 0u)`,
    approximation: 'select(0u, 1u, hasPlan)'
  } satisfies Record<keyof GPUSplatTransportBlockDiagnostics, string>;
  for (const name of Object.keys(diagnosticExpressions) as (keyof typeof diagnosticExpressions)[]) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-publish-block-${name}`,
        operation: id,
        invocationCount: blocks.length,
        bindings: [
          stateRead,
          populationRead,
          bind('parameters', parameters),
          bind('diagnostics', output.blockDiagnostics[name], 'read_write')
        ],
        declarations: IS_FINITE_VALUE_WGSL + MORPH_PARAMETERS_WGSL + MORPH_BLOCK_MASS_WGSL,
        body: /* wgsl */ `
        let sourceCount = ${stateWord('sourceCount', stateBase)};
        let destinationCount = ${stateWord('destinationCount', stateBase)};
        let sourceTotal = globalPopulation[globalPopulationOffset + ${MORPH_GLOBAL_SOURCE_COUNT}u];
        let destinationTotal = globalPopulation[globalPopulationOffset + ${MORPH_GLOBAL_DESTINATION_COUNT}u];
        let sourceShare = morphBlockShare(sourceCount, sourceTotal);
        let destinationShare = morphBlockShare(destinationCount, destinationTotal);
        let hasPlan = ${stateWord('canSolve', stateBase)} != 0u;
        let emptyCoupling = ${legacySingleBlock ? 'false' : '(sourceCount == 0u || destinationCount == 0u) && morphParametersValid()'};
        let converged = emptyCoupling || ${stateWord('converged', stateBase)} != 0u;
        diagnostics[diagnosticsOffset + index] = ${diagnosticExpressions[name]};
      `
      })
    );
  }
  return nodes;
}

function sliceScene<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  scene: GPUSplatScene,
  start: number,
  count: number
): GPUSplatScene {
  const colors = scene.colors!;
  return {
    positions: sliceGraphChunkGroupView(graph, scene.positions, start, count),
    scales: sliceGraphChunkGroupView(graph, scene.scales, start, count),
    rotations: sliceGraphChunkGroupView(graph, scene.rotations, start, count),
    opacities: sliceGraphChunkGroupView(graph, scene.opacities, start, count),
    // The view factory preserves the input's concrete color format.
    colors: sliceGraphChunkGroupView(graph, colors, start, count) as typeof colors,
    mask: scene.mask && sliceGraphChunkGroupView(graph, scene.mask, start, count)
  };
}

function slicePairOutput<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  output: SplatTransportPairOutput,
  block: SplatTransportBlockLayout
): SplatTransportPairOutput {
  const slice = <Format extends GraphDataView['format']>(view: GraphDataView<Format>) =>
    sliceGraphChunkGroupView(graph, view, block.pairRowBase, block.pairCount);
  return {
    positions: slice(output.positions),
    scales: slice(output.scales),
    rotations: slice(output.rotations),
    opacities: slice(output.opacities),
    colors: slice(output.colors),
    transportMass: slice(output.transportMass),
    validity: slice(output.validity),
    sourceRows: slice(output.sourceRows),
    destinationRows: slice(output.destinationRows),
    barycentricPositions: sliceGraphChunkGroupView(
      graph,
      output.barycentricPositions,
      block.sourceRowBase,
      block.sourceCount
    )
  };
}

function createOneSidedBlockNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  scene: GPUSplatScene,
  state: GraphDataView<'uint32'>,
  barycentricPositions?: GraphDataView<'float32x3'>
) {
  const rowCount = scene.positions.length;
  const hasSource = barycentricPositions !== undefined;
  const rows = createTransientView(
    graph,
    `${id}-one-sided-rows`,
    'float32',
    rowCount * MORPH_ROW_WORDS
  );
  const [, workgroupSize] = getSegmentSumDispatchShape(1);
  return [
    createSplatTransportRowNode(graph, id, 'one-sided', scene, rows),
    createWGSLKernelNode(graph, {
      id: `${id}-count-one-sided`,
      operation: id,
      invocationCount: workgroupSize,
      workgroupSize,
      // The body bounds row access, then all lanes participate in both reductions.
      guardIndex: false,
      bindings: [
        bind('rows', rows),
        bind('state', state, 'read_write'),
        ...(barycentricPositions
          ? [bind('barycentricPositions', barycentricPositions, 'read_write')]
          : [])
      ],
      constants: {ROW_COUNT: rowCount},
      declarations: 'override ROW_COUNT: u32;' + MORPH_LAYOUT_WGSL + MORPH_REDUCTION_WGSL,
      body: /* wgsl */ `
        var eligibility = 0.0;
        if (index < ROW_COUNT) {
          eligibility = rows[rowsOffset + index * ROW_WORDS + ROW_ELIGIBILITY];
          ${
            hasSource
              ? /* wgsl */ `
            let outputBase = barycentricPositionsOffset + index * 3u;
            barycentricPositions[outputBase] = morphMissing();
            barycentricPositions[outputBase + 1u] = morphMissing();
            barycentricPositions[outputBase + 2u] = morphMissing();
          `
              : ''
          }
        }
        let eligibleCount = morphSum(max(0.0, eligibility), localInvocationIndex);
        let invalidCount = morphSum(max(0.0, -eligibility), localInvocationIndex);
        if (localInvocationIndex == 0u) {
          ${stateWord('sourceCount', 'stateOffset')} = ${hasSource ? 'u32(eligibleCount)' : '0u'};
          ${stateWord('destinationCount', 'stateOffset')} = ${hasSource ? '0u' : 'u32(eligibleCount)'};
          ${stateWord('invalidCount', 'stateOffset')} = u32(invalidCount);
          ${stateWord('unresolvedCount', 'stateOffset')} = 0u;
          ${stateWord('canSolve', 'stateOffset')} = 0u;
          ${stateWord('iterationCount', 'stateOffset')} = 0u;
          ${stateWord('converged', 'stateOffset')} = 0u;
          ${stateWord('error', 'stateOffset')} = bitcast<u32>(morphMissing());
        }
      `
    })
  ];
}
