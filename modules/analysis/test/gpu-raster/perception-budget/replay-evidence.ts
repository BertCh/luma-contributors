// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNodeEncodingStats,
  GPUCommandGraphNodeTiming,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_WGSL} from '../../../src/analysis-core/kernels/wgsl-common';
import {REPLAY_STAGES, type ReplayStage} from './perception-replay';

export const REPLAY_STAGE_COUNTER_NODE = 'replay-stage-counter';
export const REPLAY_OUTPUT_SUMMARY_WORDS = 3;

/** One increment per graph execution. Encoders on the same queue update the buffer in order. */
export function addReplayStageCounter(
  graph: GPUCommandGraph,
  counts: GraphDataView<'uint32'>,
  stage: ReplayStage,
  publishedOutput: GraphDataView
) {
  graph.add(
    createWGSLKernelNode(graph, {
      id: REPLAY_STAGE_COUNTER_NODE,
      operation: 'PerceptionBudget',
      invocationCount: 1,
      bindings: [getWGSLKernelBinding('executionCounts', counts, 'read_write')],
      extraResources: [{buffer: publishedOutput, usage: 'storage-read'}],
      body: /* wgsl */ `
let word = executionCountsOffset + ${REPLAY_STAGES.indexOf(stage)}u;
executionCounts[word] += 1u;
`
    })
  );
}

/** Reduces final replay outputs to three words after the measured queue has drained. */
export function addReplayOutputSummary(
  graph: GPUCommandGraph,
  input: {
    maskCoverage: GraphDataView<'uint32'>;
    positions: GraphDataView<'float32x3'>;
    pointValidity: GraphDataView<'uint32'>;
    volumeWeights: GraphDataView<'float32'>;
  },
  summary: GraphDataView<'uint32'>
) {
  const {maskCoverage, positions, pointValidity, volumeWeights} = input;
  graph.add(
    createWGSLKernelNode(graph, {
      id: 'summarize-replay-outputs',
      operation: 'PerceptionBudget',
      invocationCount: Math.max(maskCoverage.length, pointValidity.length, volumeWeights.length),
      bindings: [
        getWGSLKernelBinding('maskCoverage', maskCoverage),
        getWGSLKernelBinding('pointPositions', positions),
        getWGSLKernelBinding('pointValidity', pointValidity),
        getWGSLKernelBinding('volumeWeights', volumeWeights),
        getWGSLKernelBinding('summary', summary, 'atomic')
      ],
      declarations: IS_FINITE_VALUE_WGSL,
      body: /* wgsl */ `
if (index < ${maskCoverage.length}u) {
  if (maskCoverage[maskCoverageOffset + index] == 1u) {
    atomicAdd(&summary[summaryOffset], 1u);
  }
}
if (index < ${pointValidity.length}u) {
  let positionStart = pointPositionsOffset + 3u * index;
  if (pointValidity[pointValidityOffset + index] != 0u &&
      isFiniteValue(pointPositions[positionStart]) &&
      isFiniteValue(pointPositions[positionStart + 1u]) &&
      isFiniteValue(pointPositions[positionStart + 2u])) {
    atomicAdd(&summary[summaryOffset + 1u], 1u);
  }
}
if (index < ${volumeWeights.length}u) {
  let weight = volumeWeights[volumeWeightsOffset + index];
  if (isFiniteValue(weight) && weight > 0.0) {
    atomicMax(&summary[summaryOffset + 2u], bitcast<u32>(weight));
  }
}
`
    })
  );
}

export function decodeReplayOutputSummary(words: readonly number[]) {
  return {
    coveredMaskPixels: words[0],
    finiteValidPoints: words[1],
    maximumVoxelWeight: new Float32Array(Uint32Array.of(words[2]).buffer)[0]
  };
}

export function requireReplayStageCounts(
  label: string,
  expected: readonly number[],
  observed: readonly number[]
) {
  for (const [index, stage] of REPLAY_STAGES.entries()) {
    if (observed[index] !== expected[index]) {
      throw new Error(
        `${label} ${stage}: expected ${expected[index]} GPU executions, got ${observed[index]}`
      );
    }
  }
}

export function requireReplayOutputEvidence(
  label: string,
  {
    coveredMaskPixels,
    finiteValidPoints,
    maximumVoxelWeight
  }: ReturnType<typeof decodeReplayOutputSummary>
) {
  if (!(coveredMaskPixels > 0)) throw new Error(`${label}: propagated mask has no covered pixels`);
  if (!(finiteValidPoints > 0))
    throw new Error(`${label}: unprojection has no finite valid points`);
  if (!Number.isFinite(maximumVoxelWeight) || maximumVoxelWeight <= 1) {
    throw new Error(`${label}: no voxel accumulated weight across frames`);
  }
}

/** Classify every recorded contributor node, including copy nodes with no hardware timestamp. */
export function getReplayTimingCoverage(
  encoded: readonly Pick<GPUCommandGraphNodeEncodingStats, 'id' | 'condition'>[],
  reported: readonly Pick<GPUCommandGraphNodeTiming, 'id' | 'gpuTimeMilliseconds'>[] = []
) {
  const durations = new Map(reported.map(node => [node.id, node.gpuTimeMilliseconds]));
  const untimedNodeIds: string[] = [];
  let executedNodeCount = 0;
  let timedNodeCount = 0;
  let timedSubtotal = 0;
  for (const node of encoded) {
    if (node.id === REPLAY_STAGE_COUNTER_NODE || node.condition?.outcome === 'skipped') continue;
    executedNodeCount++;
    const duration = durations.get(node.id);
    if (duration === undefined || !Number.isFinite(duration) || duration < 0) {
      untimedNodeIds.push(node.id);
    } else {
      timedNodeCount++;
      timedSubtotal += duration;
    }
  }
  const timedPassSubtotalMilliseconds =
    timedNodeCount > 0 && Number.isFinite(timedSubtotal) ? timedSubtotal : null;
  return {
    executedNodeCount,
    timedNodeCount,
    untimedNodeIds,
    timedPassSubtotalMilliseconds,
    gpuMilliseconds: untimedNodeIds.length === 0 ? timedPassSubtotalMilliseconds : null
  };
}

export type ReplayTimingCoverage = ReturnType<typeof getReplayTimingCoverage>;

/** A supported device must supply timestamp evidence, even where some node types are untimed. */
export function requireReplayTimingCoverage(
  stage: ReplayStage,
  scheduledRuns: number,
  timestampsAvailable: boolean,
  samples: readonly ReplayTimingCoverage[]
) {
  const measured = samples.filter(sample => sample.timedPassSubtotalMilliseconds !== null).length;
  const expectedMeasured = timestampsAvailable ? scheduledRuns : 0;
  if (samples.length !== scheduledRuns || measured !== expectedMeasured) {
    throw new Error(
      `${stage}: expected ${scheduledRuns} runs with ${expectedMeasured} GPU timing reports, got ${samples.length} runs with ${measured} reports`
    );
  }
}
