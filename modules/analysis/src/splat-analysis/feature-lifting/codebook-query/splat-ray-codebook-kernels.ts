// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUUint32Gather} from '@luma.gl/graph/gpu-primitives';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPU_SPLAT_RAYCAST_STATUS} from '../../operations/gpu-splat-raycast';
import type {GPUSplatCodebookQueryOutput} from './gpu-splat-codebook-query';
import type {
  GPUSplatCodebookRayHits,
  GPUSplatCodebookRayOutput
} from './splat-ray-codebook-parameters';

const MISSING_ROW = 0xffffffff;
const MISSING_SCORE_WORD = 0x7fc00000;
const STATUS_DECLARATIONS = /* wgsl */ `
const INPUT_INCOMPLETE_BIT: u32 = 1u;
const APPROXIMATION_BIT: u32 = 2u;`;

export function getSplatRayCodebookNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  scene: GPUSplatCodebookQueryOutput,
  rayHits: GPUSplatCodebookRayHits,
  output: GPUSplatCodebookRayOutput
): GPUCommandNode<Parameters>[] {
  const {hitRows, rowStatus, status} = rayHits;
  const {complete, inputIncomplete, candidateOverflow} = status ?? {};
  const operation = 'GPUSplatCodebookQuery';
  const flags = createTransientView(graph, `${id}-internal-ray-status-flags`, 'uint32', 1);
  const nodes = [
    createWGSLKernelNode(graph, {
      id: `${id}-initialize-ray-status`,
      operation,
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('sceneComplete', scene.status.complete),
        getWGSLKernelBinding('sceneApproximation', scene.status.approximation),
        ...(complete ? [getWGSLKernelBinding('rayComplete', complete)] : []),
        ...(inputIncomplete ? [getWGSLKernelBinding('rayInputLoss', inputIncomplete)] : []),
        ...(candidateOverflow ? [getWGSLKernelBinding('rayCandidateLoss', candidateOverflow)] : []),
        getWGSLKernelBinding('flags', flags, 'read_write')
      ],
      declarations: STATUS_DECLARATIONS,
      body: /* wgsl */ `
let inputLoss = sceneComplete[sceneCompleteOffset] != 1u
  ${complete ? '|| rayComplete[rayCompleteOffset] != 1u' : ''}
  ${inputIncomplete ? '|| rayInputLoss[rayInputLossOffset] != 0u' : ''}
  ${candidateOverflow ? '|| rayCandidateLoss[rayCandidateLossOffset] != 0u' : ''};
flags[flagsOffset] = select(0u, INPUT_INCOMPLETE_BIT, inputLoss) |
  select(0u, APPROXIMATION_BIT, sceneApproximation[sceneApproximationOffset] != 0u);`
    })
  ];
  if (hitRows.length > 0) {
    const truncatedExpression = rowStatus
      ? `(rayRowStatus[rayRowStatusOffset + index] & ${GPU_SPLAT_RAYCAST_STATUS.TRUNCATED}u) != 0u`
      : 'false';
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-check-ray-hits`,
        operation,
        invocationCount: hitRows.length,
        bindings: [
          getWGSLKernelBinding('hitRows', hitRows),
          ...(rowStatus ? [getWGSLKernelBinding('rayRowStatus', rowStatus)] : []),
          getWGSLKernelBinding('flags', flags, 'atomic')
        ],
        declarations: `${STATUS_DECLARATIONS}\noverride SCENE_ROW_COUNT: u32;`,
        constants: {SCENE_ROW_COUNT: scene.scores.length},
        body: /* wgsl */ `
let gaussianRow = hitRows[hitRowsOffset + index];
let malformed = gaussianRow >= SCENE_ROW_COUNT && gaussianRow != ${MISSING_ROW}u;
let truncated = ${truncatedExpression};
if ((malformed || truncated) && (atomicLoad(&flags[flagsOffset]) & INPUT_INCOMPLETE_BIT) == 0u) {
  atomicOr(&flags[flagsOffset], INPUT_INCOMPLETE_BIT);
}`
      })
    );

    // The public gather's uint32 sentinel also supplies the exact missing float32 score word.
    // Both aliases preserve view offsets and borrow the original storage.
    const getScoreWords = (view: GraphDataView<'float32'>) =>
      graph.createDataView(view.buffer, {
        format: 'uint32',
        length: view.length,
        byteOffset: view.byteOffset
      });
    for (const [name, source, destination, invalidValue] of [
      ['scores', getScoreWords(scene.scores), getScoreWords(output.scores), MISSING_SCORE_WORD],
      ['validity', scene.validity, output.validity, 0],
      ['source-ids', scene.sourceIds, output.sourceIds, MISSING_ROW]
    ] as const) {
      nodes.push(
        ...new GPUUint32Gather({
          id: `${id}-gather-ray-${name}`,
          source,
          indices: hitRows,
          output: destination,
          invalidValue
        }).getCommandNodes(graph)
      );
    }
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish-ray-status`,
      operation,
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('flags', flags),
        getWGSLKernelBinding('complete', output.status.complete, 'read_write'),
        getWGSLKernelBinding('inputIncomplete', output.status.inputIncomplete, 'read_write'),
        getWGSLKernelBinding('approximation', output.status.approximation, 'read_write')
      ],
      declarations: STATUS_DECLARATIONS,
      body: /* wgsl */ `
let statusBits = flags[flagsOffset];
complete[completeOffset] = u32(${Boolean(complete)} &&
  (statusBits & INPUT_INCOMPLETE_BIT) == 0u);
inputIncomplete[inputIncompleteOffset] = u32((statusBits & INPUT_INCOMPLETE_BIT) != 0u);
approximation[approximationOffset] = u32((statusBits & APPROXIMATION_BIT) != 0u);`
    })
  );
  return nodes;
}
