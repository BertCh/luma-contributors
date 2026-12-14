// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, type GPUCommandGraph} from '@luma.gl/graph/api';
import {GPUCompaction, GPUGather, GPUMatVec} from '@luma.gl/graph/gpu-primitives';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding as binding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import type {TinyCLIPSelectionPlan} from './gpu-tinyclip-detection-selection';
import {TINYCLIP_SELECTION_ID, TINYCLIP_WORKGROUP_SIZE} from './tinyclip-parameters';

export function createTinyCLIPSelectionNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: TinyCLIPSelectionPlan
) {
  const {
    id,
    capacity,
    embeddingWidth,
    embedding,
    textComplete,
    imageEmbeddings,
    imageComplete,
    boxes,
    objectIds,
    parameters,
    detectorStatus,
    output
  } = plan;
  const {count, requiredCount, overflow, candidateOverflow, complete, invalidCount} =
    detectorStatus ?? {};
  const rawScores = createTransientView(graph, `${id}-raw-scores`, 'float32', capacity);
  const flags = createTransientView(graph, `${id}-flags`, 'uint32', capacity);
  const detectorRows = createTransientView(graph, `${id}-detector-rows`, 'uint32', capacity);
  const quality = createTransientView(graph, `${id}-quality`, 'uint32', 1);
  const liveCount = count ? 'inputCount[inputCountOffset]' : `${capacity}u`;
  const countBinding = count ? [binding('inputCount', count)] : [];
  const cutoff = /* wgsl */ `
let minimumSimilarity = parameters[parametersOffset];
let cutoffValid = isFiniteValue(minimumSimilarity) && minimumSimilarity >= -1.0 && minimumSimilarity <= 1.0;
`;
  const nodes = new GPUMatVec({
    id: `${id}-cosine`,
    matrix: imageEmbeddings,
    vector: embedding,
    output: rawScores,
    rows: capacity,
    columns: embeddingWidth
  }).getCommandNodes(graph);
  return [
    ...nodes,
    createWGSLKernelNode(graph, {
      id: `${id}-classify`,
      operation: TINYCLIP_SELECTION_ID,
      workgroupSize: TINYCLIP_WORKGROUP_SIZE,
      invocationCount: capacity,
      bindings: [
        binding('rawScores', rawScores),
        binding('textComplete', textComplete),
        binding('imageComplete', imageComplete),
        binding('identities', objectIds),
        binding('parameters', parameters),
        ...countBinding,
        binding('scores', output.scores, 'read_write'),
        binding('flags', flags, 'read_write')
      ],
      declarations: GET_NAN_WGSL + IS_FINITE_VALUE_WGSL,
      body:
        cutoff +
        /* wgsl */ `
let rawScore = rawScores[rawScoresOffset + index];
let valid = index < ${liveCount} && textComplete[textCompleteOffset] == 1u &&
  imageComplete[imageCompleteOffset + index] == 1u && identities[identitiesOffset + index] != 0xffffffffu &&
  isFiniteValue(rawScore);
var score = getNaN();
var keep = 0u;
if (valid) {
  // Threshold the published float32 dot product, including at either endpoint.
  score = clamp(rawScore, -1.0, 1.0);
  keep = u32(cutoffValid && score >= minimumSimilarity);
}
scores[scoresOffset + index] = score;
flags[flagsOffset + index] = keep;
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-index-detector-rows`,
      operation: TINYCLIP_SELECTION_ID,
      workgroupSize: TINYCLIP_WORKGROUP_SIZE,
      invocationCount: capacity,
      bindings: [
        binding('detectorRows', detectorRows, 'read_write'),
        binding('objectRows', output.objectRows, 'read_write')
      ],
      body: /* wgsl */ `
detectorRows[detectorRowsOffset + index] = index;
objectRows[objectRowsOffset + index] = 0xffffffffu;
`
    }),
    ...new GPUCompaction({
      id: `${id}-selected-rows`,
      input: detectorRows,
      flags,
      output: output.objectRows,
      count: output.status.count
    }).getCommandNodes(graph),
    ...new GPUGather({
      id: `${id}-selected-boxes`,
      source: boxes,
      indices: output.objectRows,
      output: output.boxes
    }).getCommandNodes(graph),
    ...new GPUGather({
      id: `${id}-selected-identities`,
      source: objectIds,
      indices: output.objectRows,
      output: output.objectIds
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-count`,
      operation: TINYCLIP_SELECTION_ID,
      workgroupSize: TINYCLIP_WORKGROUP_SIZE,
      invocationCount: 1,
      bindings: [
        binding('count', output.status.count),
        binding('requiredCount', output.status.requiredCount, 'read_write'),
        binding('overflow', output.status.overflow, 'read_write')
      ],
      body: /* wgsl */ `
requiredCount[requiredCountOffset] = count[countOffset];
overflow[overflowOffset] = 0u;
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-quality`,
      operation: TINYCLIP_SELECTION_ID,
      workgroupSize: TINYCLIP_WORKGROUP_SIZE,
      invocationCount: TINYCLIP_WORKGROUP_SIZE,
      guardIndex: false,
      bindings: [
        binding('scores', output.scores),
        binding('textComplete', textComplete),
        binding('parameters', parameters),
        ...countBinding,
        binding('quality', quality, 'read_write')
      ],
      declarations: `${IS_FINITE_VALUE_WGSL}
var<workgroup> rowChecks: array<u32, ${TINYCLIP_WORKGROUP_SIZE}>;
`,
      body:
        cutoff +
        /* wgsl */ `
let live = ${liveCount};
let lane = localInvocationIndex;
var rowValid = 1u;
if (lane < min(live, ${capacity}u)) {
  rowValid = u32(isFiniteValue(scores[scoresOffset + lane]));
}
rowChecks[lane] = rowValid;
workgroupBarrier();
for (var stride = ${TINYCLIP_WORKGROUP_SIZE / 2}u; stride > 0u; stride >>= 1u) {
  if (lane < stride) { rowChecks[lane] &= rowChecks[lane + stride]; }
  workgroupBarrier();
}
if (lane == 0u) {
  let valid = cutoffValid && textComplete[textCompleteOffset] == 1u
    && live <= ${capacity}u && rowChecks[0] == 1u;
  quality[qualityOffset] = u32(valid);
}
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-complete`,
      operation: TINYCLIP_SELECTION_ID,
      workgroupSize: TINYCLIP_WORKGROUP_SIZE,
      invocationCount: 1,
      bindings: [
        binding('quality', quality),
        ...countBinding,
        ...(requiredCount ? [binding('inputRequiredCount', requiredCount)] : []),
        ...(complete ? [binding('inputComplete', complete)] : []),
        ...(overflow ? [binding('inputOverflow', overflow)] : []),
        ...(candidateOverflow ? [binding('inputCandidateOverflow', candidateOverflow)] : []),
        ...(invalidCount ? [binding('inputInvalidCount', invalidCount)] : []),
        binding('complete', output.status.complete, 'read_write')
      ],
      body: /* wgsl */ `
let valid = quality[qualityOffset] == 1u
  ${requiredCount ? `&& inputRequiredCount[inputRequiredCountOffset] == ${liveCount}` : ''}
  ${complete ? '&& inputComplete[inputCompleteOffset] == 1u' : ''}
  ${overflow ? '&& inputOverflow[inputOverflowOffset] == 0u' : ''}
  ${candidateOverflow ? '&& inputCandidateOverflow[inputCandidateOverflowOffset] == 0u' : ''}
  ${invalidCount ? '&& inputInvalidCount[inputInvalidCountOffset] == 0u' : ''};
complete[completeOffset] = u32(valid);
`
    })
  ];
}
